"""The state transplant should change only the final block's incoming state."""

import numpy as np
import pytest
import torch

from harness import build_model
from scheduling import installed
from scripts import splice_transfer as s, splice_contrasts as c
from scripts.sweep_audit import ROOT, load


def make(law, m):
    spec = load(ROOT / "configs/schedule_confirm_a.json")["models"][m]
    torch.manual_seed(1001)
    return build_model(f"schedule_{law}_hidden", spec, 32).eval().double()


@pytest.mark.parametrize("law", ["lag", "exchange", "valve", "spring"])
def test_last_two_halves_have_the_same_duration_and_predict_both_goals(law):
    a = s.histories(law, 912351, 37)
    h, x = a["history"], a["query"]
    assert h.shape == (37, 8, 3 + int(law == "exchange"))
    assert np.all((0.56 <= h[..., -1]) & (h[..., -1] <= 0.64))
    np.testing.assert_array_equal(x[0, ..., :-1], x[1, ..., :-1])
    np.testing.assert_array_equal(x[0, :, 0, 0], a["goal"])
    np.testing.assert_allclose(x[0, :, 1, 1] - x[0, :, 0, 1], 0.5)
    assert np.all(abs(x[..., 1]) <= 1)
    with installed(), torch.inference_mode():
        model = make(law, "swiglu")
        _, pred = s.forecasts(model, a, "swiglu")
        assert tuple(pred) == s.PLAIN
        for j in range(2):
            for i in range(2):
                here = x[j, 33, i]
                seq = np.vstack((h[33], here))
                base = model(torch.from_numpy(seq[None]))[0, -1, 0].item()
                assert pred["measured"][j, 33, i] == pytest.approx(base, abs=1e-12)
                t = seq[-2].copy()
                t[-1] /= 2
                mid = model(torch.from_numpy(np.vstack((h[33, :7], t))[None]))[
                    0, -1, 0
                ].item()
                for view, value in (
                    ("linear", 0.5 * (here[0] + t[0])),
                    ("stale", t[0]),
                    ("split", mid),
                ):
                    extra = t.copy()
                    extra[0] = value
                    split = torch.from_numpy(
                        np.vstack((h[33, :7], t, extra, here))[None]
                    )
                    full = model(split)[0, -1, 0].item()
                    assert pred[view][j, 33, i] == pytest.approx(full, abs=1e-12)


@pytest.mark.parametrize("m", ["liquid", "power", "affine"])
@torch.inference_mode()
def test_both_directions_against_forward_hook_and_halving(m):
    with installed():
        model = make("spring", m)
        a = s.histories("spring", 912355, 9)
        mid, pred = s.forecasts(model, a, m)
        base = a["history"]
        normal = s.inputs(base, a["query"])
        longer = s.inputs(s.expanded(base, mid), a["query"])
        cell = model.last.sub
        for v, recipient, donor in (
            ("state", normal, longer),
            ("context", longer, normal),
        ):
            prefix = []
            with cell.register_forward_pre_hook(
                lambda _, args: prefix.extend(z[:, :-1] for z in args)
            ):
                model(donor)

            def transplant(_, args, original):
                features = [
                    torch.cat([z, x[:, -1:]], 1)
                    for z, x in zip(prefix, args, strict=True)
                ]
                change = cell.forward(*features)
                return torch.cat([original[:, :-1], change[:, -1:]], 1)

            unchanged = model(recipient)
            with cell.register_forward_hook(transplant):
                actual = model(recipient)
            torch.testing.assert_close(
                unchanged[:, :-1], actual[:, :-1], rtol=0, atol=0
            )
            np.testing.assert_allclose(
                actual[:, -1, 0].numpy(), pred[v].ravel(), rtol=0, atol=2e-12
            )
        gap = abs(pred["internal"] - pred["measured"]).max()
        assert gap < 2e-12 if m == "affine" else gap > 1e-7
        assert abs(pred["state"] - pred["context"]).max() > 1e-7
        assert not cell._forward_hooks and not cell._forward_pre_hooks


def test_comparison_panel_and_interaction_sign():
    pairs = list(c.comparisons())
    assert len(set(pairs)) == len(pairs) == 105
    assert sum(k == "interaction" for k, *_ in pairs) == 3
    d = {}
    for seed in c.SEEDS:
        for g in s.GRIDS:
            for view, v in dict(
                measured=0.6, state=0.3, context=0.5, split=0.4
            ).items():
                d["t", seed, ("liquid", view), g] = dict(
                    wrong=v if g == "longer" else v / 2, passed=1
                )
    r = c.compare(
        d,
        "t",
        "interaction",
        ("liquid", "measured"),
        ("liquid", "context"),
        "change",
        "wrong",
    )
    assert r["benefit"] == pytest.approx(0.1) and r["wins"] == 32
