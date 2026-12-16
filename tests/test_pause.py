"""Controls on earlier durations, input leakage, decision statistics and raw records."""

import numpy as np
import pytest
import torch

from harness import build_model
from scheduling import installed
from scripts import pause_transfer as p, pause_contrasts as c, pause_controls as ref


@pytest.mark.parametrize("law", ["lag", "valve", "exchange", "spring"])
def test_only_the_previous_durations_change(law):
    base = p.problems(law, 921400, 0, count=9)
    for k in p.COUNTS:
        a = p.problems(law, 921400, k, count=9)
        np.testing.assert_array_equal(
            base["history"][..., 1:-1], a["history"][..., 1:-1]
        )
        np.testing.assert_array_equal(
            base["query"][..., 1, :, :][..., 1:], a["query"][..., 1, :, :][..., 1:]
        )
        h = a["history"]
        t = h[..., -1]
        assert np.all(((t >= 0.56) & (t <= 0.64)) == (np.arange(8) >= 8 - k))
        assert np.all(((t >= 0.175) & (t <= 0.325)) == (np.arange(8) < 8 - k))
        np.testing.assert_array_equal(h[:, : 8 - k], base["history"][:, : 8 - k])
        assert np.max(abs(a["query"][..., 1])) <= 1
        assert np.max(abs(h[..., 1])) <= 1
        for view, seq, q in p.paths(a, k, lambda x: x[:, 0, 0] + 0.41):
            np.testing.assert_allclose(seq[..., -1].sum(1), t.sum(1), rtol=1e-14)
            if view == "missing":
                assert q.shape[2] == 1 and np.all(q[..., 0] == 0.41)
                assert np.all(q[..., 1] == np.array([-0.5, 0.5]))
            else:
                np.testing.assert_array_equal(q, a["query"])
            if view in ("split", "dense"):
                assert seq.shape[1] == 9
                np.testing.assert_array_equal(seq[:, :7], h[:, :7])
                np.testing.assert_array_equal(seq[:, -2, 1:], seq[:, -1, 1:])
                np.testing.assert_array_equal(seq[:, -1, 1:-1], h[:, -1, 1:-1])
                np.testing.assert_array_equal(seq[:, -1, -1] * 2, t[:, -1])


def test_missing_never_uses_the_final_reading_or_the_hold_setting():
    a = p.problems("spring", 921405, 1, count=8)
    with installed(), torch.inference_mode():
        net = build_model("schedule_spring_hidden", "liquid", 32).double().eval()
        x = {v: pred for v, pred, *_ in p.assess(net, a, 1)}
        a["mid"] += 1
        a["query"][..., 0] += 1
        a["query"][:, :, 0, :, 1] += 0.7
        y = {v: pred for v, pred, *_ in p.assess(net, a, 1)}
    np.testing.assert_array_equal(x["missing"], y["missing"])
    assert np.max(abs(x["measured"] - y["measured"])) > 0


def test_prefix_and_half_step_against_independent_model_calls():
    a = p.problems("exchange", 921409, 8, count=7)
    with installed(), torch.inference_mode():
        net = build_model("schedule_exchange_hidden", "gru", 32).double().eval()
        h = torch.from_numpy(a["history"][2:3]).clone()
        h[:, -1, -1] /= 2
        half = net(h)[0, -1, 0]
        b = torch.cat((h, h[:, -1:]), 1)
        b[0, -1, 0] = half
        q = torch.from_numpy(a["query"][1, 2, 0, 1]).reshape(1, 1, -1)
        expected = net(torch.cat((b, q), 1))[0, -1, 0].item()
        got = {v: u for v, *u in p.assess(net, a, 8)}
        pred, mid, _ = got["split"]
        assert mid[2] == pytest.approx(half.item(), abs=1e-12)
        assert pred[1, 2, 0, 1] == pytest.approx(expected, abs=1e-12)
        np.testing.assert_array_equal(got["dense"][1], a["mid"])


def test_reference_does_not_read_the_measurements():
    a = p.problems("lag", 921410, 1, count=4)
    coef = np.random.default_rng(334).normal(size=(2, 45))
    params = np.array([[4.0, 4.0]])
    first = ref.forecast(a, coef, params)
    a["history"][..., 0] = np.nan
    a["query"][..., 0] = np.nan
    for m, r in ref.forecast(a, coef, params).items():
        np.testing.assert_array_equal(r, first[m])
        assert r.shape == a["truth"].shape


def test_raw_replay_rejects_changes(tmp_path):
    x = p.problems("valve", 921412, 0, count=2)
    f = tmp_path / "raw.npz"
    p.raw_record(f, x, True)
    p.raw_record(f, x, False)
    x["goal"][0, 0] += 1e-8
    with pytest.raises(AssertionError):
        p.raw_record(f, x, False)


def test_corrective_choice_and_tie_break():
    y = np.array([[0.4, 0.6], [0.7, 0.3], [0.5, 0.5]])
    r = p.decide(np.zeros_like(y), y, np.zeros(3))
    assert r["wrong"] == pytest.approx(1 / 3) and r["regret"] == pytest.approx(0.4 / 3)
    assert r["oracle"] == pytest.approx(0.4)
    assert r["opportunity"] == pytest.approx(0.2)


def test_comparisons_and_effect_of_a_longer_history():
    assert len(set(c.panel())) * 4 * 3 * 3 == 20700
    data = {}
    a, b = (0, "measured", "hold"), (8, "measured", "hold")
    for d in a, b:
        for m in ("liquid", "swiglu"):
            for g in p.GRIDS:
                for s in c.SEEDS:
                    v = (
                        0.2
                        if m == "liquid" or g == "ordinary"
                        else (0.33 if d == a else 0.12)
                    )
                    data["test", d, g, m, s] = dict(wrong=v, passed=1)
    r = c.compare(
        data, "test", "interaction", "liquid", a, "swiglu", b, "change", "wrong"
    )
    c.holm([r])
    assert r["benefit"] == pytest.approx(0.21) and c.direction(r) == 1
    r["qualified"] -= 1
    assert c.direction(r) == 0
