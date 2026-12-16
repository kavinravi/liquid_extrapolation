import pytest
import torch

from basisfit import Basis
from blends import installed
from contexts import META
from folding import Folded, RULES, positions, states
from harness import TASKS, evaluation


def expanded(c):
    counts = (c[:, -1] > 0.325).long() + 1
    d = c.clone()
    d[:, -1] /= counts
    return d.repeat_interleave(counts, 0), counts.cumsum(0) - 1


@pytest.mark.parametrize("kind", ["exchange", "valve", "lag", "direct"])
def test_ragged_two_layer_identity(kind):
    torch.manual_seed(1477)
    with installed(), torch.no_grad():
        t = TASKS["blend_" + kind]
        m = Folded(t, 32, method="exact").double()
        ref = Basis(t, 32, spec="swiglu").double()
        ref.load_state_dict(m.state_dict())
        inp = t.batches(40, 6)["longer"][0].double()
        inp[0, :, -1] = 0.325
        inp[1, ::2, -1] = 0.32
        inp[2, 1::3, -1] = 0.23
        inp[3, [0, 2, -1], -1] = 0.1
        inp[4, 1:, -1] = 0.175
        net = m.encoder
        counts = torch.where(inp[..., -1] > 0.325, 2.0, 1.0).to(inp)
        step = inp[..., -1:] / counts[..., None]
        u = inp[..., META : META + 2]
        embedded = net.embed(torch.cat((u, torch.zeros_like(u), step), -1))
        share = torch.where(
            counts[:, None] == 2, torch.sigmoid(-net.slopes.view(1, -1, 1)), 1.0
        )
        last, first = states(
            net.first, embedded, positions(net.slopes, counts), share, True
        )
        out = m(inp)
        for i, row in enumerate(inp):
            repeated, idx = expanded(row)
            p = torch.arange(len(repeated), dtype=inp.dtype)
            off = p[None] - p[:, None]
            expected = net.first(
                embedded[i].repeat_interleave(counts[i].long(), 0)[None],
                None,
                (off * net.slopes).masked_fill(off > 0, -torch.inf),
            )[0]
            torch.testing.assert_close(last[i], expected[idx], atol=2e-12, rtol=2e-12)
            torch.testing.assert_close(
                first[i], expected[idx - counts[i].long() + 1], atol=2e-12, rtol=2e-12
            )
            # Calibration is always stored at position zero.
            target = ref(repeated[None])[0, idx]
            torch.testing.assert_close(out[i], target, atol=2e-12, rtol=2e-12)
        assert not any(p.requires_grad for p in m.parameters())


@pytest.mark.parametrize("method", RULES)
def test_unchanged_short_steps_and_causal_outputs(method):
    torch.manual_seed(2249)
    with installed(), torch.no_grad():
        task = TASKS["blend_exchange"]
        net = Folded(task, 48, method=method)
        raw = Basis(task, 48, spec="swiglu")
        raw.load_state_dict(net.state_dict())
        data = task.batches(124, 6)
        for grid in ("id", "equal"):
            x = data[grid][0].double()
            torch.testing.assert_close(
                net.double()(x), raw.double()(x), rtol=3e-12, atol=3e-12
            )
        for grid in ("longer", "uneven"):
            evaluation.check_model(net.float(), task, data[grid][0])


def test_endpoint_correction_is_needed():
    torch.manual_seed(9831)
    with installed(), torch.no_grad():
        t = TASKS["blend_lag"]
        exact = Folded(t, 32, method="exact").double()
        end = Folded(t, 32, method="end").double()
        end.load_state_dict(exact.state_dict())
        x = t.batches(25, 8)["longer"][0].double()
        torch.testing.assert_close(exact(x)[:, 0], end(x)[:, 0], atol=1e-12, rtol=1e-12)
        assert float((exact(x) - end(x)).abs().max()) > 1e-4
        with pytest.raises(ValueError):
            Folded(t, 32, method="unknown")
