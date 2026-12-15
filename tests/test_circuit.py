import torch
import pytest

from supplement.circuit import model


@pytest.mark.parametrize(
    "arm,span", [("delay_mlp", 32), ("tcn", 63), ("parallel_fir", 32), ("point_liquid", None)]
)
def test_causal_circuit_controls(arm, span):
    torch.manual_seed(61)
    net = model(arm, {"width": 64})
    if arm != "parallel_fir":
        assert abs(sum(p.numel() for p in net.parameters()) / 84000 - 1) < 0.02
    x = torch.randn(3, 68, 2)
    x[..., 1] = 0.24
    p = net(x)
    assert p.shape == (3, 68, 1)
    torch.testing.assert_close(net(x[:1, :13]), p[:1, :13])
    if span:
        torch.testing.assert_close(net(x[:, -span:])[:, -1], p[:, -1])
    p.square().mean().backward()
    assert all(w.grad is not None and w.grad.isfinite().all() for w in net.parameters())


def test_validation_layout_and_tail():
    from scripts.validation import split, scores
    import numpy as np

    labels = np.arange(32768, dtype=np.float32)
    raw = np.column_stack((labels / 32768, labels))
    for length in (16384, 32768):
        x, y = split(raw, length)
        assert x.shape == ((length - 512) // 64, 64, 2) and (x[..., 1] == 0.24).all()
        assert y[0, 0, 0] == 512 and y[-1, -1, 0] == length - 1
        out = scores({"test": y[:, 32:].numpy() + 1}, {"test": (x, y)})
        assert out["test"]["rmse"] == 1
    with pytest.raises(ValueError):
        split(raw[:-1], 16384)
