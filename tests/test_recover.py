import pytest
import torch

from scripts.recover import clip, standard_clip


@pytest.mark.parametrize("magnitude", [0.01, 4.0, 1.0e20, float("inf"), float("nan")])
def test_overflow_handling(magnitude):
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([3.0, -4.0]) * magnitude
    events = []
    args = dict(error_if_nonfinite=True, recovered=events, step=7)
    if not p.grad.isfinite().all():
        with pytest.raises(RuntimeError, match="non-finite"):
            clip([p], 1.0, **args)
        assert events == []
        return
    if magnitude > 1e19:
        old = p.grad.double().norm()
        with pytest.raises(RuntimeError, match="non-finite"):
            standard_clip([p], 1.0, error_if_nonfinite=True)
        assert clip(iter([p]), 1.0, **args) == old
        assert events == [(7, old.item())]
        torch.testing.assert_close(p.grad, torch.tensor([0.6, -0.8]))
    else:
        q = torch.nn.Parameter(torch.zeros_like(p))
        q.grad = p.grad.clone()
        assert clip([p], 1.0, **args) == standard_clip([q], 1.0, error_if_nonfinite=True)
        assert events == [] and torch.equal(p.grad, q.grad)
