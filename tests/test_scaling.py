import pytest
import torch

from evidence import generate
from innovation import Late
from scaling import model
from sensor import installed
from harness import TASKS


@pytest.mark.parametrize("start", [0, 1])
def test_scale_aliasing_and_gradient(start):
    with installed(), torch.random.fork_rng():
        torch.manual_seed(99)
        x = torch.from_numpy(generate("array", 331, 8, "id")[0]).double()
        task = TASKS["evidence_array"]
        m = model(task, 16, initial=start, learn=True).double()
        other = model(task, 16, initial=start, learn=False).double()
        base = Late(16, "feedback", 0).double()
        other.load_state_dict(m.state_dict(), strict=False)
        base.load_state_dict(other.state_dict())
        assert float(m.power().detach()) == pytest.approx(start, abs=1e-14)
        torch.testing.assert_close(other(x), m(x), atol=1e-14, rtol=0)
        m(x).square().mean().backward()
        assert abs(m.offset.grad.item()) > 1e-6
        assert not torch.allclose(m(x), base(x))
        x[..., -1] = 1 / 16
        x[..., 5] = x[..., 4] / 4
        with torch.no_grad():
            m.offset.add_(0.1)
        torch.testing.assert_close(m(x), base(x), atol=0, rtol=0)
        with pytest.raises(ValueError):
            model(task, 16, initial=1, learn=0)
