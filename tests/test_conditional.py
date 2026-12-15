import numpy as np
import pytest
import torch

from conditional import Basis, installed, LAWS, notch, tilt
from harness import get_task
from harness.tasks import validate_bank
from keyed import SIZE
from settings.models import Conditional


@pytest.mark.parametrize("law", LAWS)
def test_common_bank_and_extra_hold(law):
    with installed():
        task = get_task("conditional_" + law)
        a = task.batches(501, 24, 12)
        validate_bank(task, a)
        main = a["joint"][0]
        third = a["third"][0]
        assert torch.equal(third[:, : SIZE + 7], a["outside"][0][:, : SIZE + 7])
        assert torch.equal(main[:, -1], third[:, -1])
        assert torch.all(third[:, SIZE + 7, SIZE + 1].abs() >= 0.12)
        assert torch.equal(third[:, :-1], a["third_mild"][0][:, :-1])
        assert torch.equal(a["third_mild"][0][:, -1, -1] * 4, third[:, -1, -1])
        if law == "open":
            b = get_task("conditional_blind").batches(501, 24, 12)
            for key in a.keys() - {"time", "id", "train"}:
                torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
            assert not torch.equal(a["id"][1], b["id"][1])


def test_new_functions():
    c = np.array([-0.4, 0, 0.4])
    np.testing.assert_allclose(
        notch(0, c) - notch(0, c, sign=-1), [0, 0.62 * 0.16, 0], rtol=0, atol=1e-14
    )
    assert tilt(0, c)[1] == 1.15
    assert abs(tilt(0.7, c)[[0, 2]].mean() - tilt(0.7, c)[1]) < 1e-14


@pytest.mark.parametrize("kind", ("pooled", "basis", "quadratic"))
def test_reduction(kind):
    with torch.random.fork_rng():
        torch.manual_seed(1753)
        a, b = Conditional(kind, "energy").double(), Basis(kind, "energy").double()
        with torch.no_grad():
            for v in a.parameters():
                v.normal_(std=0.03)
        b.load_state_dict(a.state_dict())
        x = torch.randn(4, 12, 3, dtype=torch.double)
        x[..., 2] = x[..., 2].abs()
        y, z = a(x), b(x)
        torch.testing.assert_close(y, z, atol=2e-13, rtol=0)
        torch.testing.assert_close(
            torch.autograd.grad(y.sum(), tuple(a.parameters())),
            torch.autograd.grad(z.sum(), tuple(b.parameters())),
            rtol=1e-10,
            atol=1e-9,
        )
        torch.testing.assert_close(
            b.float()(x.float()), b(x.float().flip(0)).flip(0), rtol=0, atol=0
        )
