import pytest
import torch

from fields.controls import Controlled
from harness import get_task


class Linear(Controlled):
    def field(self, h, u, m):
        return -h + u


@pytest.mark.parametrize("name", ["switching", "pendulum", "duffing"])
@pytest.mark.parametrize("solver,degree", [("euler", 1), ("midpoint", 2), ("rk4", 4)])
def test_step(name, solver, degree):
    task = get_task(name)
    model = Linear(task, 8, solver=solver).double()
    x = torch.ones(2, 5, task.input_dim, dtype=torch.double)
    x[:, -1, -1] = 0
    x[:, :-1, -1] = task.dt_scale * 0.5
    x[:, :, : task.observed] = 0
    y = model(x)
    import math

    gain = sum((-0.5) ** k / math.factorial(k) for k in range(degree + 1))
    expected = [1 - gain] * 4 + [0] if task.observed else [1 - gain**i for i in [1, 2, 3, 4, 4]]
    torch.testing.assert_close(y, torch.tensor(expected, dtype=y.dtype)[None, :, None].expand_as(y))


@pytest.mark.parametrize("basis", ["mode", "bilinear"])
def test_mode_changes_linearly_in_field(basis):
    model = Controlled(get_task("relay"), 16, basis=basis).double()
    h = torch.randn(8, 2, dtype=torch.double)
    u = torch.rand(8, 1, dtype=torch.double)
    a = model.field(h, u, 0 * u)
    b = model.field(h, u, 0 * u + 1)
    torch.testing.assert_close(model.field(h, u, 1.7 + 0 * u), 1.7 * b - 0.7 * a)
