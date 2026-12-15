import pytest
import torch

from scripts.audit import constant_interval, reset_carry
from src.models import CfC


@pytest.mark.parametrize("kind", ["gru", "cfc"])
def test_reset_matches_independent_tokens(kind):
    torch.manual_seed(42)
    cell = CfC(4) if kind == "cfc" else torch.nn.GRU(4, 4, batch_first=True)
    inputs = (torch.randn(3, 7, 4),)
    if kind == "cfc":
        inputs += (torch.rand(3, 7, 1),)

    def states(*args):
        output = cell(*args)
        return output if kind == "cfc" else output[0]

    expected = torch.cat([states(*(x[:, i : i + 1] for x in inputs)) for i in range(7)], dim=1)
    cell.register_forward_hook(reset_carry)
    torch.testing.assert_close(states(*inputs), expected)


def test_interval_probe_preserves_input():
    cell = CfC(4)
    x = torch.randn(3, 7, 4)
    dt = torch.rand(3, 7, 1)
    expected = cell(x, torch.full_like(dt, 0.25))
    cell.register_forward_pre_hook(constant_interval)
    torch.testing.assert_close(cell(x, dt), expected)
