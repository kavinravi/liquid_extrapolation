import numpy as np
import pytest
import torch

from resonance import pulse, simulate
from scripts.resonance_scores import paired


def test_signed_error_breakdown_and_rounded_zeros():
    command = pulse(torch.tensor([0.25, 0.5], dtype=torch.double), 1.5, 4)
    y = simulate(command, 0.5, 1.5, 0).numpy()
    x = command.numpy()
    r = paired(x, y, -2 * y + 0.125)
    assert r["drift"] == pytest.approx(0.125)
    assert r["signed_ratio"] == pytest.approx(-2)
    assert r["input_gain"] == pytest.approx(2 * r["needed_gain"])
    assert r["both_signs"] == r["correct_order"] == r["coincident"] == 0
    z = np.zeros_like(y)
    assert paired(x, z, z)["signed_ratio"] is None
    assert paired(x, y, z)["coincident"] == 1
    x[0, 3, 1] = 0
    with pytest.raises(ValueError, match="identical"):
        paired(x, y, y)
