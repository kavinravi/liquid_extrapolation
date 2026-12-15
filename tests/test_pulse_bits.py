from itertools import product

import numpy as np
import pytest
import torch

from harness import get_task
from resonance import installed, law
from scripts.pulse_bits import GRID, LEVELS, calibrate, distinguish, examples


def test_grid_rounding_and_suffix():
    for k in LEVELS:
        blocks = examples(6939, k)
        assert (np.abs(blocks[:, 0] - blocks[:, 1]).max(1) == GRID >> k).all()
        for par in product((0.5, 0.65), (1.25, 1.5), (0.35, 1.0)):
            x, y = distinguish(par, blocks)
            assert x.dtype == torch.float32
            a, b = x.chunk(2)
            assert torch.equal(a[:, :2], b[:, :2]) and torch.equal(a[:, 5:], b[:, 5:])
            assert (a[:, :, 1:] == b[:, :, 1:]).all()
            np.testing.assert_array_equal(a[:, 2:5:2, 0].numpy() * GRID, blocks[:, 0])
            assert y[:, -1, 0].abs().min() > 1 / 3
    for bad in [np.array([[[1, 1], [1, 1]]]), np.array([[[50000, 1], [1, 1]]]), blocks / GRID]:
        with pytest.raises(ValueError, match="distinct"):
            distinguish(par, bad)
    with pytest.raises(ValueError, match="Unknown system"):
        distinguish((0.5, 1.4, 0.0), blocks)


def test_system_identification_has_no_access_to_suffix():
    with installed():
        x, y = get_task("kick_nonlinear").batches(5119, 12, 3200)["train"]
    expected = law(5119, True)
    a = calibrate(x, y)
    x[:, 3:] = float("nan")
    y[:, 3:] = float("nan")
    y[:, :2] = float("nan")
    assert calibrate(x, y) == a
    np.testing.assert_allclose(a["weighted"], expected, atol=1e-7, rtol=0)
    with pytest.raises(ValueError, match="single"):
        calibrate(x, y.double())
