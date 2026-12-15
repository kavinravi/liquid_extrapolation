import numpy as np
import pytest

from resonance import law
from scripts.pulse_bits import examples, distinguish
from scripts.pulse_stress import metrics


def test_separated_signs_and_finite_horizon():
    x, y = distinguish(law(7151, True), examples(7151, 19))
    target = y.numpy()
    zero = np.zeros_like(target)
    assert metrics(target, target, 90)["both_signs"] == 1
    assert metrics(target, -target, 90)["both_signs"] == 0
    assert metrics(target, zero, 90)["coincident"] == 1
    zero[:, 110] = np.inf
    assert metrics(target, zero, 32)["finite"]
    assert not metrics(target, zero, 90)["finite"]
    with pytest.raises(ValueError):
        metrics(target, zero, 33)
