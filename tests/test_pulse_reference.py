import numpy as np
import pytest

from harness import get_task
from resonance import installed, law, CASES
from scripts.pulse_reference import identify


def test_first_three_labels_identify_switch():
    with installed():
        for task in CASES:
            x, y = get_task(task).batches(6172, 16, 6000)["train"]
            expected = law(6172, task == CASES[1])
            params, _, counts = identify(x, y)
            np.testing.assert_allclose(params, expected, atol=5.0e-7, rtol=0)
            y[:, 3:] = float("nan")
            x[:, 3:] = float("nan")
            assert identify(x, y)[0] == params
            assert counts.min() > 500
            with pytest.raises(ArithmeticError):
                identify(x[:2], y[:2])
