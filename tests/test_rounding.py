import numpy as np
import pytest

from resonance import installed, law, simulate
from harness import get_task
from scripts.rounding import certify


def test_rounding_cells_and_subnormal_edges():
    params = law(6421, True)
    with installed():
        x, y = get_task("kick_nonlinear").batches(6421, 20)["id"]
    proof = certify(x.numpy(), y.numpy(), params)
    assert proof["values"] == 20 * 24 and proof["min_relative_slack"] > 0
    bad = y.numpy().copy()
    bad[4, 6, 0] = np.nextafter(bad[4, 6, 0], np.float32(np.inf))
    with pytest.raises(ArithmeticError, match="row 4, command 7"):
        certify(x.numpy(), bad, params)
    x[..., 0] = 0
    x[0, 0, 0] = float(np.nextafter(np.float32(0), np.float32(1)))
    y = simulate(x.double(), *params).float()
    assert certify(x.numpy(), y.numpy(), params)["min_relative_slack"] > 0
    with pytest.raises(ValueError):
        certify(x.double().numpy(), y.numpy(), params)
    with pytest.raises(ValueError):
        certify(x.numpy(), y.numpy(), (0.5, 1.4, 0.0))
