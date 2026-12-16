import numpy as np
import pytest

from contexts import episodes, response, META
from scripts.context_controls import candidates, estimate, fit


@pytest.mark.parametrize("kind", ["dictionary", "lag", "exchange", "valve", "direct"])
def test_estimation_independence_and_causality(kind):
    data = episodes("exchange" if kind == "dictionary" else kind, 54, 4)
    inputs = {k: x.numpy() for k, (x, _) in data.items()}
    a = estimate(kind, inputs)
    assert a["weights"].shape == (4, 180 if kind == "dictionary" else 98)
    np.testing.assert_allclose(a["weights"].sum(1), 1)
    for v in inputs.values():
        v[1:, 0, 2] += 1
        v[0, 4:, META] = 0.27
    # Recreate the two subdivided grids for the changed future.
    for k in ("equal", "uneven"):
        inputs[k][0, :, META] = inputs["longer"][0, :, META].repeat(2)
    b = estimate(kind, inputs)
    np.testing.assert_array_equal(a["weights"][0], b["weights"][0])
    np.testing.assert_allclose(a["longer"][0, :4], b["longer"][0, :4], atol=1e-12)
    with pytest.raises(ValueError):
        inputs["longer"][0, 0, 2] += 0.03
        estimate(kind, inputs)


def test_known_first_and_second_order_recovery():
    rng = np.random.default_rng(12)
    u = rng.uniform(-1, 1, (3, 12))
    mode = rng.integers(0, 2, u.shape)
    t = rng.uniform(0.1, 0.6, u.shape)
    y = candidates("dictionary", np.stack([u, mode, t], -1))
    for j in (0, 33, 92, 179):
        r = np.stack([u, mode, y[:, j], t], -1)
        error, w = fit("dictionary", r)
        np.testing.assert_allclose(error[:, j], 0, atol=1e-20)
        np.testing.assert_array_equal(w[:, j], 1)
    # A generator at a midpoint of the informed grid has a simultaneous zero residual.
    a, b, s = np.full(3, 2.25), np.full(3, 2.0), np.ones(3)
    z = response("valve", u, mode, t, a, b, s)
    error, w = fit("valve", np.stack([u, mode, z, t], -1))
    np.testing.assert_allclose(error.min(1), 0, atol=1e-18)
    assert np.array_equal(w.argmax(1), error.argmin(1))
