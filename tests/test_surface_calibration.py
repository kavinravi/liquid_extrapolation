import numpy as np
import pytest

from scripts import surface_calibration as sc


@pytest.mark.parametrize(
    "base,second",
    [(0.1, -0.05), (0.25, -0.32), (0.37, 0.98), (-3.0, 0.06), (3.0, 0.11), (0.6, -3.0)],
)
def test_calibrated_gains_minimize_observation_loss(base, second):
    rng = np.random.default_rng(39221)
    v = rng.normal(0, 0.26, 23)
    upper = np.arange(23) % 2 == 0
    y = np.tanh(np.exp(np.where(upper, second, base)) * v)
    f = sc.solve(v, y, upper)
    b = f["b"]
    delta = (f["estimate"] - 0.5) * sc.D
    assert abs(b) <= 1 and abs(b + delta) <= 1 + 1e-14 and abs(delta) <= sc.D / 4

    def loss(x, d):
        z = np.exp(x + d * upper) * v
        return np.sum(np.logaddexp(-z, z) - z * y, axis=-1)

    x = rng.uniform(-1, 1, (900, 1))
    d = rng.uniform(-sc.D / 4, sc.D / 4, (900, 1))
    d = np.clip(x + d, -1, 1) - x
    assert loss(b, delta) <= loss(x, d).min() + 1e-12
    if abs(second - base) < sc.D / 4:
        np.testing.assert_allclose([b, b + delta], [base, second], atol=1e-10)


def test_mixed_memory_variants_and_roster():
    rng = np.random.default_rng(981)
    obs = rng.normal(size=(7, 32, 3))
    keys = rng.choice([-1, 1], size=(7, 32))
    plans = [
        dict(idx=j % 3, strength=c, rate=1.2 + 2 * j, power=0.3 + j * 0.1, gain=0.4 + j)
        for j, c in enumerate((0.0, 0.5, 1.0, 1.8))
    ]
    pred = sc.run_filter(obs, keys, 1 / 32, plans)
    for q, y in zip(plans, pred, strict=True):
        z = q["gain"] * 0.25 * (0.5 ** q["power"]) * obs[..., q["idx"]] * keys
        target = sc.ref.path(z[..., None], np.full((1, 32, 1), 1 / 32), q["rate"], q["strength"])[
            :, -1, 0
        ]
        np.testing.assert_allclose(y, target, atol=1e-12)
    assert len(set(sc.comparisons([str(i) for i in range(19)]))) == 170
