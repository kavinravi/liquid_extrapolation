import numpy as np
from scripts.blend_controls import CONTROL, forecasts, weights
from blends import installed, summary, READOUTS
from harness import TASKS
from contexts import NOISE


def test_affine_readout_matches_mixture_covariance():
    rng = np.random.default_rng(36)
    u = rng.normal(size=(5, 7))
    q = rng.normal(size=(5, 9))
    r = rng.normal(size=7)
    for a, b in READOUTS.values():
        c = (a * u[:, None, :] + b * u[None, :, :]).reshape(-1, 7)
        v = (a * q[:, None, :] + b * q[None, :, :]).reshape(-1, 9)
        # Explicit joint prior over two independently drawn devices.
        cov = np.cov(np.c_[c, v].T, bias=True)
        coef = np.linalg.solve(
            cov[:7, :7] + (a * a + b * b) * NOISE**2 * np.eye(7), r - c.mean(0)
        )
        expected = v.mean(0) + cov[7:, :7] @ coef
        w = weights(u[None], r[None], "moments", a + b)
        np.testing.assert_allclose(w[0] @ q, expected, atol=2e-9)


def test_controls_use_one_measurement_at_a_time():
    with installed():
        bank = TASKS["blend_valve"].batches(124, 8)
    inputs = {k: x.numpy().copy() for k, (x, _) in bank.items()}
    targets = {k: y.numpy() for k, (_, y) in bank.items()}
    other = {k: x.copy() for k, x in inputs.items()}
    other["difference"][1:, 0, 2] += 1
    for m in CONTROL:
        p = forecasts("valve", inputs, m)
        stats = summary(p, targets)
        r = forecasts("valve", other, m)
        np.testing.assert_array_equal(p["difference"][0], r["difference"][0])
        np.testing.assert_array_equal(p["mean"], r["mean"])
        if m != "dictionary":
            for k in READOUTS:
                assert stats[k]["defect"] < 5e-7
