from itertools import product

import numpy as np
import torch

import readouts as r
from harness import TASKS
from scripts import readout_paths as tools


def parameters(law):
    drift, shear, sensor = r.system(53713, law)
    return np.c_[drift, shear.reshape(2, 4) * np.array([[1], [-1]])], sensor.ravel()


def test_insert_exact_sequences_and_precision():
    theta, alpha = parameters("ripple")
    with r.installed():
        task = TASKS["readouts_ripple"]
        x = r.generate(71, "chain", 34)
        y = r.simulate(x, r.system(53713, "ripple"))[1]
        for dtype, bound in [(torch.float32, 4e-4), (torch.float64, 1e-12)]:
            net = tools.insert(task, theta, alpha, "shear2", dtype)
            out = net(torch.tensor(x, dtype=dtype)).detach().numpy()
            np.testing.assert_array_equal(out[:, :-1], 0)
            np.testing.assert_allclose(y, out[:, -1, 0], rtol=0, atol=bound)


def test_enumeration_and_persistent_speed():
    theta, alpha = parameters("blindp")
    x = r.generate(41, "mixed", 9)
    v, shear, b = r.system(53713, "blindp")
    # Exercise both B harmonics, even though Blind has only one.
    shear[1, 1] = [0.12, -0.07]
    theta[1, -2:] = -shear[1, 1]
    pred, trace = tools.forecasts(x, theta, alpha)
    for i, signs in enumerate(product([1, -1], repeat=2)):
        values = []
        for sample in x:
            z = sample[:1, :2].astype(float)
            labels = iter(signs[::-1])
            for cmd, _, t in sample[:, 2:]:
                if cmd == 0:
                    v[0, 1] = next(labels)
                z = r.step(z, np.array([int(cmd)]), np.array([float(t)]), v, shear)
            values.append(r.observe(z, b)[0])
        np.testing.assert_allclose(trace["redrawn"][:, i], values, rtol=0, atol=2e-14)
    np.testing.assert_allclose(pred["pair"], trace["redrawn"][:, [0, -1]].mean(1), atol=1e-14)
    fine, _ = tools.forecasts(r.generate(41, "fine", 9), theta, alpha)
    for k in set(pred) - {"redraw"}:
        np.testing.assert_allclose(pred[k], fine[k], atol=3e-14, rtol=0)
    assert np.abs(pred["redraw"] - fine["redraw"]).max() > 0.1
    z, w = tools.rule(8)
    np.testing.assert_allclose([w.sum(), z @ w, z**2 @ w], [1, 0, 1 + 0.01 / 3], atol=1e-14)
