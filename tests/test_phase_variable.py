import numpy as np

from scripts.phase_variable import sample, direct, predict_all
from scripts.interference_depth import alternatives
from phasecorrect import predict
import torch


def test_variable_derivative():
    x, rate = sample(234, 8, 0.14, "fixed")
    data = predict_all(x, rate, True)
    r = np.random.default_rng(432).normal(size=rate.shape)
    h = 1.0e-5
    for mode, key in (("reference", "true_gradient"), ("cubic", "approx_gradient")):

        def compute(v):
            if mode == "reference":
                return np.array([direct(a, b)[-1] for a, b in zip(x, v, strict=True)])
            return predict(torch.from_numpy(x), torch.from_numpy(v))[0][:, -1].numpy()

        ref = (compute(rate + h * r) - compute(rate - h * r)) / (2 * h)
        np.testing.assert_allclose(ref, (r * data[key]).sum((1, 2)), rtol=1.0e-6, atol=1.0e-10)
    y = dict(alternatives(x, rate, 2))["scan2"]
    np.testing.assert_allclose(y, data["scan2"], rtol=0, atol=1.0e-12)


def test_pairing():
    x, a = sample(301, 13, 0.12, "alternating")
    y, b = sample(301, 13, 0.12, "random")
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(x[:, 0], y[:, 0])
    np.testing.assert_array_equal(x[..., 5], y[..., 5])
    assert (x[:, 1:, 3] != x[:, :-1, 3]).all()
    d = predict_all(x, a, False)
    direct_y = dict(alternatives(x, a, 2))["full"]
    np.testing.assert_allclose(d["reference"], direct_y, rtol=0, atol=1.0e-12)


def test_quadrature_zero_in_reference():
    x, rates = sample(21001, 19, ((1 + 5**0.5) / 2) ** (-19 / 3), "alternating")
    d = predict_all(x[:1], rates[:1], False)
    assert abs(d["reference"][0, 0]) < 1.0e-75
