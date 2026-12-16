import numpy as np
import pytest

from differentials import ENDS, rapid_bank
from scripts.gap_controls import predict, choose, design, fit
from scripts.voltage_controls import fit as fit_previous, forecasts


def test_unrestricted_controls_and_linearity_against_reference():
    u = np.tile(np.r_[0, np.repeat(np.arange(30) % 3 - 1, 4)], (8, 1))
    gen = np.random.default_rng(503)
    data = np.arange(8), np.repeat(np.arange(4), 2), gen.normal(size=(8, 121))
    w = fit(u, data)
    ref = fit_previous(u, data)
    np.testing.assert_allclose(w["shared"], ref[6, 0.001], atol=1e-10)
    v = gen.normal(size=(2, 16))
    x, _ = rapid_bank(np.vstack((v, v[0] - v[1])), np.sign(np.sin(np.arange(16))))
    result = predict(x.double(), w, True)
    np.testing.assert_allclose(result["refit"][..., 0], list(forecasts(x, ref))[16][-1])
    for k, p in result.items():
        if k != "refit":
            np.testing.assert_allclose(p[0] - p[1], p[2], atol=5e-5, rtol=5e-5)
    np.testing.assert_allclose(
        result["mirror"][0, :, 0],
        10 * (v[0, 0] - v[0, np.isin(ENDS, [10, 40, 50, 80])]),
        atol=1e-5,
    )
    table = [dict(model=k, grid="id", rmse=int(k != "refit")) for k in predict(x, w)]
    assert choose(table) == "jump"
    table[1]["grid"] = "rapid"
    with pytest.raises(ValueError):
        choose(table)


def test_matrix_outer_product_and_axes():
    r = np.random.default_rng(74)
    b = r.normal(size=(3, 4, 6))
    w = r.normal(size=(6, 6))
    rhs = r.normal(size=(3, 6, 1))
    np.testing.assert_allclose(design(b, rhs) @ w.ravel(), (b @ w @ rhs)[..., 0])
