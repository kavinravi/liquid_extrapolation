"""Trajectory alignment and scale checks for the fixed magnetic basis."""

import numpy as np
import pytest

from flux.data import PAST, META, FEATURES
from scripts.field_controls import bases, fit, TIMES, BENDS
from scripts.flux_controls import design


def example():
    rng = np.random.default_rng(97411)
    x = np.zeros((5, 16, FEATURES))
    x[:, 0, :META] = rng.normal(size=(5, META)) * 0.02
    x[:, :, META : META + 3] = [3.0, -0.4, 2.0]
    x[:, :, META + 3] = rng.normal(size=(5, 16)) * 0.01
    x[:, :, META + 4 :] = 4.0
    return x


def test_basis_against_existing_operators():
    x = example()
    ref = design(x)[1]["bank"]
    data = {k: v for k, v, _ in bases(x)}
    assert len(data) == len(TIMES) * len(BENDS)
    basis = data[0, "linear"]
    np.testing.assert_allclose(basis[:, :, :6], ref[:, :, :6])
    np.testing.assert_allclose(basis[:, :, 6:14], ref[:, :, 30:38])
    np.testing.assert_allclose(basis[:, :, 14:26], ref[:, :, 18:30], rtol=0, atol=1e-14)
    np.testing.assert_allclose(basis[:, :, 26:], basis[:, :, :26] * (-0.4))
    refined = x.repeat(2, axis=1)
    refined[:, 1:, :META] = 0
    refined[:, :, META + 4 :] /= 2
    y = x[:, :, META + 3]
    refined[:, ::2, META + 3] = (np.column_stack((x[:, 0, PAST], y[:, :-1])) + y) * 0.5
    for key, q, _ in bases(refined):
        np.testing.assert_allclose(q[:, 1::2], data[key], rtol=0, atol=5e-13)


def test_fit_and_target_dimension():
    x = example()
    target = (x[:, :, META + 3] - x[:, 0:1, PAST]) * 2
    assert all((q == 0).all() for q in fit(x, target[:, :, None]).values())
    target[0, 0] = np.nan
    with pytest.raises(ValueError):
        fit(x, target[:, :, None])
