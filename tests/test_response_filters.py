import numpy as np
import pytest

from scripts import response_filters as f


def test_filters_compose_exactly_on_holds():
    rng = np.random.default_rng(8)
    for k in (2, 3):
        u = rng.random((8, 24, k))
        if k == 3:
            u[:, :, 1] = u[:, :, 1] > 0.5
        split = u.repeat(3, axis=1)
        split[..., -1] /= 3
        np.testing.assert_allclose(f.memory(u), f.memory(split)[:, 2::3], atol=1e-13)
    with pytest.raises(ValueError):
        f.memory(np.zeros((8, 24, 4)))


def test_streaming_fit_no_state_leakage(monkeypatch):
    monkeypatch.setattr(f, "CHUNK", 7)
    rng = np.random.default_rng(11)
    x = rng.random((30, 24, 4))
    x[:, :, 2] = x[:, :, 2] > 0.5
    y = rng.normal(size=(30, 24, 1))
    design = f.design(x, 1).reshape(720, -1)
    weights = f.fit(x, y)
    prediction = f.predict(weights, x, 1)
    for j, k in enumerate((25, 61)):
        a = np.vstack([design[:, :k], np.sqrt(720e-9) * np.eye(k)])
        ref = np.linalg.lstsq(a, np.r_[y.ravel(), np.zeros(k)], rcond=None)[0]
        np.testing.assert_allclose(
            prediction[..., j].ravel(), design[:, :k] @ ref, atol=1e-7, rtol=1e-7
        )
    x[..., 0] = np.nan
    assert np.array_equal(f.predict(weights, x, 1), prediction)
    x[:, 15:, 1] = 10
    np.testing.assert_array_equal(f.predict(weights, x, 1)[:, :15], prediction[:, :15])
