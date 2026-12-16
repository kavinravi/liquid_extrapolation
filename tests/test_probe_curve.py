"""Cross-check the certificate against the time-domain simulator and fresh inputs."""

import json
import numpy as np
import pytest

from plants import advance
from scripts.check_curve import DEN, validate, verify
from scripts.probe_curve import (
    DEST,
    TIMES,
    UNITS,
    extend,
    predict,
    response,
    traces,
    train,
)


@pytest.fixture(scope="module")
def model():
    z = np.loadtxt(DEST / "references.csv", delimiter=",", skiprows=1)
    fit = train(z)
    assert fit == json.loads((DEST / "model.json").read_text())
    assert fit["weights"][0] == [0] * 5
    return fit


def test_clean_continuation():
    a, b = np.meshgrid(np.linspace(0.4, 6, 15), np.r_[0, np.linspace(1, 3.6, 9)])
    z = traces(a[0], b[:, 0])
    t = np.linspace(0, 2.4, 97)
    y, d = advance("lag", 0, 0, 1, 0, t, a.reshape(-1, 1), b.reshape(-1, 1))
    assert z.shape == (150, 3)
    np.testing.assert_allclose(
        extend(z, 1000 * t), np.where(b.reshape(-1, 1), y, d), rtol=0, atol=1e-10
    )


def observe(model, a, b):
    data = []
    y = z = 0
    for u in model["commands"]:
        y, z = advance("lag", y, z, u / 1000, 0, 0.325, a, b)
        data.append(np.where(b, y, z))
    return np.array(data)


def test_rates_and_noise(model):
    result, rows = verify(model)
    assert result == json.loads((DEST / "certificate.json").read_text())
    assert result["margin"] / DEN > 0.009
    assert result["worst"] / DEN < 0.049
    a, b = np.meshgrid(np.linspace(0.4, 6, 281), np.r_[0, np.linspace(1, 3.6, 131)])
    a, b = a.ravel(), b.ravel()
    z = observe(model, a, b)
    cut = model["threshold"] / UNITS
    assert min(z[-1]) > cut + 0.005 and np.ptp(z[-1]) / 2 < cut - 0.005
    for t, weights, bound in zip(TIMES, model["weights"], rows, strict=True):
        b0, *w = np.array(weights) / UNITS
        y, d = advance("lag", 0, 0, 1, 0, t / 1000, a, b)
        delta = b0 + np.array(w) @ z - np.where(b, y, d)
        assert (
            abs(delta).max() + 0.005 * sum(abs(i) for i in w)
            <= bound["upper"] / DEN + 1e-12
        )


def test_unknown_mixtures_and_signed_paths(model):
    rng = np.random.default_rng(338451)
    for wire in ("positive", "differential"):
        for _ in range(128):
            a = rng.uniform(0.4, 6, 12)
            b = rng.uniform(1, 3.6, 12)
            b[::3] = 0
            weights = rng.dirichlet(np.ones(len(a)))
            if wire == "differential":
                weights = (weights - rng.dirichlet(np.ones(len(a)))) / 2
            z = observe(model, a, b) @ weights + 0.005 * rng.choice([-1, 1], 4)
            knots = np.r_[0, np.sort(rng.uniform(0, 2.4, 21)), 2.4]
            levels = rng.normal(size=len(knots) - 1)
            levels /= 1.001 * np.abs(np.diff(levels, prepend=0)).sum()
            pred = response(model, z, knots[:-1], levels, knots[1:])
            y = d = 0
            for u, t, p in zip(levels, np.diff(knots), pred, strict=True):
                y, d = advance("lag", y, d, u, 0, t, a, b)
                assert abs(p - weights @ np.where(b, y, d)) < 0.049
            assert predict(model, z, 0) == 0


def test_reject_bad_program_or_query(model):
    for x in (
        dict(commands=[1001] * 4),
        dict(threshold=0),
        dict(times=[0, 2401]),
        dict(weights=[[0, 0, 0, 0, 0.5]] * len(TIMES)),
    ):
        with pytest.raises(ValueError):
            validate(model | x)
    for start, levels in (
        ([0, 1], [1, -1]),
        ([0, 0], [1, 1]),
        ([0, 1], [1]),
        ([1], [0.1]),
    ):
        with pytest.raises(ValueError):
            response(model, np.zeros(4), start, levels, 1)
    for t in (np.nan, -0.1, 2.41):
        with pytest.raises(ValueError):
            response(model, np.zeros(4), [0], [1], t)
