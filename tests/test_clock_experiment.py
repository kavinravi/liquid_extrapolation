from itertools import product

import numpy as np
import pytest

from scripts import clock_experiment as ce


def test_density_and_bayes_risk():
    law = ce.system(36991)
    shape, rate, _ = law
    z = np.random.default_rng(36993).random((4, 6, 5))
    z[1:3] = 2 * z[1:3] - 1
    raw = {}
    k, _, v = ce.test_bank(z, law, raw)
    mean = ce.G * ce.field(shape, *z[1:3]) / np.sqrt(5)
    patterns = np.array(list(product((-1, 1), repeat=5)))
    transition = np.exp(-rate / 5)
    weights = 0.5 * np.prod((1 + transition * patterns[:, 1:] * patterns[:, :-1]) / 2, axis=1)
    np.testing.assert_allclose(weights.sum(), 1)
    for i, (sample, assumed) in enumerate(((0, 0), (1, 1), (1, 2), (2, 1), (2, 2))):
        a = mean * np.exp(ce.gains(law[2], ce.L)[assumed])
        mass = weights * np.prod(1 + (np.tanh(a) * k[sample])[:, None, :] * patterns, axis=-1)
        np.testing.assert_allclose(np.log(mass.sum(1)), raw["density"][i], atol=2e-14)
        np.testing.assert_allclose(
            mass @ patterns[:, -1] / mass.sum(1), raw["posterior"][i], atol=2e-14
        )
    np.testing.assert_array_equal(v, raw["posterior"][[0, 1, 4]])
    for j in (0, 1):
        d = np.exp(raw["density"][1 + 2 * j : 3 + 2 * j])
        p = d / d.sum(0)
        y = raw["posterior"][1 + 2 * j : 3 + 2 * j]
        np.testing.assert_allclose(p[1], raw["prob"][j])
        np.testing.assert_allclose(
            (p * y**2).sum(0) - (p * y).sum(0) ** 2, raw["bayes"][j], atol=2e-14
        )


def test_shapes_and_spacings():
    for p in (0.44, 0.56):
        for x in (-ce.D, 0):
            assert len(set(ce.gains(p, x))) == 1
        for x in np.linspace(-ce.D, ce.L, 100):
            assert max(abs(ce.gains(p, x))) < 1
    for n in ce.BUDGETS:
        for x, y, count in ce.designs(n // 2).values():
            assert -ce.D <= x < y <= ce.T and count % 16 == 0 and 128 <= count <= n // 2 - 128


def test_scalar_likelihood():
    a = np.array([-1.0, 1.0, -1.0, 1.0]) * 0.25
    for r in (-1.0, -0.6, 0.0, 0.2, 1.0):
        b, lo, hi = ce.calibration(a, np.tanh(a * np.exp(r)))
        assert abs(b - r) < 1e-11 and lo >= 0 and hi <= 0
    assert ce.calibration(a, np.sign(a))[0] == 1
    assert ce.calibration(a, -np.sign(a))[0] == -1
    with pytest.raises(ValueError):
        ce.calibration(np.zeros(4), a)


def test_pairing_and_worst_world(monkeypatch):
    monkeypatch.setattr(ce, "SEEDS", range(10, 14))
    monkeypatch.setattr(ce, "BUDGETS", (16384,))
    models = [
        m + s for m in ce.designs(8192) for s in ("", "_shrunk", "_known", "_known_shrunk")
    ] + ["joint", "half", "power", "given"]
    rows = [
        dict(
            seed=s,
            budget=16384,
            world=w,
            model=m,
            mse=s + i + int(m == "half"),
            error=0,
            clipped=False,
            sign_mse=0.3,
        )
        for m in models
        for i, w in enumerate(ce.WORLDS)
        for s in ce.SEEDS
    ]
    bounds = [dict(seed=s, lower=0.2, separation=0.25, accuracy=0.4) for s in ce.SEEDS]
    scores, pairs = ce.summarize(rows, bounds)
    assert len(pairs) == 6 * 25 and len(scores) == 28 * 7 + 3
    assert all(r["mean"] == 1 and r["low"] == 1 for r in pairs if r["control"] == "half")
    assert {r["worst_world"] for r in scores if r["world"] == "worst"} == {ce.WORLDS[-1]}
    with pytest.raises(ValueError):
        ce.summarize(rows[:-1], bounds)
