from fractions import Fraction as F
from itertools import product
from math import factorial

import numpy as np
import pytest

from scripts import link_test as link
from scripts import link_replication as lr
from scripts.link_check import likelihood


def test_rational_bounds_in_finite_comparison():
    assert 2 * F("3.14") / F(".694") > 9

    def exp_upper(x, n=50):
        assert 0 < x < n
        return sum(x**i / factorial(i) for i in range(n)) + x**n / factorial(n) / (1 - x / (n + 1))

    w = F(91, 10)
    eps = F(6, 100)
    assert F(2 * 22, 7) / F(693, 1000) < w
    assert 9 + w * w < F("9.6") ** 2 and exp_upper(eps) * (1 + F("9.6") * eps) < F("1.68")
    assert exp_upper(2 * eps) < F("1.128")
    assert 128 * F(".128") * F(".354") * F(".4") / F(".839") < F("2.8")
    assert F(7, 8) * (F(1, 6) - F(3, 2 * (9 + 4 * 9**2))) > F(".14")
    lo = 1 - 1048576 * F(".005") * F(".000512") ** 2 / (8 * F(".995"))
    z = F("349536") * eps**2 * F(".4") ** 2 * F(".14") / F("1.68") ** 2
    hi = (exp_upper(F("1.4")) + 1 / (1 + F("1.4") + F("1.4") ** 2 / 2)) / (
        2 * sum(z**i / factorial(i) for i in range(50))
    )
    assert lo > F(".99982") and hi < F(".00011") and lo / hi > 9000


def test_warp_derivative_inverse_and_full_iteration():
    u = np.unique(np.r_[np.geomspace(1e-7, 0.86, 3001), np.linspace(0.001, 0.002, 1001)])
    x = np.r_[-u[::-1], 0, u]
    y, d = link.warp(x)
    assert d.min() > 0.39 and d.max() < 1.68
    np.testing.assert_allclose(link.inverse(y), x, atol=1e-14, rtol=1e-14)
    h = 1e-9
    np.testing.assert_allclose(
        (link.warp(x + h)[0] - link.warp(x - h)[0]) / (2 * h), d, atol=5e-6, rtol=0
    )
    for k in (1, 4, 2, 0.25, 0.125, 1 / 256):
        a, b, _ = link.laws(x, k)
        np.testing.assert_allclose(
            b, link.inverse(np.sqrt(k) * link.warp(0.4 * x)[0]), atol=2e-14, rtol=0
        )
        if k == 2:
            assert abs(a - b).max() > 0.02
        if k == 4:
            np.testing.assert_array_equal(a[abs(x) >= 0.005], b[abs(x) >= 0.005])


def test_independent_label_affinities():
    gaps = link.affinity(160)
    np.testing.assert_allclose(gaps, link.affinity(80), rtol=2e-6, atol=0)
    assert gaps[0] == 0 and 0 < gaps[1] < 0.005 * 0.000512**2 / (8 * 0.995)
    assert gaps[2] > 0.06**2 * 0.4**2 * 0.14 / 1.68**2
    for design, sizes in link.DESIGNS.items():
        assert sum(sizes) == 1048576 and all(n % 16 == 0 for n in sizes)
        a = np.exp(np.log1p(-gaps[: len(sizes)]) @ sizes)
        if design == "split":
            assert a * np.cosh(1.4) < 0.00011
        else:
            assert a * a > 0.99982


def test_folded_fit_and_fractional_steps():
    u = np.linspace(0, 1, 4097)
    line = np.array([0.27, 0.34, 0.4])
    groups = [link.fit(u, u[:, None] * line * r) for r in (1, 2, np.sqrt(2))]
    x = np.array([-1, -0.9, -0.3, 0, 0.01, 0.94, 1])
    for q in (1, 1.5, 2, 3.5, 4):
        for m in (2, 3):
            estimates = link.estimate(x, q, groups[:m], 2)
            assert len(estimates) == 6
            for values in estimates.values():
                np.testing.assert_allclose(values, 0.4 * x * 2 ** (-q), atol=2e-11, rtol=0)
    curve = np.array([0, 0.1, 0.4, -0.3, 2, 0.78])
    knots = np.linspace(0, 1, len(curve))
    v = link.project(curve[:, None], knots)[0]
    assert v[0] == 0 and np.all(v <= 0.95 + 0.02 * knots)
    assert np.all(np.diff(v - 0.02 * knots) >= -1e-15)


def test_test_record_likelihood_and_posteriors_match_enumeration():
    n = 5
    draws = link.sample(39992, n)
    _, key, mu, post, log_density = link.query(draws)
    other_p, other_d = likelihood(key, mu)
    np.testing.assert_allclose(other_p, post, atol=1e-14)
    np.testing.assert_allclose(other_d, log_density, atol=1e-14)
    paths = np.array(list(product((-1, 1), repeat=n)))
    prior = np.prod(1 + np.exp(-link.RATE / n) * paths[:, 1:] * paths[:, :-1], axis=1) / 2**n
    for i, (truth, assumption) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1), (2, 2))):
        signal = key[truth] * mu[assumption]
        mass = prior * np.prod(1 + paths * signal[:, None, :], axis=-1)
        np.testing.assert_allclose(mass @ paths[:, -1] / mass.sum(1), post[i], atol=1e-14)
        np.testing.assert_allclose(np.log(mass.sum(1)), log_density[i], atol=1e-14)


def test_pairing_on_training_draws():
    rows, bounds = [], []
    for seed in lr.SEEDS:
        for n in link.LENGTHS:
            for law in link.LAWS:
                for design in ("none", *link.DESIGNS):
                    tags = dict(seed=seed, law=law, n=n, design=design)
                    if law != "smooth":
                        bounds.append(tags | dict(bayes=float(law == "warp"), risk=0, other=0))
                    if design != "none":
                        for m in lr.METHODS:
                            loss = seed - 40000 - (design == "split")
                            rows.append(
                                tags | dict(model=m, mse=loss, sign_mse=loss, response=loss)
                            )
    summary = lr.summarize(rows, bounds)
    for r in summary:
        if r["metric"] == "bayes":
            assert r["mean"] == 0.5
        if r.get("control_design") == "original" and r["design"] == "split":
            assert r["low"] == r["high"] == 1 and r["wins"] == 96
    with pytest.raises(ValueError):
        lr.summarize(rows[:-1] + rows[:1], bounds)
