import math

import numpy as np
import pytest
import torch
from numpy.polynomial.legendre import leggauss

import torus
from harness import TASKS
from scripts import endpoint as e
from torus.models import Line


@pytest.mark.parametrize("band,degree", [(1, 0), (1, 3), (2, 4)])
def test_compressed_gram_agrees_with_unstructured_design(band, degree):
    rng = np.random.default_rng(5)
    x = rng.random((423, 2))
    t = 1 + rng.random(len(x))
    y = rng.normal(size=(len(x), 3))
    observations = e.moments(x, t, y, band, degree)
    design = e.moments(x, t, np.ones((len(t), 1)), 2 * band, 2 * degree)
    phi = np.exp(2j * np.pi * x @ e.waves(band).T)
    features = (phi[:, :, None] * e.time_basis(t, degree)[:, None, :]).reshape(len(t), -1)
    empirical = features.conj().T @ features / len(t)
    np.testing.assert_allclose(e.gram(design, band, degree), empirical, rtol=1e-12, atol=2e-14)
    answer = e.project(design, observations, band, degree).reshape(-1, y.shape[1])
    np.testing.assert_allclose(answer, np.linalg.lstsq(features, y, rcond=None)[0], atol=2e-13)


def shear(c, d, amplitude):
    axis = np.arange(7) / 7
    gx, gy = np.meshgrid(axis, axis)
    x = np.stack([gx.ravel(), gy.ravel()], -1)
    nodes, w = leggauss(24)
    t = 1.5 + nodes / 2

    def y(xs, ts):
        a = ts * d + ts * amplitude * np.sinc(c * ts) * np.sin(math.tau * (xs[:, 0] + c * ts / 2))
        return np.stack(((c - 1) * ts, a), 1)

    u = np.repeat(x, len(t), axis=0)
    times = np.tile(t, len(x))
    coef = e.moments(u, times, y(u, times) * np.tile(w / 2 * len(w), len(x))[:, None], 2, 3)
    one = np.ones(len(x))
    unit = e.moments(x, one, y(x, one), 2, 0)
    velocity = np.zeros((9, 2), complex)
    velocity[4] = [c, d]
    velocity[7, 1] = -1j * amplitude / 2
    velocity[1, 1] = 1j * amplitude / 2
    return coef, unit, velocity


@pytest.mark.parametrize("window", ["basic", "pair", "boundary"])
def test_late_reading_recovery_and_one_exact_population_update(window):
    true, one, v = shear(1.21, -0.19, 0.44)
    sim, single, proposal = shear(0.79, 0.25, -0.23)
    a, b = e.arguments(true, one, window)
    coef, info = e.fit(a, b, [1.0, 0.0], 1)
    coef[4, 0] += 1.0
    np.testing.assert_allclose(coef, v, atol=3e-15)
    assert info["residual"] < 1e-13
    C, y = e.system(a, b, [1.0, 0.0], 1)
    diff, db = e.arguments(true - sim, one - single, window)
    M, z = e.system(diff, db, [0.0, 0.0], 1)
    constant, _ = e.system(a * 0, b * 0, [0.0, 0.0], 1)
    r = (M - constant) @ proposal.ravel() - z
    np.testing.assert_allclose(r, C @ proposal.ravel() - y, atol=2e-15)
    updated = proposal.ravel() - np.linalg.lstsq(C, r, rcond=None)[0]
    np.testing.assert_allclose(updated, v.ravel(), atol=4e-15)
    with pytest.raises(ValueError, match="Missing difference"):
        e.system(a, b, [1.0, 0.0], 2)


@pytest.mark.parametrize("band", [2, 4])
def test_coefficients_match_frozen_architecture(band):
    x = np.random.default_rng(band).random((37, 2))
    k = e.waves(band)
    rng = np.random.default_rng(246)
    v = rng.normal(size=k.shape) + 1j * rng.normal(size=k.shape)
    v = 0.1 * (v + v[::-1].conj())
    with torus.installed(), torch.inference_mode():
        net = Line(TASKS["torus_shear_unit"], 32, rule="mean", steps=8, band=band).double()
        e.assign(net, v)
        np.testing.assert_allclose(
            net.perturbation(torch.from_numpy(x)).numpy(),
            np.exp(2j * np.pi * x @ k.T) @ v,
            atol=1e-13,
        )
