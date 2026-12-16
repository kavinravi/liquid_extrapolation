"""Weak backward equation for periodic velocities from one late reading per start."""

import math
from functools import lru_cache

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss, legvander
from scipy.linalg import solve

from harness.storage import require


@lru_cache(maxsize=32)
def waves(band):
    axis = np.arange(-band, band + 1)
    return np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)


def time_basis(t, degree):
    return legvander(2 * t - 3, degree) * np.sqrt(2 * np.arange(degree + 1) + 1)


def moments(x, t, y, band, degree):
    """Empirical coefficients, stored with signed spatial index (-B to B) on each axis."""
    require(
        x.shape == (len(t), 2) and len(t) == len(y) > 0 and y.ndim == 2 and t.ndim == 1,
        "Invalid responses",
    )
    n = 2 * band + 1
    table = np.zeros((n**2, (degree + 1) * y.shape[1]), complex)
    axis = np.arange(-band, band + 1)
    for i in range(0, len(x), 1024):
        ix = slice(i, i + 1024)
        u, v = np.exp(-2j * np.pi * x[ix].T[..., None] * axis)
        phi = (u[:, :, None] * v[:, None, :]).reshape(len(u), -1)
        response = time_basis(t[ix], degree)[:, :, None] * y[ix, None, :]
        table += phi.T @ response.reshape(len(u), -1)
    return table.reshape(n, n, degree + 1, -1) / len(t)


def crop(table, band):
    center = len(table) // 2
    if band > center:
        pad = band - center
        return np.pad(table, [(pad, pad), (pad, pad)] + [(0, 0)] * (table.ndim - 2))
    region = slice(center - band, center + band + 1)
    return table[region, region]


def gram(design, band, degree):
    """Use pairwise differences of spatial frequencies instead of a full sample matrix."""
    z, w = leggauss(2 * degree + 1)
    basis = time_basis(1.5 + z / 2, 2 * degree)
    low = basis[:, : degree + 1]
    products = np.einsum("ni,nj,nk,n->kij", low, low, basis, w / 2, optimize=True)
    sample = crop(design, 2 * band)[:, :, : 2 * degree + 1, 0]
    blocks = np.tensordot(sample, products, axes=(2, 0))
    k = waves(band)
    diff = k[:, None, :] - k[None, :, :] + 2 * band
    size = len(k) * (degree + 1)
    matrix = blocks[diff[..., 0], diff[..., 1]]
    return matrix.transpose(0, 2, 1, 3).reshape(size, size)


def project(design, observations, band, degree):
    rhs = crop(observations, band)[:, :, : degree + 1]
    matrix = gram(design, band, degree)
    coeff = solve(matrix, rhs.reshape(-1, rhs.shape[-1]), assume_a="pos", overwrite_a=True)
    return coeff.reshape(rhs.shape)


@lru_cache(maxsize=1)
def weights():
    """Time tests in orthonormal coordinates, followed by their t derivatives."""
    nodes, w = leggauss(4)
    z = (nodes + 1) / 2
    a = 6 * z * (1 - z)
    d = 6 - 12 * z
    vals = np.stack([a, 2 * (1 - z) * a, 2 * z * a, 2 * (1 - z)])
    derivatives = np.stack([d, 2 * (1 - z) * d - 2 * a, 2 * z * d + 2 * a, -2 * np.ones_like(z)])
    test = w[:, None] / 2 * time_basis(1 + z, 3)
    return vals @ test, derivatives @ test


def arguments(coef, unit, window):
    """Return integrals of the centered response and its weak time derivative."""
    a, d = weights()
    ix = {"basic": [0], "pair": [1, 2], "boundary": [0, 3]}[window]

    def evaluate(matrix):
        return np.einsum("wj,uvjc->wuvc", matrix[ix], coef[:, :, :4, :])

    means, rates = evaluate(a), -evaluate(d)
    if window == "boundary":
        rates[-1] -= 2 * unit[:, :, 0]
    return means, rates


def system(means, rates, reference, band, test=None):
    """Stack frequency, time weight and physical component. Unknowns are total velocities."""
    if test is None:
        test = band
    p, k = waves(band), waves(test)
    n = (means.shape[1] - 1) // 2
    require(
        n >= band + test
        and means.shape == rates.shape
        and means.shape[1:] == (2 * n + 1, 2 * n + 1, 2)
        and test >= band > 0,
        "Missing difference frequencies",
    )
    diff = k[:, None, :] - p[None, :, :]
    a = means[:, n + diff[..., 0], n + diff[..., 1]]
    identity = (diff == 0).all(-1)[:, :, None, None] * np.eye(2)
    C = identity + 2j * np.pi * a[..., None] * diff[..., None, :]
    y = rates[:, n + k[:, 0], n + k[:, 1]].copy()
    y[:, len(k) // 2] += reference
    return C.swapaxes(2, 3).reshape(y.size, 2 * len(p)), y.ravel()


def fit(means, rates, reference, band):
    C, y = system(means, rates, reference, band)
    beta, _, rank, sv = np.linalg.lstsq(C, y, rcond=None)
    require(rank == C.shape[1] and np.isfinite(beta).all(), "Rank deficient weak equation")
    residual = np.linalg.norm(C @ beta - y)
    beta = beta.reshape(-1, 2)
    np.testing.assert_allclose(beta, beta[::-1].conj(), rtol=1e-10, atol=1e-11)
    beta = (beta + beta[::-1].conj()) / 2
    beta[len(beta) // 2, 0] -= 1.0
    return beta, dict(condition=sv[0] / sv[-1], smallest=sv[-1], residual=residual)


@torch.no_grad()
def assign(net, beta):
    """Transfer complex Fourier coefficients to the original real cosine and sine model."""
    center = (len(beta) - 1) // 2
    band = (math.isqrt(len(beta)) - 1) // 2
    np.testing.assert_array_equal(net.k.numpy(), waves(band)[center + 1 :])
    positive = beta[center + 1 :]
    net.offset.copy_(torch.from_numpy(beta[center].real.copy()))
    coefs = 2 * np.stack([positive.real, -positive.imag], 1)
    net.raw.copy_(torch.from_numpy(coefs) * net.scale[:, None, None])
    return net
