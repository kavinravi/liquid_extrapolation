"""Large regression and pointwise inversion for the weak backward equation."""

import math

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.integrate import solve_ivp

from harness.storage import require
from scripts import endpoint as e


def spatial(a, n):
    b = len(a) // 2
    require(n > 2 * b and a.shape[:2] == (2 * b + 1,) * 2, "Grid too small")
    indices = np.arange(-b, b + 1) % n
    z = np.zeros((n, n, *a.shape[2:]), complex)
    z[np.ix_(indices, indices)] = a
    return ifft2(z, axes=(0, 1), norm="forward").real


def spectral(grid, b):
    n = len(grid)
    require(n > 2 * b and grid.shape[1] == n, "Grid too small")
    indices = np.arange(-b, b + 1) % n
    z = fft2(grid, axes=(0, 1), norm="forward")
    return z[np.ix_(indices, indices)]


def multiply_gram(design, band, degree):
    """Real-linear action on conjugate-symmetric coefficients of real functions."""
    z, w = leggauss(2 * degree + 1)
    basis = e.time_basis(1.5 + z / 2, 2 * degree)
    low = basis[:, : degree + 1]
    products = np.einsum("ni,nj,nk,n->kij", low, low, basis, w / 2, optimize=True)
    moments = e.crop(design, 2 * band)[:, :, : 2 * degree + 1, 0]
    n = next_fast_len(4 * band + 1)
    kernel = np.ascontiguousarray(np.tensordot(spatial(moments, n), products, axes=(2, 0)))

    def apply(coeff):
        return spectral(kernel @ spatial(coeff, n), band)

    return apply


def regression(design, data, band, degree, steps=96, tol=1e-10):
    """Conjugate gradients on all real-valued columns, with independent step sizes."""
    require(
        len(design) >= 4 * band + 1
        and design.shape[2] >= 2 * degree + 1
        and len(data) >= 2 * band + 1
        and data.shape[2] > degree,
        "Missing regression statistics",
    )
    apply = multiply_gram(design, band, degree)
    r = np.ascontiguousarray(e.crop(data, band)[:, :, : degree + 1])
    np.testing.assert_allclose(r, r[::-1, ::-1].conj(), rtol=1e-10, atol=1e-14)
    r = (r + r[::-1, ::-1].conj()) / 2

    def dot(a, b):
        return np.einsum("ijkc,ijkc->c", a.conj(), b).real

    x = np.zeros_like(r)
    p = r.copy()
    rr = dot(r, r)
    scale = np.where(rr > 0, rr, 1)
    history = [np.sqrt(rr / scale)]
    for _ in range(steps):
        active = history[-1] > tol
        if not active.any():
            break
        u = apply(p)
        denom = dot(p, u)
        require((denom[active] > 0).all(), "Nonpositive design")
        alpha = np.divide(rr, denom, where=active, out=np.zeros_like(rr))
        x += alpha * p
        r -= alpha * u
        new = dot(r, r)
        p *= np.divide(new, rr, where=active, out=np.zeros_like(rr))
        p += r
        rr = new
        history.append(np.sqrt(rr / scale))
    return x, np.stack(history)


def invert(means, rates, n, band):
    """Solve the weak transport equation at each site, then retain low modes."""
    b = len(means) // 2
    wave = e.waves(b).reshape(*means.shape[:2], 2)
    grad = spatial(2j * np.pi * means[..., None] * wave[..., None, :], n)
    J = grad + np.eye(2)
    rhs = spatial(rates, n) + np.array([1.0, 0.0])
    velocity = np.linalg.solve(J, rhs[..., None])[..., 0]
    sv = np.linalg.svdvals(J)
    beta = spectral(velocity - [1.0, 0.0], band)
    return beta, {"smallest": sv.min(), "condition": sv.max() / sv.min()}


def real_matrix(beta):
    """Convert a two-dimensional Fourier series to a product of real bases."""
    d = math.isqrt(len(beta))
    b = d // 2
    require(d == 2 * b + 1 and beta.shape == (d**2, 2), "Wrong field size")
    k = np.arange(-b, b + 1)
    row = np.arange(d)
    T = np.zeros((d, d), complex)
    T[row, abs(k)] = 1
    T[row[k != 0], b + abs(k[k != 0])] = 1j * np.sign(k[k != 0])
    A = T.T @ beta.T.reshape(2, d, d) @ T
    np.testing.assert_allclose(A.imag, 0.0, atol=1e-12)
    return torch.from_numpy(A.real.copy())


def velocity(x, matrix):
    b = matrix.shape[1] // 2
    w = torch.arange(1, b + 1, dtype=torch.float64) * math.tau
    a = torch.from_numpy(x.T.copy()).unsqueeze(-1) * w
    u, v = torch.cat((torch.ones_like(a[..., :1]), a.cos(), a.sin()), -1)
    return ((u @ matrix) * v).sum(-1).numpy().T


def simulate(x, t, matrix, tol=2e-10):
    h = t.reshape(-1, 1)

    def rhs(_, y):
        v = velocity(y.reshape(-1, 2), matrix)
        v[:, 0] += 1
        return (h * v).ravel()

    result = solve_ivp(
        rhs, (0.0, 1.0), x.ravel(), method="DOP853", rtol=tol, atol=tol * 0.1, t_eval=[1.0]
    )
    require(result.success, result.message)
    delta = result.y[:, -1].reshape(-1, 2) - x
    delta[:, 0] -= h[:, 0]
    return delta, result.nfev
