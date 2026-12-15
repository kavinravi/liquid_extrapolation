"""Local Taylor enclosures for the continuous-state point CfC. See notes/real_certificate.md."""

import math

import numpy as np

from .encoder import fixed_encoder

D = 64
EYE = np.eye(D)
NOISE = 1e-5


def sigmoid(x):
    """Avoid assuming a particular error bound for the platform exp or tanh library."""
    t = -np.clip(x, -40, 40) / 128
    a = np.full_like(t, 1 / math.factorial(12), dtype=np.float64)
    for i in range(11, -1, -1):
        a = a * t + 1 / math.factorial(i)
    for _ in range(7):
        a *= a
    return 1 / (1 + a)


def frob(x):
    return np.sqrt((x * x).sum((-1, -2)))


def operator(x):
    """Spectral upper bound from the Schatten fourth norm (with a rounding allowance)."""
    return np.sqrt(frob(x @ x.swapaxes(-1, -2))) + 1e-6 * frob(x) + 1e-12


def row_radius(matrix, gram, radius):
    """Max absolute value of each linear form over the centered ellipsoid."""
    squared = ((matrix @ gram) * matrix).sum(-1)
    return radius * np.sqrt(np.maximum(0, squared) + 1e-7)


class Enclosure:
    def __init__(self, weights):
        w = {k: v.astype(np.float64) for k, v in weights.items()}
        self.z, self.offset = fixed_encoder(w)
        self.n = len(self.z) - 3
        self.w = w["cell.backbone.weight"][:, D:]
        for part, attr in (("weight", "m"), ("bias", "b")):
            a, b, c, d = np.split(w["cell.heads." + part], 4)
            setattr(self, attr, np.concatenate((a, b, 0.24 * c + d)))
        self.linear = w["head.1.weight"] * w["head.0.weight"]
        self.linear -= self.linear.mean(1, keepdims=True)
        self.shift = w["head.1.weight"] @ w["head.0.bias"] + w["head.1.bias"]
        assert self.n in (4, 5) and self.w.shape == (D, D)
        assert self.m.shape == (3 * D, D) and self.b.shape == (3 * D,)
        assert max(np.abs(a).max() for a in w.values()) < 5
        assert np.abs(self.w).max() < 0.5 and np.abs(self.m).max() < 1
        for a in (self.w, self.m, w["cell.heads.weight"]):
            assert np.abs(a).sum(1).max() < 11.99
        assert np.abs(self.b).max() < 10 and np.abs(self.z).max() < 2
        assert np.abs(self.linear).max() < 5 and np.abs(self.shift).max() < 5
        forms = self.w.T @ (np.abs(self.m)[:, :, None] * self.w)
        self.silu_error = 0.25 * operator(forms) + 1e-8

    def margin(self, center, symbols, labels, radius):
        """Lower bound on the smallest correct vs incorrect output logit difference."""
        x = self.z[symbols] + center
        norm = np.sqrt(((x - x.mean(1, keepdims=True)) ** 2).mean(1) + 1e-5)
        u = self.linear[labels, None, :] - self.linear
        v = self.shift[labels, None] - self.shift
        score = (x[:, None, :] * u).sum(-1) + norm[:, None] * v
        lip = np.sqrt((u * u).sum(-1)) + np.abs(v) / 8
        lower = score - radius[:, None] * lip - 1e-7
        lower[np.arange(len(x)), labels] = np.inf
        return lower.min(1) / (norm + radius / 8 + 1e-9)

    def linearize(self, h, symbols):
        """Evaluate the center and Jacobian plus intermediates needed for a Taylor bound."""
        assert np.abs(h).max() < 1.01
        u = h @ self.w.T + self.offset[symbols]
        s = sigmoid(u)
        x = s * u
        raw = x @ self.m.T + self.b
        jac = (self.m * (s + x * (1 - s))[:, None, :]) @ self.w
        pair, gate = np.split(raw, [2 * D], axis=1)
        cand = 2 * sigmoid(2 * pair) - 1
        g = sigmoid(gate)
        slopes = np.concatenate((1 - cand * cand, g * (1 - g)), 1)
        p, q = np.split(cand, 2, axis=1)
        y = p + g * (q - p)
        a, b, c = np.split(jac * slopes[:, :, None], 3, axis=1)
        j = (1 - g)[:, :, None] * a + g[:, :, None] * b + (q - p)[:, :, None] * c
        return y, j, (raw, jac, slopes, g, q - p, a - b, c)

    def remainder(self, details, gram, radius, r):
        raw, jac, slopes, g, diff, gap, gate = details
        # Each row of raw has an independent quadratic remainder from the SiLU.
        quad = self.silu_error * r[:, None] ** 2
        change = row_radius(jac, gram, radius) + 1e-6 * r[:, None] + quad
        closest = np.maximum(0, np.abs(raw) - 1e-8 - change)
        p, c = np.split(closest, [2 * D], axis=1)
        tanh = 2 * sigmoid(2 * p) - 1
        logistic = sigmoid(c)
        # Beyond their respective peaks the absolute second derivatives decrease.
        dd = (
            np.concatenate(
                (
                    np.where(p > 0.659, 2 * tanh * (1 - tanh * tanh), 0.77),
                    np.where(c > 1.318, logistic * (1 - logistic) * (2 * logistic - 1), 0.097),
                ),
                axis=1,
            )
            + 1e-7
        )
        second = (slopes + 1e-7) * quad + 0.5 * dd * change**2
        ep, eq, eg = np.split(second, 3, axis=1)
        gate_change = row_radius(gate, gram, radius) + 2e-5 * r[:, None] + eg
        gap_change = row_radius(gap, gram, radius) + 2e-5 * r[:, None] + ep + eq
        error = (
            (1 - g + 1e-7) * ep
            + (g + 1e-7) * eq
            + (np.abs(diff) + 1e-7) * eg
            + gate_change * gap_change
        )
        return np.sqrt((error**2).sum(1)) + 2e-5 * r + 1e-7 + NOISE

    def advance(self, h, symbols, gram, radius, r):
        """Enclose all images in y + radius * E(P), with an extra perturbation every step."""
        assert np.max(r) <= 0.25 and 0.001 <= radius <= 0.1 and frob(gram).max() < 500
        y, j, details = self.linearize(h, symbols)
        assert frob(j).max() < 10 and frob(details[1]).max() < 50
        err = self.remainder(details, gram, radius, r) / radius
        left = j @ gram @ j.swapaxes(1, 2)
        sym = (left + left.swapaxes(1, 2)) / 2 + 1e-8 * EYE
        ub = operator(sym)
        beta = np.clip(err / np.sqrt(ub), 1e-6, 10)
        a = 1 + beta
        b = (1 + 1 / beta) * err**2
        assert b.max() < 1e4
        shape = a[:, None, None] * sym + (b + 1e-8)[:, None, None] * EYE
        new_r = radius * np.sqrt(a * ub + b + 3e-8) + 1e-10
        return y, shape, new_r
