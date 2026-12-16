"""Check the barycentric counterexample independently of the step formula."""

from itertools import product
import numpy as np
from scipy.linalg import expm

from plants import advance
from scripts.affine_obstruction import P, Q, SHARE, SCALE, diff, proof
from scripts.transient_bound import BIAS, UNITS


def step(filters, t):
    def cascade(a, b):
        a, b = a / 1000, b / 1000
        field = np.array([[-a, 0, a], [b, -b, 0], [0, 0, 0]])
        return expm(t * field)[int(b > 0), 2]

    return sum(k * cascade(a, b) / 100000 for k, a, b in filters)


def readings(filters, levels, lengths):
    out = []
    for weight, a, b in filters:
        y = z = 0
        path = []
        for u, t in zip(levels, lengths, strict=True):
            y, z = advance("lag", y, z, u, 0, t, a / 1000, b / 1000)
            path.append(y if b else z)
        out.append(np.array(path) * weight / 100000)
    return np.sum(out, axis=0)


def test_matrix_exponential_and_offset():
    r = SHARE / 100
    for i, j in ((0, 1), (1, 400), (21, 50), (13, 10), (12, 5)):
        p, q = step(P, i / j), step(Q, i / j)
        expected = p - ((1 - r) * q + r * (q - p) / 2)
        a, b = diff(i, j)
        assert a / SCALE <= expected <= b / SCALE
    c = proof()
    low, high = c["required_offset"]
    assert 0 < low < BIAS * SCALE // UNITS < high
    assert c["affine_lower"] > 0.05859 * SCALE and c["max_difference"] < 0.01 * SCALE


def test_feasible_noise_and_affine_identity():
    rng = np.random.default_rng(153451)
    r = SHARE / 100
    tp, tq = step(P, 2.4), step(Q, 2.4)
    tv = (tq - tp) / 2
    # Include all sign corners on the longest holds, plus arbitrary short holds.
    corners = np.array(list(product([-1.0, 1.0], repeat=4))).T
    u = np.c_[corners, rng.uniform(-1, 1, (4, 16384))]
    t = np.c_[np.full_like(corners, 0.325), rng.uniform(0, 0.325, (4, 16384))]
    p = readings(P, u, t)
    q = readings(Q, u, t)
    v = (q - p) / 2
    offset = (p - ((1 - r) * q + r * v)) / 2
    assert abs(offset).max() < 0.005
    p, q, v = p - offset, q + offset, v + offset
    np.testing.assert_allclose(p, (1 - r) * q + r * v, atol=2e-15, rtol=0)
    # Free slope and intercept can both depend on the complete known experiment.
    w = rng.uniform(-6, 6, size=u.shape)
    bias = rng.normal(size=t.shape[1])
    errors = [
        bias + (w * read).sum(0) - truth for read, truth in ((p, tp), (q, tq), (v, tv))
    ]
    a, b, c = errors
    np.testing.assert_allclose(
        (1 - r) * b + r * c - a, tp - (1 - r) * tq - r * tv, atol=1e-13, rtol=0
    )
    assert np.max(np.abs(errors), axis=0).min() > 0.05859
