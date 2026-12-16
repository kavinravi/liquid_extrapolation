"""Independent checks on the positive-time construction in notes/rotation_memory.md."""

from math import comb
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.linalg import expm_frechet
from scipy.spatial.transform import Rotation
from sympy import Matrix

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def design(m):
    if m not in (3, 4):
        raise ValueError(m)
    q = 3 * m - 3
    a = [
        [8, 0, 0],
        [8, 1, 0],
        [8, -1, 0],
        [8, 0, 1],
        [8, 0, -1],
        [8, 1, 1],
        [9, 0, 0],
        [9, 1, 0],
        [9, 0, 1],
    ][:q]
    # Integer evaluations up to a nonzero scaling of each column.
    det = Matrix([[x * x, y * y, z * z, x * y, x * z, y * z, x, y, z][:q] for x, y, z in a]).det()
    assert det
    return np.array(a + [a[0]]) / 32, int(det)


def holds(m, p):
    a, _ = design(m)
    n = 2 * p + 1
    h = np.array([1 / (n * (2 * n) ** j) for j in range(len(a))])
    u = np.vstack([2 * a[:-1] - a[1:], a[-1]])
    assert np.linalg.norm(u, axis=1).max() < 1
    length = np.r_[h[:-1] / 2, h[-1]]
    return n, length, np.column_stack([u, np.ones(len(a))])[:, :m]


def physical(m, p):
    """Compare direct differentiation of every site with the transported formula."""
    A = np.array([[18, 3, -1, 1], [-2, 16, 4, -1], [3, -1, 17, 2]])[:, :m] / 16
    n, length, u = holds(m, p)
    q = len(u) - 1
    step = (u @ A.T) * length[:, None]
    rot = Rotation.from_rotvec(step).as_matrix()
    # Expand actual holds. Negative indices mark the first base hold of each level-q block.
    block = [-1] + [q] * (n - 1) + [q - 1]
    for j in reversed(range(q - 1)):
        block = block * n + [j]
    word = np.array(block * n)
    sites = np.flatnonzero(word < 0)
    assert len(sites) == n**q and abs(length[word].sum() - 1) < 1e-13
    np.testing.assert_allclose(length[word] @ u[word, :3], design(m)[0][0], atol=1e-13)

    # Differentiate divided by site duration to avoid comparing tiny numbers.
    def skew(x):
        return np.cross(x, np.eye(3)).T

    B = expm_frechet(skew(step[-1]), skew(A[:, 2]), compute_expm=False)
    forward = np.empty((len(sites), 3))
    left = np.eye(3)[:, 1]
    i = 0
    for j in word:
        if j < 0:
            forward[i] = B @ left
            i += 1
        left = rot[j] @ left
    direct = np.empty(len(sites))
    right = np.eye(3)[0]
    for j in word[::-1]:
        if j < 0:
            i -= 1
            direct[i] = right @ forward[i]
        right = right @ rot[j]
    # Independently compute the product of powers from a site's base-n digits.
    r = rot[-1]
    D = r.T @ B
    v = D[[2, 0, 1], [1, 2, 0]]
    for j in reversed(range(q)):
        r = rot[j] @ np.linalg.matrix_power(r, n)
        powers = np.array([np.linalg.matrix_power(r.T, k) for k in range(n)])
        v = (powers @ v.reshape(-1, 3).T).transpose(0, 2, 1).reshape(-1, 3)
    full = np.linalg.matrix_power(r, n)
    transported = np.cross(v, [0, 1, 0]) @ full[0]
    err = float(np.max(abs(direct - transported)))
    assert err < 2e-10 and abs(left[0] - full[0, 1]) < 2e-10
    return dict(
        m=m,
        p=p,
        holds=len(word),
        sites=len(sites),
        min_duration=length[-1],
        max_norm=np.linalg.norm(u[:, :3], axis=1).max(),
        max_error=err,
    )


def power_check(m, p):
    """Evaluate the alternating polynomials without factoring. Some terms cancel to 160 digits."""
    n, _, inputs = holds(m, p)
    q = len(inputs) - 1
    with mp.workdps(260):
        identity = mp.eye(3)

        def rotation(v):
            x, y, z = v
            t = mp.norm(v)
            w = mp.matrix([[0, -z, y], [z, 0, -x], [-y, x, 0]]) / t
            return identity + mp.sin(t) * w + (1 - mp.cos(t)) * w * w

        def axis(C):
            return mp.matrix([C[2, 1] - C[1, 2], C[0, 2] - C[2, 0], C[1, 0] - C[0, 1]])

        # At [identity 0] the right derivative per unit time is the average inverse transport.
        delta = mp.mpf(1) / (n * (2 * n) ** q)
        t = delta / 4
        R = rotation(mp.matrix([t, 0, 0]))
        v = mp.matrix([0, (1 - mp.cos(t)) / t, mp.sin(t) / t])
        worst = mp.mpf(0)
        for j in reversed(range(q)):
            h = mp.mpf(1) / (n * (2 * n) ** j)
            R = rotation(mp.matrix(inputs[j, :3].tolist()) * (h / 2)) * R**n
            C = R.T
            a = axis(C)
            P = identity - a * a.T / (a.T * a)[0]
            lam = 3 - sum(C[i, i] for i in range(3))
            assert lam > 0
            powers = [C**i for i in range(n)]
            for r in range(1, p + 1):
                computed = sum(
                    (-1) ** (r + k) * comb(2 * r, k) * powers[p - r + k] for k in range(2 * r + 1)
                )
                worst = max(worst, mp.norm(computed / lam**r - powers[p] * P))
            v = powers[p] * P * v
        H = float((R**n * mp.matrix([-v[2], 0, v[0]]))[0])
        assert worst < mp.mpf("1e-65") and H < -0.5
        return dict(
            m=m, p=p, rank=q, integer_det=design(m)[1], H=H, relative_error=mp.nstr(worst, 8)
        )


def run():
    if not __debug__:
        raise RuntimeError("Proof checks require assertions")
    out = OUT / "rotation_memory"
    out.mkdir(exist_ok=True)
    write_csv(out / "records.csv", [physical(m, p) for m, p in [(3, 1), (3, 2), (4, 1)]])
    write_csv(out / "powers.csv", [power_check(m, p) for m in (3, 4) for p in range(1, 7)])
    paths = (Path(__file__), ROOT / "notes/rotation_memory.md")
    write_json(
        out / "manifest.json",
        dict(
            sources={str(f.relative_to(ROOT)): file_hash(f) for f in paths},
            files={n: file_hash(out / n) for n in ("records.csv", "powers.csv")},
            mpmath=mp.__version__,
            decimal_places=260,
        ),
    )


if __name__ == "__main__":
    run()
