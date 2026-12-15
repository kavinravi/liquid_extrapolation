"""Check nonlinear stage order in an exact polynomial quotient, independently of root finding."""

from fractions import Fraction as Q
from math import comb, prod, sqrt
from pathlib import Path

import numpy as np

from collocation import rule
from offgrid.tableau import choose
from scripts.check_tableau import orbit, trees
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def thiran(m, t):
    """Coefficients in *ascending* powers of the discrete transition."""
    a = [Q(1)]
    for j in range(m):
        a.append(-a[-1] * (m - j) * (t - m + j) / ((j + 1) * (t + 1 + j)))
    return a


def check_scalar(m, t):
    a = thiran(m, t)
    # Expand the numerator minus z^t times the denominator at z=1.
    for p in range(2 * m + 2):
        rem = sum(x * (choose(m - j, p) - choose(t + j, p)) for j, x in enumerate(a)) / sum(a)
        if p <= 2 * m:
            assert rem == 0
    bound = -choose(t + m, 2 * m + 1) / comb(2 * m, m)
    assert (-1) ** m * rem == bound > 0
    c, b, r = rule(float(t))
    w = b * (float(t) - c)
    k = r[:-1, 1:]
    gain = np.linalg.norm(k * np.sqrt(w[:, None] / w[None, :]), 2)
    assert gain < sqrt(m / (float(t) + 1))
    # Similarity-transformed feedback block is strictly contractive.
    metric = np.r_[1, b]
    loss = np.max(np.abs(r.T @ (np.r_[b, 1][:, None] * r) - np.diag(metric)))
    z = np.exp(2j * np.pi * np.arange(101) / 101)

    def evaluate(coeffs):
        return np.polynomial.polynomial.polyval(z, list(map(float, coeffs)))

    expected = evaluate(a[::-1]) / evaluate(a)
    internal = np.linalg.solve(np.eye(m) - z[:, None, None] * k, r[:-1, 0])
    actual = r[-1, 0] + z * (internal @ r[-1, 1:])
    err = float(abs(actual - expected).max())
    assert max(loss, err) < 1.0e-9
    return dict(
        m=m,
        t=str(t),
        leading=str(rem),
        gain=gain,
        upper=sqrt(m / (float(t) + 1)),
        energy=loss,
        scalar=err,
    )


def orthogonal(t, m):
    # Monic polynomials by the exact three-term recurrence.
    prev, p = [], [Q(1)]
    for j in range(m):
        beta = (t * t - j * j) * j * j / (4 * (4 * j * j - 1))
        nxt = [Q(0), *p]
        for i, z in enumerate(p):
            nxt[i] -= (t - 1) * z / 2
        for i, z in enumerate(prev):
            nxt[i] -= beta * z
        prev, p = p, nxt
    return p


def check_trees(m, t):
    """Replace evaluation at all Gaussian nodes by reduction modulo their monic polynomial."""
    poly = orthogonal(t, m)
    assert poly[-1] == 1

    def reduce_poly(p):
        while len(p) > m:
            last = p.pop()
            for j in range(m):
                p[len(p) - m + j] -= poly[j] * last
        return p

    def product(p, q):
        r = [Q(0)] * (len(p) + len(q) - 1)
        for i, v in enumerate(p):
            for j, w in enumerate(q):
                r[i + j] += v * w
        return reduce_poly(r)

    def integral(p):
        # Invert the forward difference on polynomials with zero constant term.
        q = [Q(0)] * (len(p) + 1)
        for i in reversed(range(len(p))):
            q[i + 1] = (p[i] - sum(comb(j, i) * q[j] for j in range(i + 2, len(q)))) / (i + 1)
        return q

    count = [0] * (2 * m)
    stages, exact = [], []
    for order, children in trees(2 * m):
        v = [Q(1)]
        for j in children:
            v = product(v, stages[j])
        p = integral(v)
        exact_values = [0]
        for i in range(2 * m):
            exact_values.append(exact_values[-1] + prod(exact[j][i] for j in children))
        assert sum(x * t**i for i, x in enumerate(p)) == orbit(t, exact_values[: order + 1])
        stages.append(reduce_poly(p))
        exact.append(exact_values)
        count[order - 1] += 1
    return count


def run():
    if not __debug__:
        raise RuntimeError("Checks use assertions")
    scalar, nonlinear = [], []
    for m in range(1, 13):
        for gap in (Q(1, 2), Q(7, 8), Q(1, 3)):
            t = m - gap
            scalar.append(check_scalar(m, t))
            if m <= 6 and gap != Q(7, 8):
                for p, n in enumerate(check_trees(m, t), 1):
                    nonlinear.append(dict(m=m, t=str(t), degree=p, trees=n))
        print(m, flush=True)
    folder = OUT / "collocation"
    folder.mkdir(exist_ok=True)
    write_csv(folder / "scalar.csv", scalar)
    write_csv(folder / "trees.csv", nonlinear)
    sources = [
        Path(__file__),
        ROOT / "collocation/__init__.py",
        ROOT / "offgrid/tableau.py",
        ROOT / "scripts/check_tableau.py",
        ROOT / "notes/implicit.md",
    ]
    write_json(
        folder / "manifest.json",
        dict(
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={f: file_hash(folder / f) for f in ("scalar.csv", "trees.csv")},
        ),
    )
    print("Exact nonlinear checks", sum(r["trees"] for r in nonlinear))
    print(
        "Worst scalar and energy errors",
        max(r["scalar"] for r in scalar),
        max(r["energy"] for r in scalar),
    )


if __name__ == "__main__":
    run()
