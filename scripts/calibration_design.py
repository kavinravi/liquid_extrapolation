"""Information in a noisy hidden setting, optimizing over the exact finite-support reduction."""

import json
from functools import lru_cache
from math import factorial

import mpmath as mp
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import softmax

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def design(r, kind="extrema"):
    x = np.linspace(-1, 1, r + 1) if kind == "grid" else -np.cos(np.pi * np.arange(r + 1) / r)
    p = np.ones(r + 1)
    if kind == "extrema":
        p[[0, -1]] = 0.5
    return x, p / p.sum()


@lru_cache(None)
def grid(s, n):
    """Integrate in W/s with a tail beyond 12 SD on both sides of every component."""
    roots, w = np.polynomial.legendre.leggauss(n)
    a = int(np.ceil(1 / s)) + 12
    y = (np.arange(-a, a)[:, None] + (roots + 1) / 2).ravel()
    return y[:, None], np.tile(w, 2 * a)[:, None] / (2 * np.sqrt(2 * np.pi))


def information(x, p, s, n=20, gradient=False):
    r = len(x) - 1
    v = np.polynomial.polynomial.polyvander(x, r)
    if s:
        y, w = grid(s, n)
        d = y - x / s
        mass = w * p * np.exp(-0.5 * d**2)
    else:
        mass = np.diag(p)
    # Weighted posterior projection avoids subtracting nearly equal explained variances.
    total = mass.sum(1)
    a = (mass @ v) / np.sqrt(total[:, None])
    coef = np.r_[-np.linalg.lstsq(a[:, :-1], a[:, -1], rcond=None)[0], 1.0]
    residual = a @ coef
    value = residual @ residual
    if not gradient:
        return value
    g = (residual / np.sqrt(total))[:, None]
    scale = mass * g
    score = scale * (2 * (v @ coef) - g)
    deriv = v[:, :-1] @ (coef[1:] * np.arange(1, r + 1))
    dx = (score * d / s + 2 * scale * deriv).sum(0)
    return value, dx, score.sum(0)


def moment_bounds(x, p, s):
    r = len(x) - 1
    w = np.array([1 / np.prod(t - np.delete(x, i)) for i, t in enumerate(x)])
    clean = 1 / (w @ (w / p))
    h = np.polynomial.Polynomial.fit(x, clean * w / p, r).convert()
    var = sum(s ** (2 * j) * (p @ h.deriv(j)(x) ** 2) / factorial(j) for j in range(r + 1))
    return clean, clean**2 / var, clean**2 / (factorial(r) * s ** (2 * r)) if s else None


def quadratic(s, n):
    y, w = grid(s, n)
    q0 = w * np.exp(-0.5 * y**2)
    q1 = w * (np.exp(-0.5 * (y + 1 / s) ** 2) + np.exp(-0.5 * (y - 1 / s) ** 2)) / 2

    def evaluate(p):
        v = (q1 - q0) / (q0 + p * (q1 - q0))
        f = (q1 - q0) * v
        return p * p * (1 - p) ** 2 * f.sum(), 2 / p - 2 / (1 - p) - (v * f).sum() / f.sum()

    p = brentq(lambda t: evaluate(t)[1], 1 / 3, 0.5, xtol=1e-15)
    return p, evaluate(p)[0], evaluate(0.5)[1]


def decode(t):
    r = (len(t) + 1) // 2
    gaps = softmax(np.r_[t[: r - 1], 0.0])
    return np.r_[-1.0, 2 * np.cumsum(gaps[:-1]) - 1, 1.0], softmax(np.r_[t[r - 1 :], 0.0])


def objective(t, s):
    x, p = decode(t)
    v, dx, dp = information(x, p, s, gradient=True)
    gaps = np.diff(x) / 2
    dg = np.r_[2 * np.cumsum(dx[-2:0:-1])[::-1], 0.0]
    grad = np.r_[(gaps * (dg - gaps @ dg))[:-1], (dp - p * v)[:-1]]
    return -np.log(v), -grad / v


def optimize(r, s, j, x, p, rng):
    steps = []

    def fun(t):
        f, g = objective(t, s)
        steps.append(np.r_[t, f, g])
        return f, g

    gaps = np.diff(x)
    t = np.log(np.r_[gaps[:-1] / gaps[-1], p[:-1] / p[-1]])
    if j:
        t += rng.normal(0, 0.5, len(t))
    out = minimize(
        fun,
        t,
        method="L-BFGS-B",
        jac=True,
        bounds=[(-6, 6)] * len(t),
        options=dict(maxiter=160, gtol=1e-10, ftol=1e-14),
    )
    z, b = decode(out.x)
    value = information(z, b, s, 40)
    row = dict(
        r=r,
        s=s,
        start=j,
        x=json.dumps(z.tolist()),
        p=json.dumps(b.tolist()),
        info=value,
        ratio=value / information(x, p, s, 40),
        success=out.success,
        reason=str(out.message),
        asymmetry=max(abs(z + z[::-1]).max(), abs(b - b[::-1]).max()),
        grad=abs(out.jac).max(),
        calls=len(steps),
        discrepancy=abs(np.exp(-out.fun) / value - 1),
    )
    return row, np.stack(steps)


def precise():
    """Independent arbitrary-precision normal quadrature and Schur complement at s=16."""
    with mp.workdps(60):
        y, w = mp.gauss_quadrature(72, "hermite")
        for r in range(1, 6):
            x = [-mp.cospi(mp.mpf(i) / r) for i in range(r + 1)]
            p = [mp.mpf(0.5 if i in (0, r) else 1) / r for i in range(r + 1)]
            v = mp.matrix([[t**j for j in range(r + 1)] for t in x])
            m = mp.matrix(r + 1)
            for a, b in zip(y, w, strict=True):
                q = mp.matrix(
                    [
                        c * mp.exp(mp.sqrt(2) * a * t / 16 - t**2 / 512)
                        for c, t in zip(p, x, strict=True)
                    ]
                )
                m += b / mp.sqrt(mp.pi) * q * q.T / sum(q)
            yield 1 / ((v.T * m * v) ** -1)[r, r]


def run():
    rng = np.random.default_rng(482911)
    tables, search, best, raw = [], [], [], {}
    refs = list(precise())
    for r in range(1, 6):
        for kind in ("extrema", "equal", "grid"):
            x, p = design(r, kind)
            for s in [0.0, *(2 ** (j / 2) for j in range(-6, 9))]:
                v = information(x, p, s, 40)
                clean, lower, limit = moment_bounds(x, p, s)
                row = dict(
                    r=r,
                    kind=kind,
                    s=s,
                    info=v,
                    clean=clean,
                    lower=lower,
                    large=limit,
                    discrepancy=abs(information(x, p, s) / v - 1),
                )
                if kind == "extrema" and s == 16:
                    row.update(
                        reference=mp.nstr(refs[r - 1], 42), relative=abs(float(refs[r - 1]) / v - 1)
                    )
                if kind == "extrema" and r == 2 and s:
                    a, u, g = quadratic(s, 32)
                    b, w, _ = quadratic(s, 56)
                    best.append(
                        dict(
                            s=s,
                            p=b,
                            info=w,
                            slope=g,
                            gain=w / v - 1,
                            dp=abs(b - a),
                            discrepancy=abs(w / u - 1),
                            direct=abs(
                                information(x, np.array([b / 2, 1 - b, b / 2]), s, 40) / w - 1
                            ),
                        )
                    )
                tables.append(row)
        if 2 <= r <= 4:
            for s in (0.125, 0.25, 0.5, 1.0, 1.5):
                for j in range(9):
                    row, raw[f"fit_{r}_{s}_{j}"] = optimize(r, s, j, *design(r), rng)
                    search.append(row)
        print(r, len(tables), len(search), flush=True)
    dest = OUT / "calibration_design"
    local = ROOT / "results/local/calibration_design/raw"
    local.mkdir(parents=True)
    target = local / "iterations.npz"
    with target.open("xb") as f:
        np.savez_compressed(f, **raw)
    files = {"raw/" + target.name: file_hash(target)}
    dest.mkdir()
    for name, table in (("scores", tables), ("search", search), ("quadratic", best)):
        path = dest / (name + ".csv")
        write_csv(path, table)
        files[path.name] = file_hash(path)
    note = "notes/calibration_design_test.md"
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(ROOT / "scripts/calibration_design.py"),
            sources={note: file_hash(ROOT / note)},
            files=files,
            seed=482911,
            mpmath=mp.__version__,
        ),
    )
    require(
        len(tables) == 240 and len(best) == 15 and len(search) == len(raw) == 135, "Incomplete grid"
    )
    require(
        all(
            q["lower"] <= q["info"] * (1 + 1e-8)
            and q["info"] <= q["clean"] * (1 + 1e-8)
            and q.get("relative", 0) < 1e-5
            and q["discrepancy"] < 1e-5
            for q in tables
        ),
        "Information bounds",
    )
    require(
        all(
            1 / 3 < q["p"] < 0.5 and max(q["dp"], q["direct"], q["discrepancy"]) < 1e-9
            for q in best
        ),
        "Quadratic disagreement",
    )
    require(
        all(np.isfinite(t).all() for t in raw.values())
        and max(q["discrepancy"] for q in search) < 1e-8,
        "Unstable search",
    )


if __name__ == "__main__":
    run()
