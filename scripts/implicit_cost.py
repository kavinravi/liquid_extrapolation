"""Approximation error versus solve cost on two smooth nonexpansive flows."""

from fractions import Fraction
from math import ceil
from pathlib import Path

import numpy as np

from collocation import solve
from offgrid.tableau import apply, cardinal
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def advance(x, h, example):
    x = np.asarray(x, dtype=np.float64)
    if example == "rotation":
        c, s = np.cos(h), np.sin(h)
        return x @ np.array([[c, s], [-s, c]])
    if example == "tanh":
        return np.arcsinh(np.sinh(x) * np.exp(-h))
    raise ValueError(example)


def compare(x, t, h, law):
    m = ceil(t)

    def exact(x, time):
        return advance(x, float(time) * h, law)

    def step(x):
        return exact(x, 1)

    forecast, rounds, bound = solve(step, x, float(t), tolerance=1e-12, iterations=2048)
    staged = np.asarray(apply(lambda z: step(z) - z, x, t, m), dtype=np.float64)
    orbit = [x]
    for _ in range(2 * m):
        orbit.append(step(orbit[-1]))
    methods = [
        ("implicit", m * rounds, rounds, forecast, bound),
        ("staged", 2 * m, 2 * m, staged, None),
    ]
    for name, start, n in (("newton", 0, 2 * m + 1), ("blend", m - 1, 2)):
        y = sum(float(cardinal(t - start, n, i)) * orbit[i + start] for i in range(n))
        methods.append((name, start + n - 1, start + n - 1, y, None))
    ref = exact(x, t)
    for name, calls, batches, value, residual in methods:
        diff = value - ref
        assert np.isfinite(diff).all()
        yield dict(
            system=law,
            t=float(t),
            width=h,
            method=name,
            evaluations=calls,
            batches=batches,
            stage_bound=residual,
            rmse=np.sqrt(np.mean(diff**2)),
            peak=abs(diff).max(),
            norm=np.linalg.norm(value) / np.linalg.norm(x),
        )


def run():
    rows = []
    for law, x in (("rotation", np.array([1.0, 0.0])), ("tanh", np.array([2.0]))):
        for gap in (Fraction(1, 8), Fraction(1, 2), Fraction(7, 8)):
            for k in range(5):
                for h in (0.125, 0.35, 0.75, 1.5):
                    rows.extend(compare(x, k + gap, h, law))
    assert len(rows) == 480
    for r in rows:
        if r["system"] == "rotation":
            if r["method"] == "implicit":
                assert abs(r["norm"] - 1) < 1e-10
            if r["method"] == "staged":
                assert r["norm"] < 1 + 1e-10
    out = OUT / "implicit_cost"
    out.mkdir(exist_ok=True)
    write_csv(out / "costs.csv", rows)
    files = (Path(__file__), ROOT / "offgrid/tableau.py", ROOT / "collocation/__init__.py")
    write_json(
        out / "manifest.json",
        dict(
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in files},
            files={"costs.csv": file_hash(out / "costs.csv")},
        ),
    )


if __name__ == "__main__":
    run()
