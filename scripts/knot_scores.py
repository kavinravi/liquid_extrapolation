"""Numerical checks for the variable-knot summary of a scalar actuator."""

import argparse
from pathlib import Path

import numpy as np

from galerkin.knots import evaluate, evolve, knots, steps, summary
from scripts.compare import write_csv
from scripts.galerkin_scores import exact
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def cases():
    rng = np.random.default_rng(191123)
    for i in range(8):
        yield f"single_{i}", np.array([[rng.uniform(-1, 1), 0.125]])
        for tag, total in [("switch", 0.125), ("long", 1.0)]:
            yield f"{tag}_{i}", np.stack([rng.uniform(-1, 1, 128), np.full(128, total / 128)], 1)
        x = rng.permutation(np.linspace(-0.995, 0.995, 128))
        drives = []
        for j in range(len(x)):
            drives.append([x[j], 0.125 / 128])
            x = evolve(x, steps(drives[-1:]))[0]
        yield f"spread_{i}", np.array(drives)


def run(out):
    configure()
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw").mkdir()
    files, rows = {}, []
    for tag, commands in cases():
        c = steps(commands)
        atoms = knots(c)
        x = np.unique(np.r_[np.linspace(-1, 1, 4097), atoms[0]])
        truth = exact(x, commands, "abs")[-1, :, 0]
        np.testing.assert_allclose(truth, evolve(x, c)[0], rtol=0, atol=2e-14)
        data = dict(commands=commands, x=x, truth=truth, roots=atoms[0], mass=atoms[1])
        for m in [2, 4, 8, 16, 32, 64, 128, 256]:
            grid = np.linspace(-1, 1, m + 1)
            f, r = evolve(grid, c)
            for method, rep in [
                ("uniform", (grid, f, np.exp(r - r[0]))),
                ("adaptive", summary(c, atoms, m)),
            ]:
                z = evaluate(x, rep)
                err = abs(z - truth)
                assert np.isfinite(z).all() and np.min(np.diff(z)) >= -1e-12
                rows.append(
                    dict(
                        case=tag,
                        panels=m,
                        method=method,
                        distinct=len(np.unique(rep[0])),
                        length=len(c),
                        points=len(x),
                        peak=err.max(),
                        rmse=np.sqrt(np.mean(err**2)),
                    )
                )
                data[f"{method}_{m}"] = z
                data[f"{method}_{m}_nodes"] = np.array(rep)
        f = out / "raw" / (tag + ".npz")
        with f.open("xb") as stream:
            np.savez_compressed(stream, **data)
        files[str(f.relative_to(out))] = file_hash(f)
    write_csv(out / "scores.csv", rows)
    files["scores.csv"] = file_hash(out / "scores.csv")
    paths = [
        "scripts/knot_scores.py",
        "scripts/galerkin_scores.py",
        "galerkin/knots.py",
        "scripts/compare.py",
    ]
    write_json(
        out / "manifest.json", dict(files=files, sources={k: file_hash(ROOT / k) for k in paths})
    )
    print(len(rows), "scores", len(files), "files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
