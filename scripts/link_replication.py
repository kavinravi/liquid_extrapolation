"""Compare two training grids at equal label count on three fixed detectors."""

from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import link_test as lt
from scripts.clock_experiment import interval
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

SEEDS = range(40001, 40097)
METHODS = ("line", "half", "spline", "spline_linear", "harmonic", "harmonic_linear")


def affinities():
    values = []
    a = lt.affinity(80)
    b = lt.affinity(160)
    np.testing.assert_allclose(a, b, rtol=2e-6, atol=0)
    for order, gaps in ((80, a), (160, b)):
        for name, counts in lt.DESIGNS.items():
            total = np.exp(np.log1p(-gaps[: len(counts)]) @ counts)
            values.append(
                dict(
                    order=order,
                    design=name,
                    base=gaps[0],
                    upper=gaps[1],
                    middle=gaps[2],
                    affinity=total,
                    lower=total**2,
                    upper_128=min(1.0, total * np.cosh(1.4)),
                )
            )
    return values


def summarize(scores, bounds):
    fitted = {(r["law"], r["n"], r["design"], r["model"], r["seed"]): r for r in scores}
    bayes = {(r["law"], r["n"], r["design"], r["seed"]): r for r in bounds}
    require(
        len(fitted) == len(scores) == 24192 and len(bayes) == len(bounds) == 4032,
        "Missing outcomes",
    )
    output = []
    for n in lt.LENGTHS:
        for design in ("none", *lt.DESIGNS):
            for key in ("bayes", "risk", "other"):
                v = np.array(
                    [[bayes[law, n, design, seed][key] for seed in SEEDS] for law in lt.LAWS[:2]]
                )
                output.append(
                    dict(
                        n=n,
                        law="pair",
                        design=design,
                        model="mixture",
                        metric=key,
                        **interval(v.mean(0)),
                    )
                )
        for law in lt.LAWS:
            for metric in ("mse", "sign_mse", "response"):
                values = {
                    (design, model): np.array(
                        [fitted[law, n, design, model, s][metric] for s in SEEDS]
                    )
                    for design in lt.DESIGNS
                    for model in METHODS
                }
                for (d, m), v in values.items():
                    tags = dict(n=n, law=law, design=d, model=m, metric=metric)
                    output.append(tags | interval(v))
                    controls = []
                    if d == "split":
                        controls.append(("original", m))
                    if m in ("spline", "harmonic"):
                        controls.append((d, m + "_linear"))
                    if m in METHODS[2:]:
                        controls.append((d, "line"))
                    for a, b in controls:
                        delta = values[a, b] - v
                        output.append(
                            tags
                            | dict(
                                control_design=a,
                                control=b,
                                wins=int((delta > 0).sum()),
                                ties=int((delta == 0).sum()),
                                **interval(delta),
                            )
                        )
    require(len(output) == 1953, "Unexpected interval count")
    return output


def run():
    configure()
    training = affinities()
    private = ROOT / "results/local/link_replication/raw"
    private.mkdir(parents=True)
    files, scores, bounds = {}, [], []
    for seed in SEEDS:
        rows, pair, raw = lt.experiment(seed)
        scores.extend(rows)
        bounds.extend(pair)
        path = private / f"{seed}.npz"
        with path.open("xb") as f:
            np.savez(f, **raw)
        files["raw/" + path.name] = file_hash(path)
        print(seed, len(scores), len(bounds), flush=True)
    intervals = summarize(scores, bounds)
    out = OUT / "link_replication"
    out.mkdir()
    for name, data in (
        ("scores", scores),
        ("bounds", bounds),
        ("intervals", intervals),
        ("affinities", training),
    ):
        path = out / (name + ".csv")
        write_csv(path, data)
        files[path.name] = file_hash(path)
    sources = (
        "scripts/link_test.py",
        "scripts/clock_experiment.py",
        "signed/__init__.py",
        "notes/link_bound.md",
        "notes/link_test.md",
        "notes/link_replication.md",
    )
    write_json(
        out / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            sources={k: file_hash(ROOT / k) for k in sources},
            files=files,
        ),
    )
    print(len(intervals), flush=True)


if __name__ == "__main__":
    run()
