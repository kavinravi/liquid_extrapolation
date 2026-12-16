"""Compare joint sensors to their ablations on existing duration designs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import conjugate_model as cm
from scripts.clock_experiment import interval
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from scripts.transport_replication import SEEDS
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

tp = cm.tp
NAME = "conjugate_reanalysis"
PARENT = "transport_replication"


def comparisons():
    for d in tp.DESIGNS:
        for a, b in (
            ("joint", "power"),
            ("joint", "detector"),
            ("periodic", "joint"),
            ("periodic_half", "joint_half"),
            ("periodic_half", "periodic"),
            ("joint_half", "joint"),
            ("joint", "odd_integral"),
            ("joint", "odd_steps"),
            ("joint", "slope"),
            ("periodic_half", "odd_half"),
        ):
            yield (d, a), (d, b)
    for model in cm.MODELS:
        for d, e in (("middle", "ends"), ("spread", "ends"), ("spread", "middle")):
            yield (d, model), (e, model)


def summarize(rows, prior):
    index = {(r["law"], r["design"], r["model"], r["seed"], r["n"]): r for r in rows}
    require(len(index) == len(rows) == 46656, "Missing outcomes")
    for r in prior:
        if r["method"] in ("odd_integral", "odd_steps", "slope", "odd_half"):
            key = (r["law"], r["design"], r["method"], int(r["seed"]), int(r["n"]))
            require(key not in index, "Duplicate control")
            index[key] = r
    require(len(index) == 77760, "Missing controls")
    spans = {"all": np.arange(9), "whole": [0, 4, 6, 8], "fraction": [1, 2, 3, 5, 7]}
    spans.update({str(n): [i] for i, n in enumerate(tp.LENGTHS)})
    means, pairs = [], []
    for law in tp.FAMILIES:
        keys = [
            (d, m)
            for d in tp.DESIGNS
            for m in (*cm.MODELS, "odd_integral", "odd_steps", "slope", "odd_half")
        ]
        for metric in ("mse", "sign_mse", "response"):
            block = {
                k: np.array(
                    [[float(index[law, *k, s, n][metric]) for n in tp.LENGTHS] for s in SEEDS]
                )
                for k in keys
            }
            for span, idx in spans.items():
                values = {k: v[:, idx].mean(1) for k, v in block.items()}
                tags = dict(law=law, metric=metric, span=span)
                for (d, m), v in values.items():
                    if m in cm.MODELS:
                        means.append(tags | dict(design=d, model=m, **interval(v)))
                if metric == "mse":
                    for a, b in comparisons():
                        delta = values[b] - values[a]
                        pairs.append(
                            tags
                            | dict(
                                design=a[0],
                                model=a[1],
                                other=b[0],
                                control=b[1],
                                wins=int((delta > 0).sum()),
                                ties=int((delta == 0).sum()),
                                candidate=values[a].mean(),
                                baseline=values[b].mean(),
                                **interval(delta),
                            )
                        )
    require(len(means) == 1944 and len(pairs) == 1728, "Wrong summaries")
    return means, pairs


def run(replay):
    configure()
    out = OUT / NAME
    source = OUT / PARENT
    private = ROOT / "results/local" / NAME / "raw"
    if not replay:
        private.mkdir(parents=True)
    files = {}
    original = json.loads((source / "manifest.json").read_text())["files"]
    expected = json.loads((out / "manifest.json").read_text())["files"] if replay else {}
    rows, fits = [], []
    for seed in SEEDS:
        prev = private.parents[1] / PARENT / "raw" / f"{seed}.npz"
        key = "raw/" + prev.name
        require(file_hash(prev) == original[key], "Changed training or query data")
        with np.load(prev, allow_pickle=False) as data:
            banks = {
                k: data[k]
                for k in data.files
                if k in ("training", "durations", "estimates")
                or k.startswith(("data_", "target_", "mu_", "key_", "sign_"))
                or k.endswith(("_key", "_sign"))
            }
        block, scores, raw = cm.experiment(seed, banks)
        fits.extend(block)
        rows.extend(scores)
        path = private / prev.name
        if replay:
            require(file_hash(path) == expected[key], "Changed fits")
            with np.load(path, allow_pickle=False) as saved:
                require(set(saved.files) == set(raw), "Changed keys")
                for k, v in raw.items():
                    np.testing.assert_array_equal(saved[k], v, strict=True)
        else:
            with path.open("xb") as f:
                np.savez(f, **raw)
            files[key] = file_hash(path)
        print(seed, len(fits), sum(v["status"] != 0 for v in block), flush=True)
    require(file_hash(source / "scores.csv") == original["scores.csv"], "Changed controls")
    with (source / "scores.csv").open() as f:
        means, pairs = summarize(rows, csv.DictReader(f))
    if not replay:
        out.mkdir()
    for name, data in (
        ("fits", fits),
        ("scores", rows),
        ("intervals", means),
        ("comparisons", pairs),
    ):
        path = out / (name + ".csv")
        if replay:
            require(file_hash(path) == expected[path.name], "Changed scores")
            with path.open() as f:
                for r, v in zip(csv.DictReader(f), data, strict=True):
                    require(
                        all(str(value) == r[k] for k, value in v.items() if k != "seconds"),
                        "Changed result",
                    )
        else:
            write_csv(path, data)
            files[path.name] = file_hash(path)
    if not replay:
        sources = (
            "notes/conjugate_reanalysis.md",
            "notes/conjugate_model.md",
            "scripts/conjugate_model.py",
            "scripts/clock_experiment.py",
            "scripts/transport_pilot.py",
            "scripts/transport_replication.py",
            "results/sweeps/transport_replication/manifest.json",
        )
        write_json(
            out / "manifest.json",
            dict(
                source=file_hash(Path(__file__)),
                files=files,
                sources={s: file_hash(ROOT / s) for s in sources},
            ),
        )
    print(len(fits), len(rows), len(means), len(pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(parser.parse_args().replay)
