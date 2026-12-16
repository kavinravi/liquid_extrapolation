"""Isolate the radial cap in the fixed proposal comparison on the 32 development draws."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import motifs_window as source
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from study.run import configure, file_hash


def projected(m):
    sym = (m + m.swapaxes(-2, -1)) / 2
    w, u = np.linalg.eigh(sym)
    cone = m - sym + (u * w.clip(max=0)[..., None, :]) @ u.swapaxes(-1, -2)
    scale = np.maximum(
        1, np.linalg.norm(cone, axis=(-1, -2), keepdims=True) / source.rec.fit.RADIUS
    )
    return cone, cone / scale, int((scale > 1).sum())


def contrast(values):
    matrices = values[:, 4:].reshape(-1, 3, 4, 4)
    individual, capped, early = projected(matrices)
    common, shrunk, late = projected(matrices.mean(0))
    avg = source.avg_decay
    result = dict(
        early=avg(individual.mean(0)),
        late=avg(common),
        cap_early=avg(capped.mean(0)),
        cap_late=avg(shrunk),
        individual_caps=early,
        mean_caps=late,
    )
    require(result["early"] + 1e-12 >= result["late"], "Convexity check")
    return result


def run(replay):
    records = []
    sources = [Path(__file__), Path(source.__file__)]
    for seed in source.SEEDS:
        folder = f"{source.NAME}/{seed}"
        p = OUT / folder
        sources.append(p / "manifest.json")
        meta = json.loads(sources[-1].read_text())
        csvfile = p / "scores.csv"
        require(file_hash(csvfile) == meta["files"]["scores.csv"], "Scores changed")
        with csvfile.open() as f:
            data = list(csv.DictReader(f))
        truth = {
            (r["policy"], r["mode"], r["system"], r["method"]): float(r["decay"]) for r in data
        }
        for r in data:
            if r["method"] != "proposal":
                continue
            key = (r["policy"], r["mode"], r["system"])
            i = source.motifs.SYSTEMS.index(r["system"]) + 6
            stem = f"{key[0]}_{key[1]}_direct_{i}"
            path = LOCAL / folder / "raw" / (stem + ".npz")
            require(file_hash(path) == meta["files"]["raw/" + path.name], "Changed trajectory")
            with np.load(path) as trace:
                info = contrast(trace["proposal_rows"])
            np.testing.assert_allclose(
                [info["cap_early"], info["cap_late"]],
                [truth[*key, m] for m in ("projected", "proposal")],
                rtol=0,
                atol=1e-12,
            )
            records.append(
                dict(
                    seed=seed,
                    policy=key[0],
                    mode=key[1],
                    system=key[2],
                    true_decay=r["true_decay"],
                    **info,
                )
            )
    require(len(records) == 1152, "Incomplete grid")
    Archive("motifs_damping", replay).finish(dict(projection=records), sources)
    print(
        len(records),
        sum(r["individual_caps"] for r in records),
        sum(r["mean_caps"] for r in records),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    configure()
    run(parser.parse_args().replay)
