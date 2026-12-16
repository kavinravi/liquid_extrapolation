"""Replay fitted velocities under alternative solvers without changing any weight."""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np

import torus
from harness import TASKS
from harness.plan import source_hashes
from harness.storage import read_manifest, require
from scripts import orbit_intervention as parent, torus_forecast as forecast
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def group(root, cfg, task, seed, trials):
    _, family, drift = task.split("_")
    q = forecast.queries(seed, family, drift)
    raw = {k: v.numpy() for k, v in q.items()}
    scores, solvers = [], []
    for m in cfg["models"]:
        trial = trials[task, m, seed]
        net, sha = parent.run_one(root, cfg, trial)
        start = time.perf_counter()
        summary, swap, arrays = forecast.assess(
            TASKS[task], m, net, q, check=seed == cfg["seeds"][0]
        )
        tag = dict(
            task=task,
            seed=seed,
            model=m,
            family=family,
            drift=drift,
            trial=trial["trial"],
            id_ok=trial["id_ok"],
            attempt=trial["attempt"],
        )
        scores.append(tag | dict(weights=sha, seconds=time.perf_counter() - start) | summary)
        solvers.extend(tag | r for r in swap)
        raw.update({m + "__" + k: v.numpy() for k, v in arrays.items()})
    return dict(scores=scores, solvers=solvers), raw


def run(name, mode, shard=0, shards=1):
    configure()
    require(0 <= shard < shards and (mode != "collect" or shards == 1), "Invalid shard")
    root = parent.LOCAL / name
    report = OUT / name / "report"
    out = OUT / (name + "_intervention")
    raw_dir = parent.LOCAL / out.name / "raw"
    info = index(report)
    meta = read_manifest(root)
    cfg = meta["config"]
    require(
        info["planned"] == info["replayed"] == info["complete"]
        and info["max_abs"] == 0
        and info["id"] == meta["identity"]
        and source_hashes(cfg) == meta["sources"],
        "Incomplete study",
    )
    trials = dict(rows(report / "trials.csv"))
    files, scores, solvers = {}, [], []
    modules = (parent, parent.fo, forecast, forecast.torus_scores)
    sources = [
        Path(__file__),
        *(Path(m.__file__) for m in modules),
        ROOT / "notes/torus_intervention.md",
    ]
    hashes = {str(p.relative_to(ROOT)): file_hash(p) for p in sources}
    if mode == "run":
        raw_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with torus.installed():
        for i, (seed, task) in enumerate(product(cfg["seeds"], cfg["tasks"])):
            if i % shards != shard:
                continue
            stem = raw_dir / f"{task}-{seed}"
            record = stem.with_suffix(".json")
            archive = stem.with_suffix(".npz")
            if mode == "collect":
                saved = json.loads(record.read_text())
                require(
                    saved["study"] == info["id"]
                    and saved["sources"] == hashes
                    and saved["sha256"] == file_hash(archive)
                    and [r["trial"] for r in saved["scores"]]
                    == [trials[task, m, seed]["trial"] for m in cfg["models"]],
                    "Different record",
                )
                for f in (record, archive):
                    files["raw/" + f.name] = file_hash(f)
                scores.extend(saved["scores"])
                solvers.extend(saved["solvers"])
                continue
            if mode == "run":
                require(not record.exists() and not archive.exists(), "Refusing overwrite")
            metrics, arrays = group(root, cfg, task, seed, trials)
            metrics.update(study=info["id"], sources=hashes)
            if mode == "run":
                with archive.open("xb") as f:
                    np.savez(f, **arrays)
                metrics["sha256"] = file_hash(archive)
                write_json(record, metrics)
            else:
                metrics["sha256"] = file_hash(archive)
                parent.verify(arrays, metrics, stem)
            count += sum(v.size for v in arrays.values())
            print(mode, seed, task, count, flush=True)
    if mode == "collect":
        require(len(scores) == info["planned"], "Incomplete scores")
        out.mkdir()
        for filename, table in (("scores.csv", scores), ("solvers.csv", solvers)):
            write_csv(out / filename, table)
            files[filename] = file_hash(out / filename)
        write_json(
            out / "manifest.json",
            dict(
                study=info["id"],
                replay=file_hash(report.parent / "replay.json"),
                sources=hashes,
                files=files,
            ),
        )
        print(len(scores), len(solvers), len(files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=("torus_pilot", "filon_pilot", "torus_replication"))
    p.add_argument("mode", choices=("run", "replay", "collect"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    run(**vars(p.parse_args()))
