"""Apply solver interventions and long forecast tests to each verified orbit checkpoint."""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch

import orbits
from harness import TASKS
from harness.plan import source_hashes
from harness.runner import initialize
from harness.storage import read_manifest, read_record, require
from scripts import orbit_forecast as fo
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

LOCAL = ROOT / "results/local"


def run_one(root, cfg, trial):
    task, seed, model = trial["task"], int(trial["seed"]), trial["model"]
    key = f"{task}/{seed}/{model}"
    folder = root / "trials" / key / f"attempt-{int(trial['attempt']):03d}"
    rec = read_record(folder / "record.json")
    path = folder / "weights.pt"
    require(
        rec["trial"] == trial["trial"]
        and rec["key"] == key
        and rec["study"] == trial["study_id"]
        and rec["files"]["weights.pt"] == file_hash(path),
        "Checkpoint changed",
    )
    net = initialize(TASKS[task], cfg["models"][model], cfg["training"]["width"], seed, "cpu")
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return net, rec["files"]["weights.pt"]


def group(root, cfg, task, seed, trials):
    _, family, design = task.split("_")
    q = fo.queries(seed, family, design)
    raw = {k: v.numpy() for k, v in q.items()}
    scores, solvers = [], []
    for arm in cfg["models"]:
        trial = trials[task, arm, seed]
        net, sha = run_one(root, cfg, trial)
        t0 = time.perf_counter()
        summary, swap, arrays = fo.assess(net, q, check=seed == cfg["seeds"][0])
        elapsed = time.perf_counter() - t0
        tag = dict(
            task=task,
            seed=seed,
            model=arm,
            family=family,
            design=design,
            trial=trial["trial"],
            id_ok=trial["id_ok"],
            attempt=trial["attempt"],
        )
        scores.append(tag | dict(weights=sha, seconds=elapsed) | summary)
        solvers.extend(tag | r for r in swap)
        raw.update({arm + "__" + k: v.numpy() for k, v in arrays.items()})
    return dict(scores=scores, solvers=solvers), raw


def verify(arrays, metrics, stem):
    saved = json.loads(stem.with_suffix(".json").read_text())
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
        require(list(arrays) == z.files, "Different prediction set")
        for k, v in arrays.items():
            np.testing.assert_array_equal(v, z[k], strict=True)
    for r, old in zip(metrics["scores"], saved["scores"], strict=True):
        r["seconds"] = old["seconds"]
    require(metrics == saved, "Changed scores")


def run(name, mode, shard=0, shards=1):
    configure()
    require(0 <= shard < shards and (mode != "collect" or shards == 1), "Invalid shard")
    root = LOCAL / name
    report = OUT / name / "report"
    out = OUT / (name + "_intervention")
    raw_dir = LOCAL / out.name / "raw"
    info = index(report)
    meta = read_manifest(root)
    cfg = meta["config"]
    require(
        info["planned"] == info["replayed"] == info["complete"]
        and info["max_abs"] == 0
        and meta["identity"] == info["id"]
        and meta["sources"] == source_hashes(cfg),
        "Unverified parent",
    )
    trials = dict(rows(report / "trials.csv"))
    files, scores, solvers = {}, [], []
    sources = [Path(__file__), Path(fo.__file__), ROOT / "notes/orbit_intervention.md"]
    if name == "orbit_replication":
        sources.append(ROOT / "notes/orbit_followup.md")
    hashes = {str(p.relative_to(ROOT)): file_hash(p) for p in sources}
    if mode == "run":
        raw_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with orbits.installed():
        for i, (seed, task) in enumerate(product(cfg["seeds"], cfg["tasks"])):
            if i % shards != shard:
                continue
            stem = raw_dir / f"{task}-{seed}"
            record = stem.with_suffix(".json")
            archive = stem.with_suffix(".npz")
            if mode == "run":
                require(not record.exists() and not archive.exists(), "Refusing overwrite")
            if mode != "collect":
                metrics, arrays = group(root, cfg, task, seed, trials)
                metrics.update(study=info["id"], sources=hashes)
                if mode == "replay":
                    metrics["sha256"] = file_hash(archive)
                    verify(arrays, metrics, stem)
                else:
                    with archive.open("xb") as f:
                        np.savez(f, **arrays)
                    metrics["sha256"] = file_hash(archive)
                    write_json(record, metrics)
                count += sum(v.size for v in arrays.values())
                print(mode, seed, task, count, flush=True)
            else:
                meta = json.loads(record.read_text())
                require(
                    meta["sources"] == hashes
                    and meta["study"] == info["id"]
                    and file_hash(archive) == meta["sha256"],
                    "Different sources or archive",
                )
                for path in (record, archive):
                    files["raw/" + path.name] = file_hash(path)
                require(
                    [r["trial"] for r in meta["scores"]]
                    == [trials[task, m, seed]["trial"] for m in cfg["models"]],
                    "Wrong trial set",
                )
                scores.extend(meta["scores"])
                solvers.extend(meta["solvers"])
    if mode == "collect":
        out.mkdir()
        for fn, table in (("scores.csv", scores), ("solvers.csv", solvers)):
            if table:
                write_csv(out / fn, table)
                files[fn] = file_hash(out / fn)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("orbit_pilot", "orbit_integrators", "orbit_replication"))
    parser.add_argument("mode", choices=("run", "replay", "collect"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    run(**vars(parser.parse_args()))
