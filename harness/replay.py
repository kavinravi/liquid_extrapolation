"""Reload weights and rerun predictions. Only an explicit config may import user plug-ins."""

import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from scripts.study_audit import verify_sources
from src.pilot import ROOT
from study.run import configure, file_hash, groups, resource_check, write_json
from .evaluation import predict, probe_bank, score
from .models import build_model
from .plan import load_config, source_hashes
from .runner import initialize
from .storage import audit, open_bank, require
from .tasks import get_task


def compare(saved, actual, classification, *, atol=1e-5, rtol=1e-4):
    diff = 0.0
    flips = values = 0
    for k, x in saved.items():
        y = actual[k]
        require(x.shape == y.shape and np.isfinite(x).all(), f"Invalid archived predictions on {k}")
        diff = max(diff, float(np.max(np.abs(x - y))))
        values += x.size
        if classification:
            flips += int((x.argmax(-1) != y.argmax(-1)).sum())
        np.testing.assert_allclose(y, x, atol=atol, rtol=rtol, err_msg=k)
    require(flips == 0, "A replay changed a discrete prediction")
    return dict(max_abs=diff, flips=flips, values=values)


def replay(folder, device, cfg=None):
    folder = Path(folder)
    record = folder / "record.json"
    r = json.loads(record.read_text())
    if cfg is not None:
        name, seed, arm = r["key"].split("/")
        task = get_task(name)
        spec = {k: v for k, v in cfg["models"][arm].items() if k != "checkpoint"}
        net = initialize(task, spec, cfg["training"]["width"], int(seed), "cpu")
        bank = open_bank(folder.parents[4], r["data"])
        return compare_outputs(folder, r, task, net, bank, device, cfg["eval_batch"], arm)
    name = r["study"]
    require(name.isidentifier(), "Unexpected study")
    config = ROOT / "configs" / f"{name}.json"
    plan = json.loads(config.read_text())
    require(plan["study"] == name, "Study mismatch")
    verify_sources(r["hashes"], config)
    cfg = r["config"]
    arm = r["arm"]
    matches = [c for _, k, c, arms in groups(plan) if k == r["key"] and arm in arms]
    require(matches == [cfg], "Unknown or altered trial")
    root = folder.parents[len(Path(r["key"]).parts)]
    require(folder == root / r["key"] / arm and root.name == name, "Archive directory mismatch")
    for f in ("weights.pt", "predictions.npz", "training.npz"):
        require(file_hash(folder / f) == r["files"][f], f"Corrupt {folder / f}")
    task = cfg["task"]
    if plan.get("experiment") == "paths":
        task = "grid_" + task
    if task == "parwh_check":
        task = "parwh"
    task = get_task(task)
    bank = open_bank(root, r["data"])
    spec = dict(builtin=arm)
    if task.family == "core":
        spec.update(placement=cfg["placement"], position=cfg["position"])
    net = build_model(task, spec, cfg["width"])
    batch_size = cfg["eval_size"] if task.family == "core" else 256
    extras = {k + "_fine" for k in ("dt1", "dt2")} if task.name == "switching" else set()
    return compare_outputs(folder, r, task, net, bank, device, batch_size, arm, extras)


def compare_outputs(folder, r, task, net, bank, device, batch_size, arm, extras=frozenset()):
    net.load_state_dict(torch.load(folder / "weights.pt", weights_only=True, map_location="cpu"))
    net.to(device)
    result = score(task, bank, predict(net, task, bank, device, batch_size))
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        require(set(saved.files) == result.predictions.keys() - extras, "Prediction keys changed")
        stats = compare(saved, result.predictions, task.classification)
    count = 0
    for split, numbers in r["metrics"].items():
        for field, value in numbers.items():
            np.testing.assert_allclose(
                result.metrics[split][field],
                value,
                rtol=2e-4,
                atol=1e-5,
                err_msg=f"{split}/{field}",
            )
            count += 1
    row = dict(
        study=r["study"],
        key=r["key"],
        arm=arm,
        record=file_hash(folder / "record.json"),
        metrics=count,
        **stats,
    )
    # Agreement with archived output and independence of neighboring examples are separate tests.
    try:
        row["checks"] = probe_bank(net, task, bank, device)
    except Exception:
        row["check_error"] = traceback.format_exc()
        print(row["check_error"], flush=True)
    return row


def replay_all(paths, out, device, shard=0, shards=1, config=None):
    configure()
    require(0 <= shard < shards, "Invalid replay shard")
    require(not out.exists(), f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    start = time.perf_counter()
    cfg = load_config(config) if config else None
    for path in paths:
        if cfg is not None:
            meta, trials = audit(path)
            require(
                cfg == meta["config"] and source_hashes(cfg) == meta["sources"],
                "Use the original config and source snapshot for replay",
            )
            require(all(r["status"] == "ok" for r in trials), "Replay needs completed trials")
            files = [
                path / "trials" / r["key"] / f"attempt-{r['attempt']:03}" / "record.json"
                for r in trials
            ]
        else:
            require(
                not (path / "manifest.json").exists(), "Pass --config with the trusted study config"
            )
            files = (
                [path / "record.json"]
                if (path / "record.json").is_file()
                else sorted(path.rglob("record.json"))
            )
        require(bool(files), f"No records in {path}")
        for f in files[shard::shards]:
            resource_check(device, out.parent)
            print(f, flush=True)
            try:
                rows.append(replay(f.parent, device, cfg))
            except Exception:
                failure = traceback.format_exc()
                print(failure, flush=True)
                rows.append(dict(record=file_hash(f), error=failure))
    require(rows, "No trials assigned to this worker")
    require(len({r["record"] for r in rows}) == len(rows), "Repeated replay input")
    write_json(
        out,
        dict(
            device=device,
            shard=shard,
            shards=shards,
            elapsed=time.perf_counter() - start,
            torch=str(torch.__version__),
            scripts={p.name: file_hash(p) for p in sorted((ROOT / "harness").glob("*.py"))},
            records=rows,
        ),
    )
    completed = [r for r in rows if "error" not in r]
    failed_checks = sum("check_error" in r for r in completed)
    print(
        len(completed),
        "records,",
        sum(x["values"] for x in completed),
        "values, largest absolute difference",
        max((x["max_abs"] for x in completed), default=None),
        "failures",
        len(rows) - len(completed),
        "failed checks",
        failed_checks,
    )
    return len(rows) - len(completed) + failed_checks
