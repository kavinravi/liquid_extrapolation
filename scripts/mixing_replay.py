"""Replay completed trials and separately reproduce numerical failures in the field model."""

import argparse
import re
import time
from pathlib import Path

import numpy as np
import torch

import mixing
from harness import TASKS
from harness.evaluation import predict, probe_bank, score
from harness.plan import load_config, source_hashes
from harness.replay import replay
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

NAME = "mixing_replication"
SPLITS = (*mixing.LENGTHS, "halves", "fine", "other", "joint")


def recognized(key, error):
    return key.endswith("/field") and bool(
        re.fullmatch(
            r"ValueError: Model failed (batch_shape_fp64|row_order) probe, max error [0-9.e+-]+",
            error,
        )
    )


def check_failure(item, error):
    stats = item["checks"]
    failed = (
        any(c["solo_bad"] for c in stats if c["bits"] == 64)
        if "batch_shape_fp64" in error
        else any(c["order_bad"] for c in stats if c["bits"] == 32)
    )
    require(
        recognized(item["key"], error)
        and item["error"] == error
        and failed
        and len(stats) == len(SPLITS) * 2
        and set(item["metrics"]) == set(SPLITS)
        and {(c["split"], c["bits"]) for c in stats} == {(k, b) for k in SPLITS for b in (32, 64)}
        and all(
            np.isfinite(c["rmse"])
            and np.isfinite(c["solo_diff"])
            and np.isfinite(c["order_diff"])
            and (
                c["bits"] == 64
                or np.isclose(
                    c["rmse"], item["metrics"][c["split"]]["rmse"], rtol=1e-12, atol=1e-15
                )
            )
            for c in stats
        ),
        "Failure diagnostic mismatch",
    )


@torch.inference_mode()
def investigate(root, record, cfg, dest):
    key = record["key"]
    task, seed, kind = key.split("/")
    error = record["error"].splitlines()[-1]
    require(
        recognized(key, error)
        and record["status"] == "failed"
        and record["attempt"] == 1
        and record["updates"] == cfg["training"]["steps"],
        "Unrecognized failure",
    )
    path = root / "trials" / key / "attempt-001"
    require(file_hash(path / "weights.pt") == record["files"]["weights.pt"], "Weights changed")
    net = initialize(TASKS[task], cfg["models"][kind], cfg["training"]["width"], int(seed), "cpu")
    net.load_state_dict(torch.load(path / "weights.pt", map_location="cpu", weights_only=True))
    net.eval()
    bank = open_bank(root, record["data"])
    try:
        probe_bank(net, TASKS[task], bank, "cpu")
    except ValueError as exc:
        require(f"ValueError: {exc}" == error, "Changed failure")
    else:
        raise AssertionError("Failure did not reproduce")
    pred = predict(net, TASKS[task], bank, "cpu", cfg["eval_batch"])
    metrics = score(TASKS[task], bank, pred).metrics
    raw, stats = {}, []
    for bits in (32, 64):
        if bits == 64:
            net.double()
        for k in SPLITS:
            x, y = bank[k]
            x = x.to(next(net.parameters()).dtype)
            first = net(x[:4])
            solo = net(x[:1])
            reverse = net(x[:4].flip(0)).flip(0)
            full = torch.cat([net(v) for v in x.split(cfg["eval_batch"])])
            all_rows = net(x)
            for label, t in (
                ("first", first),
                ("solo", solo),
                ("reverse", reverse),
                ("full", full),
                ("all", all_rows),
            ):
                require(t.isfinite().all(), "Nonfinite prediction")
                raw[f"{k}_{bits}_{label}"] = t[:, -1, 0].numpy()
            if bits == 32:
                np.testing.assert_array_equal(pred[k], full.numpy(), strict=True)
            a = (first[:1] - solo).abs()
            b = (first - reverse).abs()
            stats.append(
                dict(
                    split=k,
                    bits=bits,
                    solo_diff=float(a.max()),
                    order_diff=float(b.max()),
                    batch_diff=float((full - all_rows).abs().max()),
                    solo_bad=int((a > 1e-9 * (1 + first[:1].abs())).sum()),
                    order_bad=int((b > 1e-6 * (1 + first.abs())).sum()),
                    rmse=float((full[:, -1].double() - y[:, -1]).square().mean().sqrt()),
                )
            )
    dest.mkdir(exist_ok=True)
    path0 = dest / (key.replace("/", "-") + ".npz")
    with path0.open("xb") as f:
        np.savez(f, **raw)
    item = dict(
        key=key,
        error=error,
        record=file_hash(path / "record.json"),
        saved="failed_predictions/" + path0.name,
        sha256=file_hash(path0),
        metrics=metrics,
        checks=stats,
    )
    check_failure(item, error)
    return item


def run(worker):
    configure()
    root = ROOT / "results/local" / NAME
    target = OUT / NAME / f"replay-{worker}.json"
    require(not target.exists(), "Replay already present")
    start = time.perf_counter()
    meta, records = audit(root)
    cfg = meta["config"]
    require(
        cfg == load_config(ROOT / "configs" / (NAME + ".json"))
        and meta["sources"] == source_hashes(cfg)
        and len(records) == 1152
        and all(r["attempt"] == 1 and r["updates"] == cfg["training"]["steps"] for r in records),
        "Changed study",
    )
    success, failures = [], []
    for r in records[worker::4]:
        if r["status"] == "failed":
            failures.append(investigate(root, r, cfg, root / "failed_predictions"))
        else:
            item = replay(root / "trials" / r["key"] / "attempt-001", "cpu", cfg)
            require(
                item["checks"] and "check_error" not in item and item["max_abs"] == 0,
                "Replay differs",
            )
            success.append(item)
            if len(success) % 50 == 0:
                print(len(success), flush=True)
    scripts = {p.name: file_hash(p) for p in sorted((ROOT / "harness").glob("*.py"))}
    write_json(
        target,
        dict(
            device="cpu",
            shard=worker,
            shards=4,
            elapsed=time.perf_counter() - start,
            torch=str(torch.__version__),
            scripts=scripts,
            records=success,
            mixing_failures=failures,
            source=file_hash(Path(__file__)),
        ),
    )
    print(len(success), sum(c["values"] for c in success), len(failures), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, required=True, choices=range(4))
    args = parser.parse_args()
    with mixing.installed():
        run(args.worker)
