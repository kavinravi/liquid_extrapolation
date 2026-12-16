"""Ordinary replay for accepted fits. Keep failed row-order probes and their answers separate."""

import re
import time
from pathlib import Path

import numpy as np
import torch

import turns
from harness import TASKS
from harness.evaluation import predict, probe_bank, score
from harness.plan import load_config, source_hashes
from harness.replay import replay
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

NAME = "turn_replication"


def recognized(arm, error):
    return arm in ("axis", "axis_phase", "axis_rate", "axis_static", "cfc") and bool(
        re.fullmatch(r"ValueError: Model failed row_order probe, max error [0-9.e+-]+", error)
    )


@torch.inference_mode()
def investigate(root, r, cfg, dest):
    key = r["key"]
    task, s, m = key.split("/")
    error = r["error"].splitlines()[-1]
    require(
        recognized(m, error)
        and r["status"] == "failed"
        and r["attempt"] == 1
        and r["updates"] == cfg["training"]["steps"],
        "Unrecognized failure",
    )
    path = root / "trials" / key / "attempt-001"
    require(file_hash(path / "weights.pt") == r["files"]["weights.pt"], "Changed weights")
    net = initialize(TASKS[task], cfg["models"][m], cfg["training"]["width"], int(s), "cpu")
    net.load_state_dict(torch.load(path / "weights.pt", map_location="cpu", weights_only=True))
    net.eval()
    bank = open_bank(root, r["data"])
    try:
        probe_bank(net, TASKS[task], bank, "cpu")
    except ValueError as exc:
        require(f"ValueError: {exc}" == error, "Different error")
    else:
        raise AssertionError("Failure did not replay")
    results = predict(net, TASKS[task], bank, "cpu", cfg["eval_batch"])
    diagnostic = score(TASKS[task], bank, results)
    checks, raw = [], {}
    for bits in (32, 64):
        if bits == 64:
            net.double()
        for k, (x, y) in bank.items():
            if k == "train":
                continue
            x = x.to(next(net.parameters()).dtype)
            first = x[:4]
            base = net(first)
            flip = net(first.flip(0)).flip(0)
            solo = torch.cat([net(t) for t in first.split(1)])
            full = torch.cat([net(t) for t in x.split(cfg["eval_batch"])])
            all_rows = net(x)
            all_reversed = net(x.flip(0)).flip(0)
            if bits == 32:
                np.testing.assert_array_equal(results[k], full.numpy(), strict=True)
            for label, v in (
                ("base", base),
                ("flip", flip),
                ("single", solo),
                ("full", full),
                ("all_rows", all_rows),
                ("all_reversed", all_reversed),
            ):
                require(torch.isfinite(v).all(), "Nonfinite diagnostic")
                raw[f"{k}_{bits}_{label}"] = v.numpy()
            diff = (base - flip).abs()
            checks.append(
                dict(
                    split=k,
                    bits=bits,
                    bad=int((diff > 1e-6 * (1 + base.abs())).sum()),
                    maximum=float(diff.max()),
                    single=float((solo - base).abs().max()),
                    all_maximum=float((all_rows - all_reversed).abs().max()),
                    batch_maximum=float((full - all_rows).abs().max()),
                    rmse=float((full.double() - y).square().mean().sqrt()),
                )
            )
    require(any(c["bad"] for c in checks if c["bits"] == 32), "Probe mismatch")
    folder = dest / key.replace("/", "-")
    folder.mkdir(parents=True)
    probe = folder.with_suffix(".npz")
    predicted = folder / "predictions.npz"
    with probe.open("xb") as f:
        np.savez_compressed(f, **raw)
    with predicted.open("xb") as f:
        np.savez(f, **results)
    return dict(
        key=key,
        error=error,
        checks=checks,
        record=file_hash(path / "record.json"),
        weights=r["files"]["weights.pt"],
        saved="failed_predictions/" + probe.name,
        sha256=file_hash(probe),
        predictions=file_hash(predicted),
        diagnostic_id=diagnostic.id_ok,
        metrics=diagnostic.metrics,
    )


def run():
    configure()
    start = time.perf_counter()
    root = ROOT / "results/local" / NAME
    dest = OUT / NAME / "replay.json"
    require(not dest.exists(), "Existing replay")
    meta, rows = audit(root)
    cfg = meta["config"]
    require(
        cfg == load_config(ROOT / "configs" / (NAME + ".json"))
        and meta["sources"] == source_hashes(cfg),
        "Mismatched study",
    )
    require(
        len(rows) == 23040
        and all(
            r["status"] in ("ok", "failed")
            and r["attempt"] == 1
            and r["updates"] == cfg["training"]["steps"]
            for r in rows
        ),
        "Incomplete fits",
    )
    failures = [
        investigate(root, r, cfg, root / "failed_predictions")
        for r in rows
        if r["status"] == "failed"
    ]
    checks = []
    for r in rows:
        if r["status"] == "ok":
            item = replay(root / "trials" / r["key"] / "attempt-001", "cpu", cfg)
            require(
                item["checks"] and "check_error" not in item and item["max_abs"] == 0,
                "Replay differs",
            )
            checks.append(item)
            if len(checks) % 100 == 0:
                print(len(checks), r["key"], flush=True)
    require(
        len(checks) + len(failures) == len(rows)
        and len({c["record"] for c in checks + failures}) == len(rows),
        "Wrong inventory",
    )
    scripts = {p.name: file_hash(p) for p in sorted((ROOT / "harness").glob("*.py"))}
    write_json(
        dest,
        dict(
            device="cpu",
            shard=0,
            shards=1,
            elapsed=time.perf_counter() - start,
            torch=str(torch.__version__),
            scripts=scripts,
            records=checks,
            order_failures=failures,
            source=file_hash(Path(__file__)),
        ),
    )
    print(len(checks), sum(c["values"] for c in checks), len(failures), flush=True)


if __name__ == "__main__":
    with turns.installed():
        run()
