"""Reuse the shear arithmetic diagnostics with the five-channel model and split roster."""

import argparse
import re
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import curves
from curves.models import MODELS
from harness.plan import load_config, source_hashes
from harness.replay import replay
from harness.storage import audit, require
from scripts import mixing_replay as checks
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

STUDIES = ("curves_pilot", "curves_replication")


def recognized(key, error):
    task, seed, name = key.split("/")
    return (
        task.removeprefix("curves_") in curves.PANELS
        and task.startswith("curves_")
        and seed.isdecimal()
        and name in MODELS
        and bool(
            re.fullmatch(
                r"ValueError: Model failed (batch_shape_fp64|row_order) probe, max error [0-9.e+-]+",
                error,
            )
        )
    )


@contextmanager
def diagnostic():
    # The earlier replay source is part of an immutable experiment manifest.
    with (
        patch.object(checks, "recognized", recognized),
        patch.object(checks, "SPLITS", curves.SPLITS),
    ):
        yield


def check_failure(item, error):
    with diagnostic():
        checks.check_failure(item, error)


def run(name, worker, shards):
    configure()
    root = ROOT / "results/local" / name
    target = OUT / name / f"replay-{worker}.json"
    require(
        name in STUDIES and 0 <= worker < shards and not target.exists(), "Invalid replay request"
    )
    tic = time.perf_counter()
    meta, records = audit(root)
    cfg = meta["config"]
    require(
        cfg == load_config(ROOT / "configs" / (name + ".json"))
        and meta["sources"] == source_hashes(cfg)
        and len(records) == len(MODELS) * len(curves.PANELS) * len(cfg["seeds"])
        and all(r["attempt"] == 1 and r["updates"] == cfg["training"]["steps"] for r in records),
        "Changed study",
    )
    complete, failed = [], []
    for r in records[worker::shards]:
        if r["status"] == "failed":
            with diagnostic():
                failed.append(checks.investigate(root, r, cfg, root / "failed_predictions"))
        else:
            row = replay(root / "trials" / r["key"] / "attempt-001", "cpu", cfg)
            require(
                row["checks"] and "check_error" not in row and row["max_abs"] == 0, "Changed replay"
            )
            complete.append(row)
        if (len(complete) + len(failed)) % 50 == 0:
            print(len(complete), len(failed), flush=True)
    write_json(
        target,
        dict(
            device="cpu",
            shard=worker,
            shards=shards,
            elapsed=time.perf_counter() - tic,
            torch=str(checks.torch.__version__),
            scripts={p.name: file_hash(p) for p in sorted((ROOT / "harness").glob("*.py"))},
            records=complete,
            curves_failures=failed,
            source=file_hash(Path(__file__)),
            diagnostic_source=file_hash(Path(checks.__file__)),
        ),
    )
    print(len(complete), sum(x["values"] for x in complete), len(failed), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    with curves.installed():
        run(args.study, args.worker, args.shards)
