"""Keep failed fits out of the success set and reproduce their original failure on ML2."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import curved
from harness import TASKS
from harness.evaluation import predict, score
from harness.plan import load_config, source_hashes
from harness.replay import replay_all
from harness.runner import initialize, train
from harness.storage import audit, open_bank, require
from scripts import feature_scores, harmonic_scores
from src.pilot import ROOT
from study.run import configure, file_hash, resource_check, write_json

CONFIG = ROOT / "configs/harmonic_replication.json"
SOURCE = "scripts/harmonic_replay.py"
PRED = "FloatingPointError: Nonfinite predictions for "
LOSS = "FloatingPointError: Nonfinite loss on update "
GRAD = "RuntimeError: The total norm of order 2.0 for gradients from "


def partition(rows, steps):
    done, failed = [], []
    for r in rows:
        require(r["attempt"] == 1 and not r["previous"], "Unexpected retry")
        if r["status"] == "ok":
            done.append(r)
            continue
        require(r["status"] == "failed", "Unfinished study")
        error = r["error"].splitlines()[-1]
        if error.startswith(PRED):
            require(r["updates"] == steps and "weights.pt" in r["files"], "Partial evaluation")
        else:
            require(
                (
                    error == LOSS + str(r["attempted"])
                    or (error.startswith(GRAD) and "is non-finite" in error)
                )
                and r["attempted"] == r["updates"] + 1 <= steps
                and "weights.pt" not in r["files"],
                f"Unexpected failure {r['key']}: {error}",
            )
        failed.append(r)
    require(done and failed, "Expected a study with both successes and failures")
    return done, failed


def reproduce(root, r, cfg, device):
    task, seed, model = r["key"].split("/")
    task = TASKS[task]
    fit = cfg["training"]
    folder = root / "trials" / r["key"] / "attempt-001"
    bank = open_bank(root, r["data"])
    net = initialize(task, cfg["models"][model], fit["width"], int(seed), device)
    error = r["error"].splitlines()[-1]
    if error.startswith(PRED):
        net.load_state_dict(
            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        )
        arrays = predict(net.eval(), task, bank, device, cfg["eval_batch"])
        try:
            score(task, bank, arrays)
        except FloatingPointError as exc:
            require(error == f"FloatingPointError: {exc}", "Different evaluation failure")
        else:
            raise ValueError("Expected nonfinite predictions")
        bad = {
            k: int((~np.isfinite(v)).sum()) for k, v in arrays.items() if not np.isfinite(v).all()
        }
        require(bad and error.removeprefix(PRED) in bad, "No nonfinite prediction")
        details = dict(bad=bad, weights=r["files"]["weights.pt"])
    else:
        with TemporaryDirectory(dir=root) as tmp:
            record = {}
            try:
                train(net, task, bank["train"], fit, Path(tmp), device, record)
            except (FloatingPointError, RuntimeError) as exc:
                require(error == f"{type(exc).__name__}: {exc}", "Different training failure")
            else:
                raise ValueError("Expected nonfinite training")
            a = np.load(folder / "training.npy", allow_pickle=False)
            b = np.load(Path(tmp) / "training.npy", allow_pickle=False)
            for field in ("phase", "lr", "token_loss", "grad_norm", "overflow"):
                np.testing.assert_array_equal(a[field], b[field])
            require(record["attempted"] == r["attempted"], "Different training stop")
            arrays = dict(trace=b)
            details = dict(
                attempted=r["attempted"], tokens=r["tokens"], trace=r["files"]["training.npy"]
            )
    dest = root / "failed_predictions" / (r["key"].replace("/", "-") + ".npz")
    dest.parent.mkdir(exist_ok=True)
    with dest.open("xb") as f:
        np.savez_compressed(f, **arrays)
    print("Reproduced", r["key"], error, flush=True)
    return dict(
        key=r["key"],
        error=error,
        record=file_hash(folder / "record.json"),
        saved=str(dest.relative_to(root)),
        sha256=file_hash(dest),
        **details,
    )


def run(root, out, shard=None):
    configure()
    meta, records = audit(root)
    cfg = meta["config"]
    require(cfg == load_config(CONFIG) and source_hashes(cfg) == meta["sources"], "Study changed")
    require(len(records) == 1024 and not out.exists(), "Unexpected count or existing result")
    done, failed = partition(records, cfg["training"]["steps"])
    wrapper = file_hash(ROOT / SOURCE)
    if shard is None:
        with patch.object(feature_scores, "audit", return_value=(meta, done)):
            harmonic_scores.run(root, out)
        path = out / "manifest.json"
        info = json.loads(path.read_text())
        info["sources"][SOURCE] = wrapper
        info["failed"] = [r["key"] for r in failed]
    else:
        path = out
        rejected = []
        for r in failed:
            if r["hardware"]["shard"] == shard:
                resource_check("cuda", root)
                rejected.append(reproduce(root, r, cfg, "cuda"))
        with patch("harness.replay.audit", return_value=(meta, done)):
            require(replay_all([root], path, "cuda", shard, 4, CONFIG) == 0, "Replay failed")
        info = json.loads(path.read_text())
        info.update(numerical_failures=rejected, source=wrapper)
    write_json(path, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shard", type=int, choices=range(4))
    with curved.installed():
        run(**vars(parser.parse_args()))
