"""Immutable attempt records and score replay from raw files. No plug-in imports during audit."""

import fcntl
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from scripts.study_audit import verify_data
from src.pilot import ROOT
from study.run import file_hash
from .evaluation import score
from .plan import assignment, digest, jobs
from .tasks import get_task


def require(test, message):
    if not test:
        raise ValueError(message)


def read_record(path):
    record = json.loads(path.read_text())
    saved = record.pop("sha256")
    require(digest(record) == saved, f"Corrupt record {path}")
    return record


def files(folder):
    return {
        p.name: file_hash(p)
        for p in sorted(folder.iterdir())
        if p.is_file() and p.name != "record.json"
    }


def open_bank(root, data):
    if not __debug__:
        raise RuntimeError("Integrity checks require Python without -O")
    require(
        all(re.fullmatch("[0-9a-f]{64}", d["key"]) for d in data.values()), "Invalid dataset key"
    )
    verify_data(root, data, {})
    bank = {}
    for k, item in data.items():
        with np.load(root / "data" / (item["key"] + ".npz"), allow_pickle=False) as f:
            bank[k] = torch.from_numpy(f["x"]), torch.from_numpy(f["y"])
    return bank


def source_entry(name):
    return f"external/{digest(name)}/{Path(name).name}" if Path(name).is_absolute() else name


def snapshot(root, meta):
    """Bundle exact source bytes, including the supplied plug-in, before spending compute."""
    target = root / "sources.zip"
    tmp = target.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
        for name, sha in meta["sources"].items():
            code = (ROOT / name).read_bytes()
            require(
                hashlib.sha256(code).hexdigest() == sha, f"Source changed during planning: {name}"
            )
            archive.writestr(source_entry(name), code)
    tmp.replace(target)


def read_manifest(root):
    meta = json.loads((root / "manifest.json").read_text())
    require(
        meta["identity"] == digest({k: v for k, v in meta.items() if k != "identity"}),
        "Manifest hash mismatch",
    )
    require(meta["schema"] == 2, "Unsupported manifest")
    with ZipFile(root / "sources.zip") as z:
        names = {source_entry(k): v for k, v in meta["sources"].items()}
        require(sorted(z.namelist()) == sorted(names), "Wrong source inventory")
        for name, sha in names.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == sha, f"Source hash mismatch {name}")
    return meta


def trace_dtype(batch_size, length):
    # A process kill leaves the previous steps readable. Phase is written last at each milestone.
    return np.dtype(
        [
            ("phase", "u1"),
            ("lr", "<f8"),
            ("token_loss", "<f4", (batch_size, length)),
            ("grad_norm", "<f8"),
            ("host_s", "<f8"),
            ("overflow", "?"),
        ]
    )


def trace_stats(folder, cfg, task, bank):
    log = np.load(folder / "training.npy", mmap_mode="r", allow_pickle=False)
    size = cfg["batch_size"]
    require(
        log.shape == (cfg["steps"],) and log.dtype == trace_dtype(size, task.length),
        "Invalid training trace",
    )
    phase = log["phase"]
    attempted = int((phase > 0).sum())
    observed = int((phase >= 2).sum())
    norms = int((phase >= 3).sum())
    done = int((phase == 4).sum())
    require(
        phase.max() <= 4 and (phase[:-1] >= phase[1:]).all() and attempted - done <= 1,
        "Out-of-order training steps",
    )
    elapsed = log["host_s"][:done]
    require(np.isfinite(elapsed).all() and (np.diff(elapsed) >= 0).all(), "Invalid step timings")
    losses = log["token_loss"][:observed]
    grad = log["grad_norm"][:norms]
    require(
        np.isfinite(losses[:done]).all()
        and np.isfinite(grad).all()
        and np.isfinite(log["lr"][:attempted]).all(),
        "Nonfinite training trace",
    )
    labels = losses.size
    if task.classification:
        target = bank["train"][1][: observed * size].numpy()
        mask = target == -100
        require((losses.reshape(target.shape)[mask] == 0).all(), "Masked labels contributed")
        labels -= int(mask.sum())
    seen = float(elapsed[-1]) if done else 0.0
    return dict(
        attempted=attempted,
        updates=done,
        tokens=losses.size,
        labels=labels,
        observed_s=seen,
        clips=int((grad > cfg["clip"]).sum()),
        last_loss=float(losses[done - 1].mean(dtype=np.float64)) if done else None,
        overflow=[[int(i + 1), float(grad[i])] for i in np.flatnonzero(log["overflow"][:norms])],
    )


def verify_attempt(folder, meta, key, record, bank):
    require(
        record["key"] == key and record["study"] == meta["identity"], f"Identity mismatch {folder}"
    )
    require(files(folder) == record["files"], f"Artifact hash mismatch {folder}")
    name, _, model = key.split("/")
    task = get_task(name)
    fit = meta["config"]["training"]
    trained = "checkpoint" not in meta["config"]["models"][model]
    if "training.npy" in record["files"]:
        require(trained, "Checkpoint-only trial contains training steps")
        for k, value in trace_stats(folder, fit, task, bank).items():
            require(record[k] == value, f"Training trace mismatch {key}/{k}")
    if record["status"] == "failed":
        require(bool(record["error"]), "Missing error")
        return
    require(record["status"] == "ok", "Unknown status")
    times = record["latency_ms"]
    require(
        len(times) == 25
        and np.isfinite(times).all()
        and min(times) >= 0
        and np.median(times) == record["ms"],
        "Invalid latency samples",
    )
    if "flop_error" not in record:
        require(
            record["forward_flops"] == sum(record["counted_ops"].values()), "Cost tally mismatch"
        )
    expected = {"started.json", "predictions.npz", "cases.npz", "weights.pt"}
    if trained:
        expected.add("training.npy")
        require(record["updates"] == fit["steps"], "Incomplete training trace")
    else:
        require(record["input_checkpoint"] == meta["checkpoints"][key], "Wrong checkpoint")
        require(
            record["updates"] == record["tokens"] == record["labels"] == 0,
            "Unexpected training for a checkpoint",
        )
    require(set(record["files"]) == expected, "Unexpected trial artifacts")
    with np.load(folder / "predictions.npz", allow_pickle=False) as f:
        result = score(task, bank, dict(f))
    with np.load(folder / "cases.npz", allow_pickle=False) as f:
        require(set(f.files) == set(result.cases), "Per-case fields mismatch")
        for k, v in result.cases.items():
            np.testing.assert_allclose(f[k], v, rtol=1e-12, atol=1e-12)
    for k in ("metrics", "references", "diagnostic", "primary", "id_ok", "degradation"):
        require(record[k] == getattr(result, k), f"Rescoring mismatch in {k}: {key}")


def history(path, meta, key, data, bank):
    """Verify every prior attempt, permitting retries only after failure or interruption."""
    attempts = []
    name, seed, _ = key.split("/")
    for i, folder in enumerate(sorted(path.glob("attempt-*")), 1):
        require(not attempts or attempts[-1]["status"] != "ok", f"Conflicting attempts for {key}")
        require(folder.name == f"attempt-{i:03d}" and folder.is_dir(), "Invalid attempt sequence")
        start = folder / "started.json"
        if not start.exists():
            require(not any(f.suffix != ".tmp" for f in folder.iterdir()), "Missing start record")
            attempts.append(dict(key=key, attempt=i, status="interrupted", files=files(folder)))
            continue
        r = read_record(start)
        require(
            r["attempt"] == i and r["study"] == meta["identity"] and r["key"] == key,
            "Attempt identity mismatch",
        )
        require(r["data"] == data, "Models did not share inputs and targets")
        require(r["trial"] == digest([meta["identity"], key, data]), "Trial identity mismatch")
        host = r["hardware"]
        require(
            host["shards"] > 0 and assignment(name, int(seed), host["shards"]) == host["shard"],
            "Wrong assignment for shard",
        )
        if (folder / "record.json").exists():
            final = read_record(folder / "record.json")
            require(all(r[k] == final[k] for k in r), "Start and finish records disagree")
            verify_attempt(folder, meta, key, final, bank)
            attempts.append(final)
        else:
            r.update(status="interrupted", files=files(folder))
            if "training.npy" in r["files"]:
                r.update(trace_stats(folder, meta["config"]["training"], get_task(name), bank))
            attempts.append(r)
    return attempts


def audit(root):
    """Return one row per planned trial, retaining all earlier attempts under previous."""
    root = Path(root)
    meta = read_manifest(root)
    raw = set((root / "trials").glob("*/*/*/attempt-*"))
    raw_records = {p for p in (root / "trials").rglob("record.json") if p.is_file()}
    records = []
    previous = data = bank = None
    for key, t, s, _ in jobs(meta["config"]):
        require(re.fullmatch("[a-z0-9_]+/[0-9]+/[A-Za-z0-9][A-Za-z0-9_.-]*", key), "Unsafe job ID")
        path = root / "trials" / key
        if not path.is_dir():
            records.append(dict(key=key, status="missing"))
            continue
        with (path / ".lock").open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                records.append(dict(key=key, status="running"))
                continue
            start = next(path.glob("attempt-*/started.json"), None)
            if start and previous != (t, s):
                data = read_record(start)["data"]
                bank = open_bank(root, data)
                previous = t, s
            attempts = history(path, meta, key, data, bank)
            if attempts:
                records.append(attempts[-1] | {"previous": attempts[:-1]})
            else:
                records.append(dict(key=key, status="missing"))
    planned = {root / "trials" / r["key"] for r in records}
    require(all(p.parent in planned for p in raw), "Unplanned attempts")
    require(all(p.parent in raw for p in raw_records), "Unplanned records")
    return meta, records
