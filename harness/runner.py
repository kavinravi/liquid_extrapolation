"""Paired training, checkpoint-only evaluation and restartable sharding on a shared filesystem."""

import fcntl
import math
import os
import random
import socket
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from scripts.recover import clip
from src.pilot import environment, sync
from study.run import configure, file_hash, put_data, resource_check, token_loss, utc, write_json
from .cost import latency, operations
from .evaluation import check_model, check_training, evaluate, output, probe_bank
from .models import build_model
from .plan import assignment, checkpoint, digest, manifest
from .storage import files, history, read_manifest, require, snapshot, trace_dtype, trace_stats
from .tasks import get_task, validate_bank


def train(model, task, batch, cfg, folder, device, record):
    size, steps, warm = cfg["batch_size"], cfg["steps"], cfg["warmup"]
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    x, y = (v.split(size) for v in batch)
    require(len(x) == len(y) == steps and len(x[-1]) == size, "Training bank size mismatch")
    model.train()
    trace = np.lib.format.open_memmap(
        folder / "training.npy", mode="w+", dtype=trace_dtype(size, task.length), shape=(steps,)
    )
    sync(device)
    start = time.perf_counter()
    try:
        for step, (a, b) in enumerate(zip(x, y, strict=True), 1):
            scale = (
                step / warm
                if step <= warm
                else 0.55 + 0.45 * math.cos(math.pi * (step - warm) / (steps - warm))
            )
            row = trace[step - 1]
            opt.param_groups[0]["lr"] = row["lr"] = cfg["learning_rate"] * scale
            row["phase"] = 1
            opt.zero_grad(set_to_none=True)
            per_token = token_loss(output(model, a.to(device, copy=True), task), b.to(device))
            row["token_loss"] = per_token.detach().cpu().numpy()
            row["phase"] = 2
            loss = per_token.mean()
            if not loss.isfinite():
                raise FloatingPointError(f"Nonfinite loss on update {step}")
            loss.backward()
            overflow = []
            norm = clip(
                model.parameters(),
                cfg["clip"],
                error_if_nonfinite=True,
                recovered=overflow,
                step=step,
            )
            row["grad_norm"] = float(norm)
            row["overflow"] = bool(overflow)
            row["phase"] = 3
            opt.step()
            sync(device)
            row["host_s"] = time.perf_counter() - start
            row["phase"] = 4
    finally:
        record["train_s"] = time.perf_counter() - start
        record["train_peak_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else None
        trace.flush()
        record.update(trace_stats(folder, cfg, task, {"train": batch}))
        record["tok_s"] = record["tokens"] / record["train_s"]


def initialize(task, spec, width, seed, device, expected=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(task, spec, width)
    if "checkpoint" in spec:
        source = checkpoint(spec, task.name, seed)
        require(file_hash(source) == expected, "Checkpoint changed after planning")
        model.load_state_dict(
            torch.load(source, weights_only=True, map_location="cpu"), strict=True
        )
    return model.to(device)


def check(cfg, device="cpu"):
    """Exercise each adapter on one seed and every distinct evaluation length, without fitting."""
    configure()
    meta = manifest(cfg)
    seed = cfg["seeds"][0]
    for name in cfg["tasks"]:
        task = get_task(name)
        train_size = 4 if any("checkpoint" not in s for s in cfg["models"].values()) else 0
        bank = task.batches(seed, 4, train_size, case_seed=cfg["case_seed"])
        validate_bank(task, bank)
        for m, spec in cfg["models"].items():
            key = f"{name}/{seed}/{m}"
            if device == "cuda":
                resource_check(device, Path.cwd())
            expected = meta["checkpoints"].get(key)
            model = initialize(task, spec, cfg["training"]["width"], seed, device, expected)
            description = "checkpoint"
            if expected is None:
                x, y = (v.to(device, copy=True) for v in bank["train"])
                check_training(model, task, x)
                model.train()
                loss = token_loss(output(model, x, task), y).mean()
                require(
                    loss.isfinite() and loss.requires_grad, f"{key} has no finite trainable loss"
                )
                loss.backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                require(
                    grads and all(g.isfinite().all() for g in grads), f"{key} has invalid gradients"
                )
                description = "backward"
            checks = probe_bank(model, task, bank, device)
            params = sum(p.numel() for p in model.parameters())
            print(
                f"{key} OK  {params:,} parameters  {len(checks)} lengths  {description}", flush=True
            )


def trial(folder, task, bank, record, meta, model_name, seed, device):
    cfg = meta["config"]
    spec = cfg["models"][model_name]
    fit = cfg["training"]
    expected = meta["checkpoints"].get(record["key"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = initialize(task, spec, fit["width"], seed, device, expected)
    record["params"] = sum(p.numel() for p in model.parameters())
    record["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # A fitting plug-in should see no evaluation examples until its parameters are frozen.
    probe = bank["train" if expected is None else "id"][0][:4].to(device)
    if expected is None:
        record["training_checks"] = check_training(model, task, probe)
    record["preflight"] = check_model(model, task, probe)
    if expected is None:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        train(model, task, bank["train"], fit, folder, device, record)
    else:
        record.update(input_checkpoint=expected, updates=0, tokens=0, labels=0)
    model.eval()
    if any(t.is_floating_point() and not t.isfinite().all() for t in model.state_dict().values()):
        raise FloatingPointError("Nonfinite state dict")
    torch.save(model.state_dict(), folder / "weights.pt")
    example = bank["id"][0][:1].to(device, copy=True)
    record.update(latency(model, example, device))
    t = time.perf_counter()
    result = evaluate(model, task, bank=bank, batch_size=cfg["eval_batch"])
    record["eval_s"] = time.perf_counter() - t
    record["peak_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else None
    np.savez(folder / "predictions.npz", **result.predictions)
    np.savez(folder / "cases.npz", **result.cases)
    scores = {k: v for k, v in vars(result).items() if k not in ("predictions", "cases")}
    digest(scores)
    record.update(scores)
    # A CUDA-only plug-in can be scorable even if the independent CPU cost probe is unavailable.
    try:
        record.update(operations(model, example))
    except Exception:
        record["flop_error"] = traceback.format_exc()


def attempt(root, meta, task, bank, data, model, seed, device, host, resume, retry_failed):
    key = f"{task.name}/{seed}/{model}"
    path = root / "trials" / key
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = history(path, meta, key, data, bank)
        require(not prior or resume or retry_failed, f"Existing results for {key}. Use --resume")
        if prior:
            status = prior[-1]["status"]
            if status == "ok" or (status == "failed" and not retry_failed):
                print(f"verified {key} {status}", flush=True)
                return status
        folder = path / f"attempt-{len(prior) + 1:03}"
        folder.mkdir()
        row = dict(
            study=meta["identity"],
            key=key,
            trial=digest([meta["identity"], key, data]),
            start=utc(),
            data=data,
            hardware=host,
            attempt=len(prior) + 1,
        )
        write_json(folder / "started.json", row | {"sha256": digest(row)})
        start = time.perf_counter()
        print(utc(), key, "start", flush=True)
        try:
            trial(folder, task, bank, row, meta, model, seed, device)
            row["status"] = "ok"
            digest(row)
        except Exception as exc:
            row.update(status="failed", error=traceback.format_exc())
            print(key, "FAILED", repr(exc), flush=True)
            if device == "cuda":
                torch.cuda.empty_cache()
        row.update(end=utc(), total_s=time.perf_counter() - start, files=files(folder))
        write_json(folder / "record.json", row | {"sha256": digest(row)})
        print(utc(), key, row["status"], row.get("primary"), flush=True)
        return row["status"]


def run(
    cfg, root, *, device="cpu", shard=0, shards=1, minutes=30, resume=False, retry_failed=False
):
    if not __debug__:
        raise RuntimeError("Run without -O")
    configure()
    if not 0 <= shard < shards or not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("Invalid shard or time limit")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unavailable device {device}")
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    resource_check(device, root)
    meta = manifest(cfg)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = root / "manifest.json"
        if marker.exists():
            require(
                read_manifest(root) == meta,
                "Study, environment, code or checkpoint changed. Choose a fresh directory",
            )
        else:
            require(
                not any(
                    p.name not in (".lock", "sources.zip", "sources.tmp") for p in root.iterdir()
                ),
                "Expected an empty output directory",
            )
            snapshot(root, meta)
            write_json(marker, meta)
    host = environment(device) | dict(
        host=socket.gethostname(),
        gpu_index=os.getenv("CUDA_VISIBLE_DEVICES"),
        shard=shard,
        shards=shards,
    )
    train_size = (
        cfg["training"]["steps"] * cfg["training"]["batch_size"]
        if any("checkpoint" not in s for s in cfg["models"].values())
        else 0
    )
    deadline = time.monotonic() + 60 * minutes
    failures = 0
    for name in cfg["tasks"]:
        task = get_task(name)
        for seed in cfg["seeds"]:
            if assignment(name, seed, shards) != shard:
                continue
            bank = task.batches(seed, cfg["eval_size"], train_size, case_seed=cfg["case_seed"])
            data = put_data(root, bank)
            order = sorted(cfg["models"])
            random.Random(digest([name, seed])).shuffle(order)
            for model in order:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Worker budget reached between fits. Resume with --resume")
                resource_check(device, root)
                status = attempt(
                    root, meta, task, bank, data, model, seed, device, host, resume, retry_failed
                )
                failures += int(status != "ok")
    return failures
