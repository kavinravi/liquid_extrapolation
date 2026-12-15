"""Train one pre-specified shard. Results are written once and final records are atomic."""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import socket
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.evaluate import references, rollout
from src.pilot import ROOT, digest, environment, latency_ms, sync

from .data import PRIMARY, datasets
from .models import Hybrid


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def configure():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False


def groups(plan):
    seen = set()
    for i, (name, updates) in enumerate(plan["variants"].items()):
        for j, task in enumerate(plan["tasks"]):
            for k, seed in enumerate(plan["seeds"]):
                arms = [
                    a
                    for a in plan["arms"]
                    if task == "switching" or a not in plan.get("switching_only", [])
                ]
                if "arms" in updates:
                    arms = [a for a in arms if a in updates["arms"]]
                cfg = plan["training"] | {x: y for x, y in updates.items() if x != "arms"}
                cfg |= dict(variant=name, seed=seed, task=task)
                if (
                    not 0 < cfg["warmup"] < cfg["steps"]
                    or min(
                        cfg["batch_size"],
                        cfg["width"],
                        cfg["eval_size"],
                        cfg["learning_rate"],
                        cfg["clip"],
                    )
                    <= 0
                    or cfg["weight_decay"] < 0
                ):
                    raise ValueError("Invalid training configuration")
                if not arms or len(arms) != len(set(arms)):
                    raise ValueError("Empty or duplicate arm")
                random.Random(10000 * seed + 100 * j + i).shuffle(arms)
                key = f"{name}/{task}/{seed}"
                if key in seen:
                    raise ValueError("Duplicate trial")
                seen.add(key)
                yield i + j + k, key, cfg, arms


def put_data(root, batches):
    """Atomically deduplicate data by content across workers and configurations."""
    bank = root / "data"
    bank.mkdir(exist_ok=True)
    data = {}
    for name, (x, y) in batches.items():
        key = hashlib.sha256()
        for a in (x, y):
            key.update(str((a.shape, a.dtype)).encode())
            key.update(a.contiguous().numpy())
        sha = key.hexdigest()
        path = bank / f"{sha}.npz"
        if not path.exists():
            tmp = bank / f"{sha}.{os.getpid()}.npz"
            np.savez(tmp, x=x.numpy(), y=y.numpy())
            tmp.replace(path)
        data[name] = {"key": sha, "shape": list(x.shape), "sha256": file_hash(path)}
    return data


def token_loss(out, y):
    if y.ndim == 2:
        return F.cross_entropy(out.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
    return (out - y).square().mean(-1)


def fit(model, batch, cfg, device, folder):
    steps, size, warmup = (cfg[k] for k in ("steps", "batch_size", "warmup"))
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    x, y = (a.to(device).split(size) for a in batch)
    assert len(x) == steps and x[-1].size(0) == size
    model.train()
    sync(device)
    start = time.perf_counter()
    lr, norms, losses, times = [], [], [], []
    for step, (features, target) in enumerate(zip(x, y, strict=True), 1):
        phase = (step - warmup) / (steps - warmup)
        scale = step / warmup if step <= warmup else 0.55 + 0.45 * math.cos(math.pi * phase)
        opt.param_groups[0]["lr"] = cfg["learning_rate"] * scale
        opt.zero_grad(set_to_none=True)
        per_token = token_loss(model(features), target)
        loss = per_token.mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["clip"], error_if_nonfinite=True
        )
        opt.step()
        losses.append(per_token.detach())
        norms.append(norm.detach())
        lr.append(opt.param_groups[0]["lr"])
        times.append(time.perf_counter() - start)
    sync(device)
    elapsed = time.perf_counter() - start
    losses = torch.stack(losses).cpu().numpy()
    norms = torch.stack(norms).cpu().numpy()
    means = losses.mean((1, 2), dtype=np.float64)
    np.savez(
        folder / "training.npz", token_loss=losses, mean=means, lr=lr, grad_norm=norms, host_s=times
    )
    if not np.isfinite(losses).all():
        raise FloatingPointError("Nonfinite loss")
    return dict(
        train_s=elapsed,
        tokens=int(losses.size),
        tok_s=losses.size / elapsed,
        last_loss=float(means[-1]),
        max_grad=float(norms.max()),
        clips=int((norms > cfg["clip"]).sum()),
    )


def metrics(pred, y, path=None):
    if not torch.isfinite(pred).all():
        raise FloatingPointError("Nonfinite predictions")
    if y.ndim == 2:
        correct = (pred.argmax(-1) == y).double()
        return dict(final=correct[:, -1].mean().item(), all=correct.mean().item())
    if not torch.isfinite(path).all():
        raise FloatingPointError("Nonfinite rollout")
    error = (path.double() - y).square()
    return dict(
        one=(pred.double() - y).square().mean().sqrt().item(),
        rollout=error.mean().sqrt().item(),
        terminal=error[:, -1].mean().sqrt().item(),
        peak=path.abs().max().item(),
    )


@torch.inference_mode()
def evaluate(model, batches, device, folder):
    outputs, scores = {}, {}
    for name, (x, y) in batches.items():
        if name == "train":
            continue
        x = x.to(device)
        pred = model(x).cpu()
        outputs[name] = pred.numpy()
        path = None
        if y.ndim == 3:
            path = rollout(model, x, y.size(-1)).cpu()
            outputs[name + "_path"] = path.numpy()
        scores[name] = metrics(pred, y, path)
    if "len64_g40_flip" in outputs:
        a, b = ("len64_g40", "len64_g40_flip")
        pa, pb = (outputs[k][:, -1].argmax(-1) for k in (a, b))
        scores["paired"] = dict(
            both=float(((pa == batches[a][1][:, -1].numpy()) & (pb != pa)).mean()),
            flip=float((pb != pa).mean()),
        )
    np.savez(folder / "predictions.npz", **outputs)
    return scores


def trial(cfg, arm, batches, device, folder):
    folder.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    torch.manual_seed(cfg["seed"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = Hybrid(cfg["task"], arm, cfg["width"], cfg["placement"], cfg["position"]).to(device)
    stats = fit(model, batches["train"], cfg, device, folder)
    stats["params"] = sum(p.numel() for p in model.parameters())
    stats["train_peak_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else None
    model.eval()
    stats["ms"] = latency_ms(model, batches["id"][0][:1].to(device), device)
    stats["metrics"] = evaluate(model, batches, device, folder)
    torch.save(model.state_dict(), folder / "weights.pt")
    stats["peak_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else None
    stats["files"] = {f.name: file_hash(f) for f in sorted(folder.iterdir()) if f.is_file()}
    stats["total_s"] = time.perf_counter() - start
    return stats


def resource_check(device, root):
    if shutil.disk_usage(root).free < 5 * 2**30:
        raise RuntimeError("Less than 5 GiB free")
    if device == "cuda":
        gpu = os.environ["CUDA_VISIBLE_DEVICES"]
        if not gpu.isdigit():
            raise ValueError("Select one numbered GPU per worker")
        cmd = ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
        other = set(subprocess.check_output(cmd, text=True).split()) - {str(os.getpid())}
        if other:
            raise RuntimeError(f"GPU {gpu} has other compute already active, yielding")


def run(config, out, device, shard, shards, minutes):
    plan = json.loads(config.read_text())
    if not 0 <= shard < shards or minutes <= 0:
        raise ValueError("Invalid shard or time budget")
    jobs = list(groups(plan))
    root = out / plan["study"]
    root.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    resource_check(device, root)
    env = environment(device)
    env.update(
        host=socket.gethostname(),
        gpu_index=os.getenv("CUDA_VISIBLE_DEVICES"),
        shard=shard,
        shards=shards,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        matmul=torch.get_float32_matmul_precision(),
    )
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / "study").glob("*.py"))}
    hashes.update(
        {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / "src").glob("*.py"))}
    )
    hashes[plan["protocol"]] = digest(ROOT / plan["protocol"])
    hashes["config"] = digest(config)
    for index, key, cfg, arms in jobs:
        if index % shards != shard:
            continue
        base = root / key
        todo = []
        for arm in arms:
            record = base / arm / "record.json"
            if record.exists():
                old = json.loads(record.read_text())
                if old["hashes"] != hashes or old["config"] != cfg or old["arm"] != arm:
                    raise RuntimeError(f"Incompatible existing trial: {record}")
            else:
                todo.append(arm)
        if not todo:
            continue
        batches = datasets(
            cfg["task"], cfg["seed"], cfg["steps"] * cfg["batch_size"], cfg["eval_size"]
        )
        data = put_data(root, batches)
        refs = references(cfg["task"], *batches["id"])
        for arm in todo:
            if time.monotonic() - start > minutes * 60:
                raise TimeoutError("Shard budget reached")
            resource_check(device, root)
            folder = base / arm
            if folder.exists():
                raise RuntimeError(f"Inspect incomplete trial before retry: {folder}")
            meta = dict(
                key=key,
                arm=arm,
                config=cfg,
                study=plan["study"],
                hashes=hashes,
                device=env,
                start=utc(),
                data=data,
                references=refs,
            )
            print(utc(), key, arm, "start", flush=True)
            try:
                stats = trial(cfg, arm, batches, device, folder)
                write_json(folder / "record.json", meta | stats | {"end": utc()})
            except Exception:
                folder.mkdir(parents=True, exist_ok=True)
                write_json(
                    folder / "error.json", meta | {"end": utc(), "error": traceback.format_exc()}
                )
                raise
            metric = "final" if cfg["task"] == "register" else "rollout"
            print(
                utc(),
                key,
                arm,
                f"{stats['total_s']:.2f}s",
                [stats["metrics"][s][metric] for s in ("id", PRIMARY[cfg["task"]])],
                flush=True,
            )
    print("DONE", shard, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--minutes", type=float, default=30)
    args = parser.parse_args()
    configure()
    run(**vars(args))
