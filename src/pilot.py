"""Run one bounded, data-paired development comparison."""

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .evaluate import paired_interval, references, score
from .models import ARMS, Transformer
from .tasks import CONDITIONS, DIMS, LENGTH, generate

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(device):
    def git(*args):
        cmd = ["git", *args]
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout.strip()

    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.machine(),
    )
    return {
        "start_utc": datetime.now(timezone.utc).isoformat(),
        "commit": git("rev-parse", "--verify", "HEAD") or None,
        "dirty": bool(git("status", "--porcelain")),
        "source_sha256": {p.name: digest(p) for p in sorted((ROOT / "src").glob("*.py"))},
        "protocol_sha256": digest(ROOT / "notes/benchmark_protocol.md"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cpu": cpu,
        "cpu_threads": torch.get_num_threads(),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "cublas_workspace_config": os.getenv("CUBLAS_WORKSPACE_CONFIG"),
        "precision": "float32",
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def fit(model, task, train, cfg, device):
    steps, warmup, batch = cfg["steps"], cfg["warmup"], cfg["batch_size"]
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    losses, norms = [], []
    model.train()
    sync(device)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        if step <= warmup:
            scale = step / warmup
        else:
            phase = (step - warmup) / (steps - warmup)
            scale = 0.55 + 0.45 * math.cos(math.pi * phase)
        opt.param_groups[0]["lr"] = cfg["learning_rate"] * scale
        x, y = (a[(step - 1) * batch : step * batch].to(device) for a in train)
        opt.zero_grad(set_to_none=True)
        pred = model(x)
        if task == "register":
            # The CUDA spatial NLL kernel lacks a deterministic implementation.
            loss = F.cross_entropy(pred.flatten(0, 1), y.flatten())
        else:
            loss = F.mse_loss(pred, y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["clip"], error_if_nonfinite=True
        )
        opt.step()
        losses.append(loss.detach())
        norms.append(norm)
    sync(device)
    elapsed = time.perf_counter() - start
    losses, norms = torch.stack(losses), torch.stack(norms)
    if not torch.isfinite(losses).all():
        raise FloatingPointError("Nonfinite training loss")
    return {
        "train_seconds": elapsed,
        "tokens_per_second": steps * batch * LENGTH / elapsed,
        "loss_by_quarter": [v.mean().item() for v in losses.chunk(4)],
        "grad_norm_max": norms.max().item(),
        "grad_norm_median": norms.median().item(),
        "clipped_steps": (norms > cfg["clip"]).sum().item(),
    }


@torch.inference_mode()
def latency_ms(model, x, device):
    for _ in range(5):
        model(x)
    sync(device)
    times = []
    for _ in range(25):
        start = time.perf_counter()
        model(x)
        sync(device)
        times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


def run(task, cfg, device, out):
    if not 0 < cfg["warmup"] < cfg["steps"] or min(cfg["batch_size"], cfg["eval_size"]) <= 0:
        raise ValueError("Invalid schedule or empty dataset")
    if not (cfg["clip"] > 0 and cfg["learning_rate"] > 0 and cfg["weight_decay"] >= 0):
        raise ValueError("Invalid optimization settings")
    n = cfg["steps"] * cfg["batch_size"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    report = {
        "task": task,
        "config": cfg,
        "environment": environment(device),
        "examples": n,
        "tokens": n * LENGTH,
        "data": {},
        "references": {},
        "runs": {},
    }
    d = cfg["width"]
    features, outputs = DIMS[task]
    report["dense_forward_flops_per_example"] = (
        2 * LENGTH * (20 * d * d + d * (features + outputs)) + 8 * LENGTH**2 * d
    )

    def dataset(split, size):
        x, y = generate(task, split, size, cfg["seed"])
        checksum = hashlib.sha256(x.contiguous().numpy())
        checksum.update(y.contiguous().numpy())
        report["data"][split] = {"shape": list(x.shape), "sha256": checksum.hexdigest()}
        return x, y

    train = dataset("train", n)
    evaluation = {}
    for split in CONDITIONS[task]:
        size = min(cfg["eval_size"], 32) if split == "long" else cfg["eval_size"]
        evaluation[split] = dataset(split, size)
        report["references"][split] = references(task, *evaluation[split])

    paired = {}
    for arm in ARMS:
        arm_start = time.perf_counter()
        torch.manual_seed(cfg["seed"])
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = Transformer(task, arm, d).to(device)
        stats = fit(model, task, train, cfg, device)
        stats["parameters"] = sum(p.numel() for p in model.parameters())
        stats["train_peak_cuda_bytes"] = (
            torch.cuda.max_memory_allocated() if device == "cuda" else None
        )
        model.eval()
        stats["median_latency_ms"] = latency_ms(model, evaluation["id"][0][:1].to(device), device)
        stats["metrics"] = {}
        paired[arm] = {}
        for split, (x, y) in evaluation.items():
            stats["metrics"][split], paired[arm][split] = score(
                task, model, x.to(device), y.to(device), probe=split == "id"
            )
        path = out / f"{arm}.pt"
        torch.save(model.state_dict(), path)
        stats["checkpoint"] = path.name
        stats["checkpoint_sha256"] = digest(path)
        stats["total_seconds"] = time.perf_counter() - arm_start
        stats["peak_cuda_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else None
        report["runs"][arm] = stats
        print(
            task, arm, f"{stats['tokens_per_second']:.0f} tok/s", stats["metrics"]["id"], flush=True
        )
        del model

    report["cfc_benefit_ci95"] = {
        arm: {s: paired_interval(task, paired["cfc"][s], paired[arm][s]) for s in evaluation}
        for arm in ("swiglu", "gru")
    }
    report["elapsed_seconds"] = time.perf_counter() - start
    report["process_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=DIMS)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/smoke.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.task, json.loads(args.config.read_text()), args.device, args.out)
