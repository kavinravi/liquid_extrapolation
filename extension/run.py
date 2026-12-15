"""Independent, bounded training runs with complete traces for directly supervised outputs."""

import argparse
import importlib
import json
import os
import socket
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from src.pilot import ROOT, environment, latency_ms
from study.run import configure, file_hash, fit, groups, put_data, resource_check, utc, write_json


def study_module(plan):
    if plan["experiment"] in ("cells", "circuit", "transfer"):
        return importlib.import_module("supplement." + plan["experiment"])
    if plan["experiment"] not in ("paths", "composition", "measured", "structured"):
        raise ValueError("Unknown experiment")
    return importlib.import_module("extension." + plan["experiment"])


@torch.inference_mode()
def predict(net, batches, device):
    net.eval()
    forecasts = {}
    for name, (x, _) in batches.items():
        if name != "train":
            pieces = [net(part.to(device)).cpu() for part in x.split(256)]
            forecasts[name] = torch.cat(pieces).numpy()
            if not np.isfinite(forecasts[name]).all():
                raise FloatingPointError(name)
    return forecasts


def trial(module, cfg, arm, batches, device, folder):
    folder.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    torch.manual_seed(cfg["seed"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    net = module.model(arm, cfg).to(device)
    stats = fit(net, batches["train"], cfg, device, folder)
    stats["params"] = sum(p.numel() for p in net.parameters())
    stats["train_peak_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else None
    torch.save(net.state_dict(), folder / "weights.pt")
    net.eval()
    stats["ms"] = latency_ms(net, batches["id"][0][:1].to(device), device)
    forecasts = predict(net, batches, device)
    np.savez(folder / "predictions.npz", **forecasts)
    stats["metrics"] = module.summarize(
        forecasts, {k: y.numpy() for k, (_, y) in batches.items() if k != "train"}
    )
    stats["peak_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else None
    stats["files"] = {p.name: file_hash(p) for p in sorted(folder.iterdir()) if p.is_file()}
    stats["total_s"] = time.perf_counter() - start
    return stats


def run(config, out, device, shard, shards, minutes):
    plan = json.loads(config.read_text())
    module = study_module(plan)
    if not 0 <= shard < shards or minutes <= 0:
        raise ValueError("Invalid allocation")
    tasks = list(groups(plan))
    base = out / plan["study"]
    base.mkdir(parents=True, exist_ok=True)
    resource_check(device, base)
    start = time.monotonic()
    env = environment(device)
    env.update(
        host=socket.gethostname(),
        gpu_index=os.getenv("CUDA_VISIBLE_DEVICES"),
        shard=shard,
        shards=shards,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        matmul=torch.get_float32_matmul_precision(),
    )
    paths = [
        p
        for package in ("study", "src", "extension")
        for p in sorted((ROOT / package).glob("*.py"))
    ]
    if module.__name__.startswith("supplement."):
        paths.append(Path(module.__file__).resolve())
        paths.extend(ROOT / path for path in getattr(module, "SOURCES", ()))
    paths.append(ROOT / plan["protocol"])
    hashes = {str(p.relative_to(ROOT)): file_hash(p) for p in paths} | {"config": file_hash(config)}
    for index, key, cfg, arms in tasks:
        if index % shards != shard:
            continue
        todo = []
        for arm in arms:
            folder = base / key / arm
            if not folder.exists():
                todo.append(arm)
                continue
            old = json.loads((folder / "record.json").read_text())
            if old["hashes"] != hashes or old["config"] != cfg or old["arm"] != arm:
                raise RuntimeError(f"Conflicting trial {folder}")
        if not todo:
            continue
        batches = module.datasets(
            cfg["task"], cfg["seed"], cfg["steps"] * cfg["batch_size"], cfg["eval_size"]
        )
        data = put_data(base, batches)
        for arm in todo:
            if time.monotonic() - start > minutes * 60:
                raise TimeoutError("Shard limit reached")
            resource_check(device, base)
            folder = base / key / arm
            meta = dict(
                key=key,
                arm=arm,
                config=cfg,
                study=plan["study"],
                hashes=hashes,
                device=env,
                start=utc(),
                data=data,
            )
            print(utc(), key, arm, "start", flush=True)
            try:
                stats = trial(module, cfg, arm, batches, device, folder)
                write_json(folder / "record.json", meta | stats | {"end": utc()})
            except Exception:
                folder.mkdir(exist_ok=True, parents=True)
                write_json(
                    folder / "error.json", meta | {"end": utc(), "error": traceback.format_exc()}
                )
                raise
            print(
                utc(),
                key,
                arm,
                round(stats["total_s"], 2),
                "s",
                stats["metrics"][plan["primary"]],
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
    configure()
    run(**vars(parser.parse_args()))
