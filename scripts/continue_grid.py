"""Finish the remaining structured trials after a nonfinite gradient, preserving failures."""

import argparse
import json
import os
import socket
import time
import traceback
from pathlib import Path

import torch

from extension.run import study_module, trial
from src.pilot import ROOT, environment
from study.run import configure, file_hash, groups, put_data, resource_check, utc, write_json


def numerical(error):
    return "for gradients from `parameters` is non-finite" in error


def remaining(root, key, cfg, arms, hashes):
    for arm in arms:
        folder = root / key / arm
        if not folder.exists():
            yield arm
            continue
        record, failure = folder / "record.json", folder / "error.json"
        assert record.is_file() != failure.is_file(), folder
        old = json.loads((failure if failure.exists() else record).read_text())
        assert old["hashes"] == hashes and old["config"] == cfg and old["arm"] == arm
        if failure.exists():
            assert numerical(old["error"]), failure


def run(config, out, device, shard, shards, minutes):
    plan = json.loads(config.read_text())
    assert plan["study"] == plan["experiment"] == "structured" and 0 <= shard < shards
    module = study_module(plan)
    root = out / "structured"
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
    paths = [p for folder in ("study", "src", "extension") for p in (ROOT / folder).glob("*.py")]
    paths.append(ROOT / plan["protocol"])
    hashes = {str(p.relative_to(ROOT)): file_hash(p) for p in paths} | {"config": file_hash(config)}
    driver = file_hash(Path(__file__))
    for index, key, cfg, arms in groups(plan):
        if index % shards != shard:
            continue
        todo = list(remaining(root, key, cfg, arms, hashes))
        if not todo:
            continue
        batches = module.datasets(
            cfg["task"], cfg["seed"], cfg["steps"] * cfg["batch_size"], cfg["eval_size"]
        )
        data = put_data(root, batches)
        for arm in todo:
            if time.monotonic() - start > 60 * minutes:
                raise TimeoutError("Shard limit reached")
            resource_check(device, root)
            folder = root / key / arm
            meta = dict(
                key=key,
                arm=arm,
                config=cfg,
                study=plan["study"],
                hashes=hashes,
                device=env,
                start=utc(),
                data=data,
                continuation_sha256=driver,
            )
            print(utc(), key, arm, "start", flush=True)
            try:
                stats = trial(module, cfg, arm, batches, device, folder)
            except Exception as error:
                write_json(
                    folder / "error.json", meta | {"end": utc(), "error": traceback.format_exc()}
                )
                if numerical(str(error)):
                    print(utc(), key, arm, "nonfinite gradient", flush=True)
                    continue
                raise
            write_json(folder / "record.json", meta | stats | {"end": utc()})
            print(utc(), key, arm, round(stats["total_s"], 3), "s", flush=True)
    print("DONE", shard, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--minutes", type=int, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    if not __debug__:
        raise RuntimeError("Run without -O")
    configure()
    run(**vars(parser.parse_args()))
