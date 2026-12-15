"""Wall time and fidelity of three fully differentiated interval-training objectives."""

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from exposure import H, installed
from harness import TASKS
from harness.plan import load_config, source_hashes
from harness.storage import require
from observedfit import Sensor
from pulses.systems import truth
from scripts.compare import write_csv
from src.pilot import ROOT, environment, sync
from study.run import configure, file_hash, resource_check, token_loss, utc, write_json

MODES = ("roll", "pair", "scan")
LAWS = ("diag", "abs", "cubic")


def inputs(seed, law, length):
    u = np.ones((32, 1024, 3), dtype=np.float32)
    u[..., 0] = np.random.default_rng(seed).uniform(-1, 1, u.shape[:2])
    u[..., 2] = H
    x = u[:, :length]
    y = truth(x, "linear" if law == "diag" else law) - 1
    return torch.from_numpy(x[..., ::2].copy()), torch.from_numpy(y[..., None])


def measure(model, x, y, mode, device, repeats):
    model.objective = mode
    times = []
    bytes_used = []
    for j in range(repeats):
        model.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        sync(device)
        start = time.perf_counter()
        p = model.supervised(x, y)
        cost = token_loss(p, y)
        cost.mean().backward()
        sync(device)
        times.append((time.perf_counter() - start) * 1000)
        if device == "cuda":
            bytes_used.append(torch.cuda.max_memory_allocated())
        output = p.detach().cpu().numpy()
        loss = cost.detach().cpu().numpy()
        grad = torch.cat([p.grad.flatten() for p in model.parameters()]).cpu().numpy()
        if not j:
            raw = dict(output=output, loss=loss, gradient=grad)
            require(
                all(np.isfinite(v).all() for v in raw.values()), "Nonfinite observation or gradient"
            )
        else:
            for name, v in zip(raw, (output, loss, grad), strict=True):
                require(np.array_equal(raw[name], v), f"Nonrepeatable {mode} {name}")
        del p, cost
    timing = dict(
        ms=float(np.median(times[2:])) if repeats > 2 else None,
        peak_bytes=max(bytes_used) if bytes_used else None,
    )
    timing |= {f"ms_{i}": t for i, t in enumerate(times)}
    timing |= {f"bytes_{i}": b for i, b in enumerate(bytes_used)}
    return timing, raw


def compare(raw, mode):
    f = raw["roll"]
    q = raw[mode]
    g, h = (v["gradient"].astype(float) for v in (f, q))
    dist = np.linalg.norm(g - h)
    base = np.linalg.norm(g)
    size = np.linalg.norm(h)
    delta = f["output"].astype(float) - q["output"]
    require(base > 0 and size > 0, "Undefined relative gradient or direction")
    cosine = float(np.clip(g @ h / (base * size), -1, 1))
    return dict(
        mse=q["loss"].mean(dtype=float),
        difference=np.sqrt(np.mean(delta**2)),
        maximum=np.abs(delta).max(),
        grad_norm=size,
        gradient_gap=dist,
        relative_gradient=dist / base,
        angle_degrees=math.degrees(math.acos(cosine)),
    )


def run(out, device):
    if not __debug__:
        raise RuntimeError("Assertions required")
    configure()
    check = device == "cpu"
    raw = out / "raw"
    raw.mkdir(parents=True)
    resource_check(device, out)
    cfg = ROOT / "configs/observedfit_pilot.json"
    hashes = source_hashes(load_config(cfg))
    for k in (
        "configs/observedfit_pilot.json",
        "notes/observed_cost.md",
        "scripts/observed_cost.py",
    ):
        hashes[k] = file_hash(ROOT / k)
    env = environment(device)
    rng = random.Random(14129)
    jobs = [
        (seed, k, n, precision)
        for seed in ((14101,) if check else (14101, 14107, 14117))
        for k in LAWS
        for n in ((24,) if check else (24, 128, 512, 1024))
        for precision in (32, 64)
        if n <= 128 or precision == 32
    ]
    rng.shuffle(jobs)
    rows = []
    for i, (seed, k, n, precision) in enumerate(jobs, 1):
        print(i, len(jobs), seed, k, n, precision, flush=True)
        resource_check(device, out)
        dtype = {32: torch.float32, 64: torch.float64}[precision]
        torch.manual_seed(seed)
        model = Sensor(TASKS["exposure_linear"], 32, view="event", law=k, objective="roll")
        stem = f"{seed}-{k}-{n}-{precision}"
        if not (raw / f"{seed}.pt").exists():
            torch.save(model.state_dict(), raw / f"{seed}.pt")
        else:
            state = torch.load(raw / f"{seed}.pt", weights_only=True, map_location="cpu")
            require(
                all(torch.equal(v, state[name]) for name, v in model.state_dict().items()),
                "Different weights",
            )
        model = model.to(device, dtype)
        x, y = (v.to(device, dtype) for v in inputs(seed, k, n))
        arrays = dict(inputs=x.cpu().numpy(), plant=y.cpu().numpy())
        noise = torch.sin(torch.arange(y.numel(), device=device, dtype=dtype)).reshape_as(y)
        reference = None
        for epsilon in (0.0, 0.01, 0.001, 0.0001):
            target = y if not epsilon else reference + epsilon * noise
            repeats = 9 if not epsilon and precision == 32 else 1
            timings, answers = {}, {}
            for mode in rng.sample(MODES, len(MODES)):
                timings[mode], answers[mode] = measure(model, x, target, mode, device, repeats)
            if not epsilon:
                reference = torch.from_numpy(answers["roll"]["output"]).to(device)
            else:
                require(
                    np.array_equal(answers["roll"]["output"], reference.cpu().numpy()),
                    "Target leaked",
                )
            arrays[f"{epsilon}_target"] = target.cpu().numpy()
            for mode in MODES:
                metrics = compare(answers, mode)
                if mode == "scan" and k == "diag":
                    require(
                        metrics["maximum"] < (2e-6 if precision == 32 else 5e-14),
                        "Affine identity failed",
                    )
                rows.append(
                    dict(
                        seed=seed,
                        law=k,
                        length=n,
                        bits=precision,
                        amplitude=epsilon,
                        mode=mode,
                        **metrics,
                        **timings[mode],
                    )
                )
                for measurement, v in answers[mode].items():
                    arrays[f"{epsilon}_{mode}_{measurement}"] = v
        np.savez_compressed(raw / (stem + ".npz"), **arrays)
    write_csv(out / "scores.csv", rows)
    write_json(
        out / "manifest.json",
        dict(
            sources=hashes,
            hardware=env,
            ended=utc(),
            files={
                str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()
            },
        ),
    )
    print(len(rows), "measurements complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = cli.parse_args()
    with installed():
        run(**vars(args))
