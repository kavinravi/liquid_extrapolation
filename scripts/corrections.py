"""Timed Newton iterations from observations and a completely unobserved initial path."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from correction import Probe, iterate
from exposure import installed
from harness import TASKS
from harness.storage import require
from scripts.compare import write_csv
from scripts.observed_cost import inputs, measure, compare
from src.pilot import ROOT, environment
from study.run import configure, file_hash, resource_check, write_json, utc

MODES = ["roll", *[f"{kind}_{k}" for kind in ("zero", "mean") for k in (1, 2, 3, 4, 6)]]


@torch.no_grad()
def diagnostic(model, x, y, answers, mode, arrays):
    kind, n = mode.split("_")
    v, h, B, upper = iterate(
        *model.physical(x), steps=int(n), target=y if kind == "mean" else None, bound=True
    )
    for k, z in zip(
        ("prediction", "h", "state_bound", "output_bound"), (v, h, B, upper), strict=True
    ):
        arrays[mode + "_" + k] = z.cpu().numpy()
    gap = np.abs(arrays[mode + "_prediction"] - answers["roll"]["output"])
    same = np.abs(arrays[mode + "_prediction"] - answers[mode]["output"])
    excess = (gap - arrays[mode + "_output_bound"]).max()
    tol = 3e-6 if x.dtype == torch.float32 else 1e-12
    require(max(same.max(), excess) < tol, "Different evaluation or bound")
    return dict(bound=upper.max().item(), excess=excess, recompute=same.max())


def run(parent, out, device):
    configure()
    ref = json.loads((parent / "manifest.json").read_text())
    require(ref["hardware"]["device"] == device, "Wrong reference device")
    sources = ref["sources"].copy()
    for name in ("correction/__init__.py", "scripts/corrections.py", "notes/corrections.md"):
        sources[name] = file_hash(ROOT / name)
    require(all(file_hash(ROOT / name) == v for name, v in sources.items()), "Changed model code")
    raw = out / "raw"
    raw.mkdir(parents=True)
    resource_check(device, out)
    env = environment(device)
    rng = random.Random(14137)
    guard = device == "cpu"
    jobs = [
        (seed, law, n, bits)
        for seed in ((14101,) if guard else (14101, 14107, 14117))
        for law in ("abs", "cubic")
        for n in ((24,) if guard else (24, 128, 1024))
        for bits in (32, 64)
        if n == 128 or bits == 32 or guard
    ]
    rng.shuffle(jobs)
    results = []
    for i, (seed, law, n, bits) in enumerate(jobs, 1):
        resource_check(device, out)
        stem = f"{seed}-{law}-{n}-{bits}"
        print(i, len(jobs), stem, flush=True)
        source = parent / "raw" / (stem + ".npz")
        weights = parent / "raw" / f"{seed}.pt"
        for path in (weights, source):
            require(file_hash(path) == ref["files"][f"raw/{path.name}"], "Changed reference")
        torch.manual_seed(seed)
        model = Probe(TASKS["exposure_linear"], 32, view="event", law=law, objective="roll")
        state = torch.load(weights, weights_only=True, map_location="cpu")
        require(
            all(torch.equal(v, state[name]) for name, v in model.state_dict().items()),
            "Initialization mismatch",
        )
        if not (raw / weights.name).exists():
            torch.save(state, raw / weights.name)
        dtype = torch.float32 if bits == 32 else torch.float64
        model = model.to(device, dtype)
        x, y = (v.to(device, dtype) for v in inputs(seed, law, n))
        arrays = dict(inputs=x.cpu().numpy(), plant=y.cpu().numpy())
        answers, times = {}, {}
        for mode in rng.sample(MODES, len(MODES)):
            times[mode], answers[mode] = measure(model, x, y, mode, device, 9 if bits == 32 else 1)
            arrays.update({mode + "_" + k: v for k, v in answers[mode].items()})
        with np.load(source) as prev:
            for name in ("inputs", "plant"):
                np.testing.assert_array_equal(arrays[name], prev[name])
            for current, old in (("mean_1", "scan"), ("roll", "roll")):
                for k, v in answers[current].items():
                    np.testing.assert_array_equal(v, prev[f"0.0_{old}_{k}"])
        for mode in MODES:
            extra = {} if mode == "roll" else diagnostic(model, x, y, answers, mode, arrays)
            stats = compare(answers, mode)
            results.append(
                dict(
                    seed=seed,
                    law=law,
                    length=n,
                    bits=bits,
                    mode=mode,
                    **stats,
                    **times[mode],
                    **extra,
                    close=stats["maximum"] < 1e-5 and stats["relative_gradient"] < 1e-3,
                )
            )
        np.savez_compressed(raw / (stem + ".npz"), **arrays)
    write_csv(out / "scores.csv", results)
    write_json(
        out / "manifest.json",
        dict(
            sources=sources,
            prior_cost=file_hash(parent / "manifest.json"),
            hardware=env,
            ended=utc(),
            files={
                str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()
            },
        ),
    )
    print(len(results), "measurements complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    with installed():
        run(**vars(cli.parse_args()))
