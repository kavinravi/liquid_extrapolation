"""Evaluate the minimum Lipschitz constant extension of each saved radial map."""

import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import radial
from extension.paths import subdivide
from fractional import installed
from harness import build_model
from harness.storage import open_bank
from scripts.alias_scores import rms
from scripts.compare import write_csv
from scripts.fractional_scores import summarize
from scripts.resumed_study import load_resumed
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def optimal(r, p, q, R, t, polygon=False):
    if polygon:
        raise ValueError("Use the regular or tail clock")
    a = torch.maximum(p, q)
    inside = r <= R
    j = (torch.log(r.clamp_min(torch.finfo(r.dtype).tiny) / R) / p.log()).floor().clamp_min(0)
    base = (1 - p) * R / (1 - q)
    k = (-torch.log1p((r - R).clamp_min(0) / base) / q.log()).ceil()
    lo = torch.where(inside, R * p.pow(j + 1), R + base * torch.expm1((1 - k) * q.log()))
    gap = torch.where(inside, R * (1 - p) * p.pow(j), base * (1 - q) * q.pow(-k))
    # Measure relative to the lower knot. Subtraction from the upper one loses precision at small q.
    diff = torch.expm1(t * a.log())
    delta = (1 + diff) * (r - lo) + a * diff * gap / (1 - a)
    value = lo + torch.where(delta >= 0, delta, delta * torch.where(inside, p, q) / a)
    return torch.where(r == 0, r, value)


def direct(r, p, q, R, t):
    """Independent binary64 version from the phase coordinate in the note."""
    a = torch.maximum(p, q)
    B = R * (1 - p) / (1 - q)
    j = torch.where(
        r <= R,
        (torch.log(r / R) / p.log()).floor(),
        -(-torch.log1p((r - R).clamp_min(0) / B) / q.log()).ceil(),
    )

    def knot(j):
        return torch.where(
            j >= 0, R * p.pow(j.clamp_min(0)), R + B * torch.expm1(j.clamp_max(0) * q.log())
        )

    left, right = knot(j), knot(j + 1)
    phase = torch.log1p(-(1 - a) * (left - r) / (left - right)) / a.log() + t
    index = j + phase.floor()
    left, right = knot(index), knot(index + 1)
    return left + (left - right) * torch.expm1((phase - phase.floor()) * a.log()) / (1 - a)


def numerical():
    gen = torch.Generator().manual_seed(58031)

    def draw():
        return torch.rand(8192, dtype=torch.float64, generator=gen)

    p, q = 0.02 + 0.96 * draw(), 0.02 + 0.96 * draw()
    R, t = 0.02 + 0.98 * draw(), draw()
    b = R * (1 - p) / (1 - q)
    rows = []
    for key, r in (
        ("random", 12 * draw()),
        ("inner", R * p**3),
        ("break", R),
        ("outer", R + b * (q**-1 - 1)),
    ):
        ref = direct(r, p, q, R, t)
        for dtype in (torch.float64, torch.float32):
            args = [v.to(dtype) for v in (r, p, q, R, t)]
            value = optimal(*args)
            err = (value.double() - ref).abs()
            if not torch.isfinite(err).all() or err.max() > (
                2e-5 if dtype == torch.float32 else 1e-11
            ):
                raise ArithmeticError("Different clocks")
            rows.append(
                dict(
                    case=key,
                    dtype=str(dtype),
                    n=len(r),
                    maximum=err.max().item(),
                    rms=err.square().mean().sqrt().item(),
                )
            )
    return rows


@torch.inference_mode()
def run():
    configure()
    root, meta, records, previous = load_resumed("radial")
    cfg = meta["config"]
    path = OUT / "radial/replay.json"
    replay = json.loads(path.read_text())["records"]
    if (
        previous
        or len(records) != 288
        or len(replay) != 288
        or any(r["study"] != meta["identity"] or r["max_abs"] or not r["checks"] for r in replay)
    ):
        raise ValueError("Incomplete comparison")
    out = root.parent / "tail_clock"
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    write_csv(out / "knots.csv", numerical())
    rows = []
    for task in cfg["tasks"]:
        for seed in cfg["seeds"]:
            data = records[f"{task}/{seed}/free"]["data"]
            bank = open_bank(root, {k: v for k, v in data.items() if k != "train"})
            for model, spec in cfg["models"].items():
                record = records[f"{task}/{seed}/{model}"]
                if record["data"] != data:
                    raise ValueError("Case mismatch")
                d = root / "trials" / record["key"] / "attempt-001"
                net = build_model(task, spec, cfg["training"]["width"]).eval()
                net.load_state_dict(
                    torch.load(d / "weights.pt", weights_only=True, map_location="cpu")
                )

                def forward(x):
                    return torch.cat([net(a) for a in x.split(cfg["eval_batch"])]).numpy()

                start = time.perf_counter()
                with patch.object(radial, "subdivide", optimal):
                    predictions = {k: forward(x) for k, (x, _) in bank.items()}
                elapsed = time.perf_counter() - start
                repeated = forward(subdivide(bank["double"][0], 2))[:, 1::2]
                with np.load(d / "predictions.npz") as saved:
                    for split, pred in predictions.items():
                        agreement = rms(saved[split].astype(float) - pred)
                        if split == "id":
                            np.testing.assert_array_equal(saved[split], pred)
                        if model in ("fast", "linear") and agreement >= 1e-4:
                            raise ArithmeticError("Numerical disagreement with the regular clock")
                        y = bank[split][1].double().numpy()
                        err = pred - y
                        if not np.isfinite(err).all():
                            raise ArithmeticError("Nonfinite tail-clock forecast")
                        delta = rms(pred.astype(float) - repeated) if split == "double" else None
                        if delta is not None and delta >= 1e-4:
                            raise ArithmeticError("Subdivision changed endpoints")
                        rows.append(
                            dict(
                                task=task,
                                model=model,
                                seed=seed,
                                split=split,
                                rule="optimal",
                                qualified=record["id_ok"],
                                rmse=rms(err),
                                terminal=rms(err[:, -1]),
                                peak=abs(pred).max(),
                                id_change=0.0,
                                regular_diff=agreement,
                                double_diff=delta,
                                full_eval_s=elapsed if split == "id" else None,
                            )
                        )
                np.savez_compressed(raw / f"{task}-{seed}-{model}.npz", **predictions)
            print(task, seed, len(rows), flush=True)
    write_csv(out / "scores.csv", rows)
    write_csv(out / "summary.csv", summarize(rows))
    sources = (
        Path(__file__),
        ROOT / "scripts/resumed_study.py",
        ROOT / "scripts/alias_scores.py",
        ROOT / "scripts/fractional_scores.py",
        ROOT / "notes/tail_clock.md",
    )
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            replay=file_hash(path),
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={
                str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
