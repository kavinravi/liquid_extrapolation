"""Rescore fixed-weight radial gates and log the actual expansion regions at half time."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from extension.paths import subdivide
from fractional import installed
from harness import build_model
from harness.storage import open_bank
from radial import RULES, radius, reflect
from scripts.alias_scores import rms
from scripts.compare import write_csv
from scripts.fractional_scores import summarize
from scripts.resumed_study import load_resumed
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

STUDY = "radial"
REF = "fractional_replication"


def diagnostic(module, inputs, outputs):
    """The regular half step expands exactly on crossings with q > sqrt(p), away from kinks."""
    x, t = inputs
    if not (t == 0.5).all():
        raise ValueError("Expected the half-step split")
    center, v, (p, q, R, _) = module.coefficients(x)
    before = torch.cat((torch.zeros_like(outputs[:, :1]), outputs[:, :-1]), dim=1)
    r = radius(reflect(before - center, v))
    after = radius(reflect(outputs - center, v))
    base = (1 - p) * R / (1 - q)
    k = (torch.log1p((r - R).clamp_min(0) / base) / (-q.log())).ceil()
    lower = R + base * torch.expm1((1 - k) * q.log())
    top = R + base * torch.expm1(-k * q.log())
    crossing = (r > R) & (lower < r) & (r < top) & (after < lower)
    return torch.stack((r, after, p, q, R, lower, top, crossing), -1).cpu().numpy()


def expand(data):
    r, after, p, q, R, lo, hi, crossing = data.transpose(3, 0, 1, 2).astype(float)
    unsafe = q > np.sqrt(p)
    active = unsafe & (crossing > 0)
    if np.any(active & ((r <= R) | (lo >= r) | (r >= hi) | (after >= lo))):
        raise ValueError("Invalid expanding interval")
    return dict(
        planes=p.size,
        unsafe=unsafe.sum(),
        crossings=crossing.sum(),
        expanding=active.sum(),
        max_root=np.max(np.maximum(p, q) / np.sqrt(p)),
        max_active=np.where(active, q / np.sqrt(p), 0).max(),
    )


@torch.inference_mode()
def run():
    configure()
    root, meta, records, previous = load_resumed(STUDY)
    _, ref, earlier, attempts = load_resumed(REF)
    if previous or attempts or len(records) != 288 or len(earlier) != 336:
        raise ValueError("Incomplete original comparison")
    out = root.parent / "radial_scores"
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    replay = OUT / STUDY / "replay.json"
    checks = json.loads(replay.read_text())["records"]
    if len(checks) != 288 or any(
        r["max_abs"] or r["flips"] or not r["checks"] or r["study"] != meta["identity"]
        for r in checks
    ):
        raise ValueError("Exact replay required")
    cfg = meta["config"]
    size = cfg["eval_batch"]
    rows, regions = [], []

    def forward(x):
        return torch.cat([net(a) for a in x.split(size)]).numpy()

    for task in cfg["tasks"]:
        for seed in cfg["seeds"]:
            group = f"{task}/{seed}/"
            data = records[group + "free"]["data"]
            if any(
                r["data"] != data
                for inventory in (records, earlier)
                for key, r in inventory.items()
                if key.startswith(group)
            ):
                raise ValueError("Different controls, targets or training examples")
            bank = open_bank(root, {k: v for k, v in data.items() if k != "train"})
            for model, spec in cfg["models"].items():
                rec = records[group + model]
                folder = root / "trials" / rec["key"] / "attempt-001"
                net = build_model(task, spec, cfg["training"]["width"]).eval()
                net.load_state_dict(
                    torch.load(folder / "weights.pt", weights_only=True, map_location="cpu")
                )
                with np.load(folder / "predictions.npz") as saved:
                    original = {k: saved[k] for k in bank}
                save = {"repeated": forward(subdivide(bank["double"][0], 2))}
                pieces = []

                def collect(module, args, outputs):
                    pieces.append(diagnostic(module, args, outputs))

                with net.cell.register_forward_hook(collect):
                    verified = forward(bank["short"][0])
                np.testing.assert_array_equal(verified, original["short"])
                save["regions"] = np.concatenate(pieces)
                labels = dict(task=task, model=model, seed=seed)
                regions.append(dict(**labels, **expand(save["regions"])))
                for rule in RULES:
                    net.cell.rule = rule
                    start = time.perf_counter()
                    pred = {k: forward(x) for k, (x, _) in bank.items()}
                    cost = time.perf_counter() - start
                    np.testing.assert_array_equal(pred["id"], original["id"])
                    for split, v in pred.items():
                        if rule == "regular":
                            np.testing.assert_array_equal(v, original[split])
                        save[f"{rule}_{split}"] = v
                        y = bank[split][1].double().numpy()
                        err = v - y
                        finite = bool(np.isfinite(err).all())
                        diff = (
                            rms(v.astype(float) - save["repeated"][:, 1::2])
                            if split == "double" and finite
                            else None
                        )
                        rows.append(
                            dict(
                                **labels,
                                rule=rule,
                                split=split,
                                qualified=rec["id_ok"],
                                finite=finite,
                                rmse=rms(err) if finite else None,
                                terminal=rms(err[:, -1]) if finite else None,
                                peak=np.abs(v).max() if finite else None,
                                id_change=0.0,
                                double_diff=diff,
                                full_eval_s=cost if split == "id" else None,
                            )
                        )
                np.savez_compressed(raw / f"{task}-{seed}-{model}.npz", **save)
            print(task, seed, len(rows), flush=True)
    for name, values in (("scores", rows), ("summary", summarize(rows)), ("regions", regions)):
        write_csv(out / f"{name}.csv", values)
    files = [
        Path(__file__),
        ROOT / "scripts/resumed_study.py",
        ROOT / "scripts/alias_scores.py",
        ROOT / "scripts/fractional_scores.py",
    ]
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            reference=ref["identity"],
            replay=file_hash(replay),
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in files},
            files={
                str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
