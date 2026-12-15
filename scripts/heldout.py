"""Score the exact, predeclared set of 468 checkpoints on a shared final bank."""

import argparse
import json
import lzma
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import one_hot

from scripts.study_audit import save, verify_data, verify_predictions, verify_sources
from src.evaluate import references, rollout
from src.pilot import ROOT, environment
from src.tasks import LENGTH, pendulum_step, switching_step
from study.models import Hybrid
from study.run import (
    configure,
    evaluate,
    file_hash,
    groups,
    put_data,
    resource_check,
    utc,
    write_json,
)

STUDIES = ("confirmation", "position", "mechanism")
FOLDS = {"h1": 3, "h2": 4}


def cases(n, seed, lengths, stiffness, intervals, dwell):
    """Pair severities through common exogenous and initial-state draws."""
    g = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.rand(*shape, generator=g, dtype=torch.float64)

    def batch(states, controls):
        path = torch.stack(states, 1)
        return torch.cat((path[:, :-1], controls), -1).float(), path[:, 1:].float()

    bank = {k: {} for k in ("register", "pendulum", "switching")}
    total = max(lengths)
    symbols = torch.randint(10, (n, total), generator=g)
    symbols[:, 0] %= 2
    symbols[:, LENGTH:] = torch.randint(2, 10, (n, total - LENGTH), generator=g)
    latest = ((symbols < 2) * torch.arange(total)).cummax(1).values
    bits = symbols.gather(1, latest)
    inputs = torch.cat((one_hot(symbols, 10), torch.ones(n, total, 1)), -1)
    for level, t in enumerate(lengths, 1):
        bank["register"][f"h{level}"] = inputs[:, :t].contiguous(), bits[:, :t].contiguous()

    u = draw(n, LENGTH) * 2 - 1
    initial = torch.stack((2 * draw(n) - 1, 1.4 * draw(n) - 0.7), -1)
    k0 = draw(n)
    for level, (lo, hi) in enumerate(stiffness, 1):
        k = lo + (hi - lo) * k0
        states = [initial]
        for force in u.unbind(1):
            states.append(pendulum_step(states[-1], force, k))
        control = torch.stack((u, k[:, None].expand_as(u), torch.full_like(u, 0.1)), -1)
        bank["pendulum"][f"h{level}"] = batch(states, control)

    drive, dt0, count = 2 * draw(n, LENGTH) - 1, draw(n, LENGTH), draw(n, LENGTH)
    phase = torch.randint(2, (n, 1), generator=g)
    for axis, levels in (("h", intervals), ("dwell", dwell)):
        for level, limits in enumerate(levels, 1):
            lo, hi = limits if axis == "h" else (0.15, 0.35)
            dt = lo + (hi - lo) * dt0
            low, high = limits if axis == "dwell" else (2, 4)
            ends = (low + (count * (high - low + 1)).long()).cumsum(1)
            run = torch.searchsorted(ends, torch.arange(LENGTH).repeat(n, 1), right=True)
            mode = (phase + run) % 2
            control = torch.stack((drive, mode, dt), -1)
            y = z = torch.zeros(n, dtype=torch.float64)
            states = [y[:, None]]
            for action in control.unbind(1):
                y, z = switching_step(y, z, *action.unbind(-1))
                states.append(y[:, None])
            bank["switching"][f"{axis}{level}"] = batch(states, control)
    return bank


def final_bank():
    return cases(
        1024,
        20261214,
        (96, 192),
        ((2.5, 3), (3.5, 4)),
        ((0.75, 0.85), (0.95, 1.05)),
        ((9, 11), (12, 14)),
    )


def subgrid(x, count):
    fine = x.repeat_interleave(count, 1)
    fine[:, 1:, 0] = 0
    fine[..., -1] /= count
    return fine


def fine_scores(pred, y, folds):
    assert pred.shape == (len(y), folds * y.shape[1], 1)
    assert np.isfinite(pred).all()
    error = (pred[:, folds - 1 :: folds].astype(np.float64) - y) ** 2
    return dict(
        rollout=float(np.sqrt(error.mean())),
        terminal=float(np.sqrt(error[:, -1].mean())),
        peak=float(np.abs(pred).max()),
    )


def verify_reference(task, x, y, refs):
    if task == "register":
        assert refs == dict(chance_final_accuracy=0.5, last_write_accuracy=1.0)
        return
    obs = x[..., : y.shape[2]].astype(np.float64)
    p = refs["persistence"]
    for key, state in (("one_step_rmse", obs), ("rollout_rmse", obs[:, :1])):
        # Original references were scored in fp32. Rescore independently in double precision.
        np.testing.assert_allclose(np.sqrt(((state - y) ** 2).mean()), p[key], rtol=3e-7)


def training_records(base):
    """Reject missing, duplicate, changed, or partial training jobs before making any final cases."""
    jobs = []
    sources = {}
    references_seen = {}
    for study in STUDIES:
        source = base / f"{study}.json.xz"
        cfg = ROOT / "configs" / f"{study}.json"
        sources[study] = file_hash(source)
        ledger = json.loads(lzma.decompress(source.read_bytes()))
        assert ledger["study"] == study
        verify_sources(ledger["hashes"], cfg)
        for filename, sha in ledger["hashes"].items():
            assert file_hash(cfg if filename == "config" else ROOT / filename) == sha
        expected = {
            (k, a): c for _, k, c, arms in groups(json.loads(cfg.read_text())) for a in arms
        }
        for r in ledger["runs"]:
            assert r["config"] == expected.pop((r["key"], r["arm"]))
            path = base / "runs" / study / r["key"] / r["arm"]
            assert file_hash(path / "weights.pt") == r["files"]["weights.pt"]
            assert file_hash(path / "record.json") == r["record_sha256"]
            identity = r["data"]["id"]
            if identity not in references_seen:
                bank = base / "runs" / study / "data" / f"{identity}.npz"
                assert file_hash(bank) == ledger["data"][identity]["sha256"]
                with np.load(bank, allow_pickle=False) as f:
                    verify_reference(r["config"]["task"], f["x"], f["y"], r["references"])
                references_seen[identity] = r["references"]
            assert r["references"] == references_seen[identity]
            jobs.append(r)
        assert not expected
    assert len(jobs) == 468
    return sources, jobs


@torch.inference_mode()
def predict(r, path, batches, folder, device):
    folder.mkdir(parents=True, exist_ok=False)
    cfg = r["config"]
    net = Hybrid(cfg["task"], r["arm"], cfg["width"], cfg["placement"], cfg["position"])
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.to(device).eval()
    t0 = time.monotonic()
    scores = evaluate(net, batches, device, folder)
    native_grid_s = time.monotonic() - t0
    if cfg["task"] == "switching":
        fine = {}
        for level, folds in FOLDS.items():
            x, y = batches[level]
            fine[level] = rollout(net, subgrid(x, folds).to(device), 1).cpu().numpy()
            scores[level + "_fine"] = fine_scores(fine[level], y.numpy(), folds)
        np.savez(folder / "substeps.npz", **fine)
    return dict(
        native_grid_s=native_grid_s,
        total_s=time.monotonic() - t0,
        metrics=scores,
        files={p.name: file_hash(p) for p in sorted(folder.iterdir())},
    )


def verify_case(folder, targets, stats):
    required = {"predictions.npz"}
    if "dwell1" in targets:
        required.add("substeps.npz")
    assert set(stats["files"]) == required
    for name, digest in stats["files"].items():
        assert file_hash(folder / name) == digest
    recalculated, _ = verify_predictions(folder, targets)
    if "dwell1" in targets:
        with np.load(folder / "substeps.npz") as f:
            assert set(f.files) == set(FOLDS)
            for level, folds in FOLDS.items():
                recalculated[level + "_fine"] = fine_scores(f[level], targets[level], folds)
    assert recalculated.keys() == stats["metrics"].keys()
    for name, measures in recalculated.items():
        assert measures.keys() == stats["metrics"][name].keys()
        for key, value in measures.items():
            np.testing.assert_allclose(value, stats["metrics"][name][key], atol=1e-12, rtol=1e-10)


def run(base, device):
    start = time.monotonic()
    resource_check(device, base)
    sources, jobs = training_records(base)
    root = base / "heldout"
    root.mkdir(exist_ok=False)
    env = environment(device)
    env.update(host=socket.gethostname(), gpu_index=os.getenv("CUDA_VISIBLE_DEVICES"))
    hashes = {
        s: file_hash(ROOT / s)
        for s in (
            "scripts/heldout.py",
            "scripts/study_audit.py",
            "notes/confirmation.md",
            "notes/benchmark_protocol.md",
            "scripts/confirmation_results.py",
            "scripts/compare.py",
            *(f"configs/{study}.json" for study in STUDIES),
            *(
                str(p.relative_to(ROOT))
                for module in ("src", "study")
                for p in sorted((ROOT / module).glob("*.py"))
            ),
        )
    }
    bank = final_bank()
    data = {k: put_data(root, cases) for k, cases in bank.items()}
    refs = {k: {s: references(k, *b) for s, b in cases.items()} for k, cases in bank.items()}
    meta = dict(inputs=data, training=sources, device=env, references=refs, hashes=hashes)
    write_json(root / "bank.json", meta)
    for i, r in enumerate(jobs, 1):
        if time.monotonic() - start > 3550:
            raise TimeoutError("One-hour cap")
        resource_check(device, root)
        key = Path(r["study"]) / r["key"] / r["arm"]
        print(utc(), i, key, flush=True)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        row = dict(
            key=r["key"],
            arm=r["arm"],
            study=r["study"],
            start=utc(),
            weights=r["files"]["weights.pt"],
            training_record=r["record_sha256"],
        )
        trial = predict(
            r, base / "runs" / key / "weights.pt", bank[r["config"]["task"]], root / key, device
        )
        peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
        write_json(root / key / "record.json", row | trial | dict(end=utc(), peak_bytes=peak))
    print("DONE", len(jobs), time.monotonic() - start, flush=True)


def audit(base):
    sources, jobs = training_records(base)
    root = base / "heldout"
    meta = json.loads((root / "bank.json").read_text())
    assert sources == meta["training"]
    for name, h in meta["hashes"].items():
        assert file_hash(ROOT / name) == h
    checked, records = {}, []
    targets = {k: verify_data(root, v, checked) for k, v in meta["inputs"].items()}
    assert len(list(root.rglob("record.json"))) == len(jobs) and len(checked) == 8
    for r in jobs:
        folder = root / r["study"] / r["key"] / r["arm"]
        row = json.loads((folder / "record.json").read_text())
        assert all(row[k] == r[k] for k in ("study", "key", "arm"))
        assert row["weights"] == r["files"]["weights.pt"]
        assert row["training_record"] == r["record_sha256"]
        verify_case(folder, targets[r["config"]["task"]], row)
        records.append(row | dict(record_sha256=file_hash(folder / "record.json")))
    save(meta | dict(data=checked, runs=records), base / "heldout.json.xz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable integrity checks")
    configure()
    if args.audit:
        audit(args.base)
    else:
        run(args.base, args.device)
