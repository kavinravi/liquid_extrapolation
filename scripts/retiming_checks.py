"""Compare every informative quantity for the two half-turn initializations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import retiming
from harness.storage import open_bank, read_manifest, read_record, require
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash

FILES = ("weights.pt", "training.npy", "predictions.npz")


def data(folder, study, task, seed, name):
    key = f"{task}/{seed}/{name}"
    root = folder / "trials" / key / "attempt-001"
    rec = read_record(root / "record.json")
    require(
        rec["study"] == study
        and rec["key"] == key
        and rec["status"] == "ok"
        and all(rec["files"][f] == file_hash(root / f) for f in FILES),
        "Changed or nonfirst fit",
    )
    weights = torch.load(root / FILES[0], map_location="cpu", weights_only=True)
    require(int(weights.pop("half_turn")) == int(name == "shifted"), "Changed shift")
    trace = np.load(root / FILES[1], allow_pickle=False)
    with np.load(root / FILES[2]) as archive:
        pred = dict(archive)
    return rec, weights, trace, pred


def check_design(bank, policy, common):
    x, y = (u.numpy() for u in bank["train"])
    times = x[..., 4]
    index = (times > 0).sum(1) - 1
    counts = np.bincount(index + 1, minlength=7)
    expected = np.bincount([4, 4, *map(len, retiming.PAIRS[policy])], minlength=7)
    require(
        len(x) % 4 == 0
        and (x[..., 3].sum(1) == 1).all()
        and np.array_equal(index, x[..., 3].argmax(1))
        and np.array_equal(counts, expected * (len(x) // 4))
        and (y[x[..., 3] == 0] == 0).all()
        and (x[..., 2] == x[:, 0:1, 2]).all(),
        "Changed count distribution",
    )
    inputs = np.column_stack((x[:, 0, :3], times.sum(1, dtype=float), y.sum(1, dtype=float)))
    np.testing.assert_array_equal(inputs, common.setdefault("training", inputs), strict=True)
    if policy != "fixed":
        for c in (0, 1):
            t = np.sort(times[(x[..., 2] == c) & (times > 0)])
            np.testing.assert_array_equal(t, common.setdefault(c, t), strict=True)
    for k in retiming.TEST:
        u, v = bank[k]
        base, y = bank["id"]
        require(
            torch.equal(v[:, -1], y[:, -1])
            and torch.equal(u[:, 0, :3], base[:, 0, :3])
            and torch.equal(u[:, :, 4].double().sum(1), base[:, :, 4].double().sum(1))
            and torch.equal(u[:, :, 2], base[:, 0:1, 2].expand_as(u[:, :, 2])),
            "Unmatched subdivision",
        )
    return {f"count_{i}": int(counts[i]) for i in range(2, 7)}


def verify(parent, replay):
    folder = LOCAL / parent
    meta = read_manifest(folder)
    plan = OUT / parent / "plan.json"
    cfg = meta["config"]
    require(meta == json.loads(plan.read_text()), "Study mismatch")
    arch = Archive(parent + "_checks", replay)
    rows = []
    for seed in cfg["seeds"]:
        for f in retiming.FAMILIES:
            for d in retiming.DIRECTIONS:
                common = {}
                for policy in retiming.PAIRS:
                    task = f"retiming_{f}_{d}_{policy}"
                    a, b = [
                        data(folder, meta["identity"], task, seed, m) for m in ("kick", "shifted")
                    ]
                    rec, w, trace, pred = a
                    other, v, log, alt = b
                    require(rec["data"] == other["data"] and w.keys() == v.keys(), "Unpaired data")
                    keys = {k: r["key"] for k, r in rec["data"].items()}
                    tests = {k: j for k, j in keys.items() if k != "train"}
                    require(common.setdefault("test", tests) == tests, "Evaluation design changed")
                    info = check_design(open_bank(folder, rec["data"]), policy, common)
                    same_weights = all(torch.equal(w[k], v[k]) for k in w)
                    same_trace = all(
                        np.array_equal(trace[k], log[k]) for k in trace.dtype.names if k != "host_s"
                    )
                    same_even = all(np.array_equal(pred[k], alt[k]) for k in pred if k != "seven")
                    if policy != "adjacent":
                        require(same_weights and same_trace and same_even, "Even symmetry broken")
                    gap = pred["seven"][:, -1, 0].astype(float) - alt["seven"][:, -1, 0]
                    rows.append(
                        dict(
                            task=task,
                            seed=seed,
                            train=keys["train"],
                            seven=keys["seven"],
                            same_weights=same_weights,
                            same_trace=same_trace,
                            same_even=same_even,
                            seven_rms=np.sqrt(np.mean(gap**2)),
                            seven_peak=np.abs(gap).max(),
                            kick=rec["primary"],
                            shifted=other["primary"],
                            **info,
                        )
                    )
        print(seed, len(rows), flush=True)
    require(len(rows) == len(cfg["tasks"]) * len(cfg["seeds"]), "Missing symmetry check")
    arch.finish(
        dict(checks=rows),
        [Path(__file__), plan, ROOT / "retiming/__init__.py", ROOT / "retiming/models.py"],
        study=meta["identity"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", choices=("retiming_pilot", "retiming_replication"))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    verify(args.parent, args.replay)
