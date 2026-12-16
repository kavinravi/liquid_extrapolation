"""Check the untouched parent, synthetic training stream and ordinary predictions on ML2."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from harness.plan import checkpoint, digest, load_config
from harness.storage import open_bank, read_manifest, read_record, require
from retrofits import installed, unlabeled
from study.run import file_hash

STABLE = ("id", "equal", "repeat_four", "repeat_eight")
BASE = "ridge_swiglu"


def frozen(parent, student):
    extra = {k for k in student if k.startswith("branches.")}
    require(
        set(student) - extra == set(parent)
        and all(
            student[k].dtype == p.dtype and torch.equal(student[k], p)
            for k, p in parent.items()
        ),
        "Teacher changed",
    )
    up = [k for k in extra if k.endswith(".up.weight") and ".cell." not in k]
    require(up and all(torch.count_nonzero(student[k]) for k in up), "No branch update")
    return sum(student[k].numel() for k in extra)


def record(root, identity, key):
    path = root / "trials" / key / "attempt-001"
    r = read_record(path / "record.json")
    require(
        r["trial"] == digest([identity, key, r["data"]])
        and r["study"] == identity
        and r["key"] == key
        and r["status"] == "ok"
        and r["attempt"] == 1
        and r["files"]["weights.pt"] == file_hash(path / "weights.pt"),
        "Invalid weights",
    )
    return r, path


def verify(cfg, folder):
    roots = {
        v["kwargs"]["parent"] for v in cfg["models"].values() if "checkpoint" not in v
    }
    require(len(roots) == 1 and roots <= {"blend_a", "blend_b"}, "Unexpected source")
    root = Path("../sweeps") / roots.pop()
    parent = read_manifest(root)
    result = {}
    for t, s in product(cfg["tasks"], cfg["seeds"]):
        key = f"{t}/{s}/{BASE}"
        rec, d = record(root, parent["identity"], key)
        require(
            rec["updates"] == 2048
            and d / "weights.pt" == checkpoint(cfg["models"][BASE], t, s),
            "Wrong source",
        )
        result[key] = rec["trial"], rec["files"]["weights.pt"]
    info = dict(
        source=parent["identity"],
        originals=len(result),
        digest=digest(result),
        checker=file_hash(Path(__file__)),
    )
    if folder is None:
        return info
    plan = read_manifest(folder)
    require(plan["config"] == cfg, "Configuration changed")
    fit = cfg["training"]
    bounds = {k: 0.0 for k in STABLE}
    count = 0
    updates = {}
    loaded = {}
    for t, s in product(cfg["tasks"], cfg["seeds"]):
        ref = None
        key = f"{t}/{s}/{BASE}"
        require(plan["checkpoints"][key] == result[key][1], "Parent changed")
        original = torch.load(
            checkpoint(cfg["models"][BASE], t, s), map_location="cpu", weights_only=True
        )
        for name, spec in cfg["models"].items():
            key = f"{t}/{s}/{name}"
            r, path = record(folder, plan["identity"], key)
            if ref is None:
                require(name == BASE, "Need ordinary output first")
                ref = r["data"]
                stored = open_bank(folder, ref)["train"]
                expected = unlabeled(s, fit["steps"] * fit["batch_size"])
                require(
                    all(
                        torch.equal(x, y) for x, y in zip(stored, expected, strict=True)
                    ),
                    "Training bank includes other data",
                )
            require(r["data"] == ref, "Input mismatch")
            if "checkpoint" in spec:
                require(
                    r["updates"] == r["tokens"] == r["labels"] == 0
                    and r["input_checkpoint"] == plan["checkpoints"][key],
                    "Not a frozen control",
                )
                loaded[key] = r["trial"]
            else:
                student = torch.load(
                    path / "weights.pt", map_location="cpu", weights_only=True
                )
                n = frozen(original, student)
                require(
                    r["trainable"] == n and r["updates"] == fit["steps"],
                    "Wrong trainable dimensions",
                )
                updates[key] = r["trial"]
            if name != BASE and spec["factory"] != "retrofits:Graft":
                continue
            f = path / "predictions.npz"
            require(file_hash(f) == r["files"][f.name], "Changed prediction")
            with np.load(f, allow_pickle=False) as a:
                if name == BASE:
                    base = {k: a[k] for k in STABLE}
                else:
                    for k, v in base.items():
                        x = a[k]
                        require(
                            v.shape == x.shape and np.isfinite(x).all(),
                            "Invalid predictions",
                        )
                        bounds[k] = max(bounds[k], float(np.abs(v - x).max()))
                        count += x.size
    require(max(bounds.values()) < 1e-4, "Unintended changes at ordinary steps")
    return info | dict(
        identity=plan["identity"],
        maxima=bounds,
        checked=count,
        adapted=len(updates),
        loaded=len(loaded),
        trials=digest(updates | loaded),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    with installed():
        cfg = load_config("configs/" + args.study + ".json")
        print(
            json.dumps(
                verify(cfg, Path("../sweeps") / args.study if args.verify else None)
            )
        )
