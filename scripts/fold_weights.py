"""Verify each source weight, then check the frozen evaluation on ML2."""

import json
from pathlib import Path
from itertools import product
import argparse
import numpy as np

from blends import installed
from folding import RULES
from harness.plan import checkpoint, digest, load_config
from harness.storage import read_manifest, read_record, require
from study.run import file_hash

SOURCES = tuple(
    "ridge_" + m
    for m in (
        "swiglu",
        "gru",
        "power",
        "affine",
        "liquid",
        "two_stage_both",
        "standalone_liquid",
    )
)


def records(root, cfg):
    manifest = read_manifest(root)
    old = manifest["config"]
    require(
        cfg["tasks"] == old["tasks"]
        and cfg["seeds"] == old["seeds"]
        and cfg["training"]["width"] == old["training"]["width"] == 48,
        "Mismatched source",
    )
    entries = {}
    for task, seed, model in product(cfg["tasks"], cfg["seeds"], SOURCES):
        key = f"{task}/{seed}/{model}"
        attempt = root / "trials" / key / "attempt-001"
        r = read_record(attempt / "record.json")
        sha = file_hash(attempt / "weights.pt")
        require(
            r["study"] == manifest["identity"]
            and r["trial"] == digest([r["study"], key, r["data"]])
            and r["key"] == key
            and r["status"] == "ok"
            and r["attempt"] == 1
            and r["files"]["weights.pt"] == sha
            and r["updates"] == old["training"]["steps"],
            "Source checkpoint changed",
        )
        entries[key] = [r["trial"], sha]
    for model, spec in cfg["models"].items():
        target = model if model in SOURCES else SOURCES[0]
        if target == model:
            require(
                spec == old["models"][target] | {"checkpoint": spec["checkpoint"]},
                "Changed control",
            )
        for t, s in product(cfg["tasks"], cfg["seeds"]):
            require(
                checkpoint(spec, t, s)
                == root / f"trials/{t}/{s}/{target}/attempt-001/weights.pt",
                "Unmatched path",
            )
    return dict(study=manifest["identity"], count=len(entries), sha256=digest(entries))


def outcomes(root, cfg):
    meta = read_manifest(root)
    require(meta["config"] == cfg, "Changed frozen settings")
    maxima = {"id": 0.0, "equal": 0.0, "exact": 0.0}
    n = 0
    for t, s in product(cfg["tasks"], cfg["seeds"]):
        raw = {}
        for model in (SOURCES[0], *RULES):
            key = f"{t}/{s}/{model}"
            d = root / f"trials/{key}/attempt-001"
            rec = read_record(d / "record.json")
            path = d / "predictions.npz"
            require(
                rec["trial"] == digest([meta["identity"], key, rec["data"]])
                and rec["key"] == key
                and rec["status"] == "ok"
                and rec["input_checkpoint"]
                == meta["checkpoints"][f"{t}/{s}/{SOURCES[0]}"]
                and rec["files"][path.name] == file_hash(path)
                and rec["updates"] == rec["tokens"] == rec["labels"] == 0,
                "Changed evaluation",
            )
            with np.load(path, allow_pickle=False) as preds:
                if model == SOURCES[0]:
                    raw = {g: preds[g] for g in ("id", "equal")}
                    continue
                for g in (*raw, "exact") if model == "exact" else raw:
                    a, b = (
                        (preds["longer"], raw["equal"][:, 1::2])
                        if g == "exact"
                        else (preds[g], raw[g])
                    )
                    require(
                        a.shape == b.shape
                        and np.isfinite(a).all()
                        and np.isfinite(b).all(),
                        "Invalid endpoints",
                    )
                    maxima[g] = max(maxima[g], float(np.abs(a - b).max()))
                    n += a.size
    return dict(evaluation=meta["identity"], checked=n, maxima=maxima)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    result = {"source": file_hash(Path(__file__))}
    with installed():
        for k in "ab":
            cfg = load_config(f"configs/fold_{k}.json")
            result[k] = records(Path("../sweeps") / f"blend_{k}", cfg)
            if args.verify:
                result[k].update(outcomes(Path("../sweeps") / f"fold_{k}", cfg))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
