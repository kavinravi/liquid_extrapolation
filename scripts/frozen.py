"""Apply one frozen commissioning network at a time to an independent experiment."""

import csv
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import torch

from commission import installed
from harness import TASKS
from harness.plan import digest, source_hashes
from harness.runner import initialize
from harness.storage import read_manifest, read_record, require
from scripts.commission_controls import BLOCKS
from scripts.compare import write_csv
from scripts.tank_maps import RANDOM, eligible
from src.pilot import ROOT
from study.run import configure, file_hash

TASK = "commission_test"


def methods(models):
    return eligible(models) + ["init_" + k for k in RANDOM]


def verified(out, module, study, sources):
    """Check the compact transfer against the original study before using any score."""
    src = out / study
    name = f"{module}_{study[-1]}"
    receipt = json.loads((out / f"{name}_receipt.json").read_text())
    table = out / f"{name}_scores.csv"
    plan = json.loads((src / "plan.json").read_text())
    cfg = plan["config"]
    expected = {(s, m) for s in BLOCKS[study] for m in methods(cfg["models"])}
    expected.add((0, "reference"))
    require(
        receipt["study"] == plan["identity"]
        and receipt["scores"] == file_hash(table)
        and list(BLOCKS[study]) == cfg["seeds"]
        and cfg["tasks"] == [TASK]
        and receipt["sources"]
        == {
            k + ".py": file_hash(ROOT / "scripts" / (k + ".py"))
            for k in ("frozen", *sources)
        },
        "Changed frozen experiment",
    )
    with (src / "report/trials.csv").open() as stream:
        fits = {
            (int(r["seed"]), r["model"]): r
            for r in csv.DictReader(stream)
            if r["task"] == TASK
        }
    found = {}
    for r in receipt["runs"]:
        key = s, model = r["seed"], r["model"]
        require(
            key in expected
            and key not in found
            and re.fullmatch("[0-9a-f]{64}", r["sha256"])
            and math.isfinite(r["seconds"])
            and r["seconds"] > 0,
            "Invalid replay ledger",
        )
        if s:
            fit = fits[s, model.removeprefix("init_")]
            require(
                fit["status"] == "ok"
                and fit["attempt"] == "1"
                and fit["trial"] == r["trial"]
                and fit["study_id"] == plan["identity"]
                and int(fit["id_ok"] == "True") == r["passed"]
                and re.fullmatch("[0-9a-f]{64}", r["weights"]),
                "Changed training record",
            )
        else:
            require(
                r["passed"] == 1 and not r["weights"] and not r["trial"],
                "Unexpected reference",
            )
        found[key] = r
    require(expected == set(found), "Missing frozen runs")
    with table.open() as stream:
        for row in csv.DictReader(stream):
            ref = found[int(row["seed"]), row["model"]]
            require(
                all(row[k] == str(ref[k]) for k in ("passed", "weights", "trial")),
                "Unmatched scores",
            )
            yield row


def encoders(root, meta):
    cfg = meta["config"]
    methods = eligible(cfg["models"])
    require(
        root.name in BLOCKS
        and list(BLOCKS[root.name]) == cfg["seeds"]
        and cfg["tasks"] == [TASK]
        and cfg["training"]["width"] == 48
        and len(methods) == 27
        and set(RANDOM) <= set(methods)
        and meta["sources"] == source_hashes(cfg),
        "Changed source cohort",
    )
    for seed in cfg["seeds"]:
        for model in methods:
            key = f"{TASK}/{seed}/{model}"
            trial = root / "trials" / key / "attempt-001"
            r = read_record(trial / "record.json")
            weights = trial / "weights.pt"
            require(
                r["trial"] == digest([meta["identity"], key, r["data"]])
                and r["key"] == key
                and r["status"] == "ok"
                and r["attempt"] == 1
                and r["files"]["weights.pt"] == file_hash(weights),
                "Unexpected checkpoint",
            )
            net = (
                initialize(TASKS[TASK], cfg["models"][model], 48, seed, "cpu")
                .eval()
                .double()
            )
            info = dict(
                seed=seed,
                model=model,
                passed=int(r["id_ok"]),
                trial=r["trial"],
                weights=r["files"]["weights.pt"],
            )
            if model in RANDOM:
                yield info | {"model": "init_" + model}, net
            net.load_state_dict(
                torch.load(weights, weights_only=True, map_location="cpu"), strict=True
            )
            yield info, net


def save(path, arrays, record):
    if record:
        with path.open("xb") as stream:
            np.savez(stream, **arrays)
    else:
        with np.load(path, allow_pickle=False) as original:
            require(set(original) == set(arrays), "Changed arrays")
            for k, v in arrays.items():
                np.testing.assert_array_equal(original[k], v, strict=True)


@torch.inference_mode()
def run(root, out, record, sources, evaluate):
    configure()
    meta = read_manifest(root)
    scores, ledger = [], []
    raw = out / "raw"
    if record:
        out.mkdir()
        raw.mkdir()

    def apply(info, net):
        start = time.perf_counter()
        rows, arrays = evaluate(info["seed"], net)
        elapsed = time.perf_counter() - start
        scores.extend(info | row for row in rows)
        path = raw / f"{info['seed']}_{info['model']}.npz"
        save(path, arrays, record)
        ledger.append(info | {"sha256": file_hash(path), "seconds": elapsed})

    apply(dict(seed=0, model="reference", passed=1, trial="", weights=""), None)
    with installed():
        for i, (info, net) in enumerate(encoders(root, meta), 1):
            apply(info, net)
            if i % 32 == 0:
                print(
                    root.name, i, time.strftime("%H:%M:%S", time.gmtime()), flush=True
                )

    table = out / "scores.csv"
    receipt = out / "receipt.json"
    if record:
        write_csv(table, scores)
    with table.open() as stream:
        fields = dict.fromkeys(k for r in scores for k in r)
        require(
            list(csv.DictReader(stream))
            == [{k: str(r.get(k, "")) for k in fields} for r in scores],
            "Different scores",
        )
    check = dict(
        study=meta["identity"],
        sources={p.name: file_hash(p) for p in [Path(__file__), *sources]},
        torch=str(torch.__version__),
        numpy=np.__version__,
        scores=file_hash(table),
        runs=ledger,
    )
    if record:
        with receipt.open("x") as stream:
            json.dump(check, stream, indent=2)
            stream.write("\n")
    original = json.loads(receipt.read_text())
    for entry, prev in zip(ledger, original["runs"], strict=True):
        require(prev["seconds"] > 0, "Missing timing")
        entry["seconds"] = prev["seconds"]
    require(original == check and len(ledger) == 513, "Different frozen runs")
    print(root.name, len(scores), file_hash(table), file_hash(receipt), flush=True)
