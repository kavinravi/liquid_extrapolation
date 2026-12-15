"""Evaluate continuations of the very same fixed-grid recurrence."""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from extension.paths import subdivide
from fractional import Fractional, RULES, installed
from harness import build_model
from harness.storage import open_bank
from scripts.alias_scores import rms
from scripts.compare import write_csv
from scripts.resumed_study import load_resumed
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"], r["model"], r["rule"], r["split"]].append(r)
    out = []
    for (task, model, rule, split), g in groups.items():
        valid = sum(r["rmse"] is not None for r in g)
        out.append(
            dict(
                task=task,
                model=model,
                rule=rule,
                split=split,
                n=len(g),
                valid=valid,
                qualified=sum(r["qualified"] for r in g),
                rmse=np.mean([r["rmse"] for r in g]) if valid == len(g) else None,
                worst=max(r["rmse"] for r in g) if valid == len(g) else None,
                max_id_change=max(r["id_change"] for r in g),
            )
        )
    return out


def examine(net, bank, original, size, native):
    def forward(x):
        return torch.cat([net(a) for a in x.split(size)]).numpy()

    cell = net.cell
    repeated = forward(subdivide(bank["double"][0], 2))
    yield "native", original, repeated, None
    for rule in RULES:
        net.cell = Fractional(cell, rule).eval()
        start = time.perf_counter()
        pred = {k: forward(x) for k, (x, _) in bank.items()}
        elapsed = time.perf_counter() - start
        if rule != "halves":
            np.testing.assert_array_equal(pred["id"], original["id"])
        if rule == native:
            for k in bank:
                np.testing.assert_array_equal(pred[k], original[k])
        yield rule, pred, repeated, elapsed
    net.cell = cell


@torch.inference_mode()
def run(name):
    configure()
    root, meta, records, previous = load_resumed(name)
    cfg = meta["config"]
    out = root.parent / (name + "_scores")
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in cfg["seeds"]:
        for task in cfg["tasks"]:
            prefix = f"{task}/{seed}"
            data = records[prefix + "/gru"]["data"]
            bank = open_bank(root, {k: v for k, v in data.items() if k != "train"})
            for model, spec in cfg["models"].items():
                rec = records[prefix + "/" + model]
                fit = root / "trials" / rec["key"] / f"attempt-{rec['attempt']:03}"
                with np.load(fit / "predictions.npz") as p:
                    original = {k: p[k] for k in bank}
                save = {}
                if model in ("swiglu", "damped"):
                    runs = [("native", original, None, None)]
                else:
                    net = build_model(task, spec, cfg["training"]["width"]).eval()
                    net.load_state_dict(
                        torch.load(fit / "weights.pt", map_location="cpu", weights_only=True)
                    )
                    native = "fixed" if model.endswith("gru") else "power"
                    runs = examine(net, bank, original, cfg["eval_batch"], native)
                for rule, pred, repeated, elapsed in runs:
                    id_change = float(np.abs(pred["id"] - original["id"]).max())
                    ok = bool(
                        rec["id_ok"]
                        and rms(pred["id"].astype(float) - bank["id"][1].numpy())
                        < 0.5 * rms(bank["id"][1].double().numpy())
                    )
                    if rule != "native":
                        save.update({rule + "_" + k: v for k, v in pred.items()})
                    if repeated is not None:
                        save["repeated"] = repeated
                    for k, v in pred.items():
                        y = bank[k][1].double().numpy()
                        err = v - y
                        finite = bool(np.isfinite(err).all())
                        diff = (
                            rms(v.astype(float) - repeated[:, 1::2])
                            if k == "double" and repeated is not None and finite
                            else None
                        )
                        rows.append(
                            dict(
                                task=task,
                                seed=seed,
                                model=model,
                                rule=rule,
                                split=k,
                                qualified=ok,
                                finite=finite,
                                rmse=rms(err) if finite else None,
                                terminal=rms(err[:, -1]) if finite else None,
                                peak=float(np.max(np.abs(v))) if finite else None,
                                id_change=id_change,
                                double_diff=diff,
                                full_eval_s=elapsed if k == "id" else None,
                            )
                        )
                if save:
                    np.savez_compressed(raw / f"{task}-{seed}-{model}.npz", **save)
            print(seed, task, flush=True)
    write_csv(out / "scores.csv", rows)
    write_csv(out / "summary.csv", summarize(rows))
    sources = [Path(__file__), ROOT / "scripts/resumed_study.py", ROOT / "scripts/alias_scores.py"]
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            interrupted=previous,
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["fractional_pilot", "fractional_replication"])
    with installed():
        run(parser.parse_args().study)
