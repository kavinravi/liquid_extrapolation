"""Compare signed maps across systems, retaining the underlying paired free trajectories."""

import argparse
from pathlib import Path

import numpy as np
import torch

from deformations import installed, law
from harness import build_model
from harness.storage import open_bank
from scripts.alias_scores import geometry
from scripts.compare import effect, holm, write_csv
from scripts.resumed_study import load_resumed
from scripts.time_input import apply, evaluate, fit_steps, probe
from scripts.transport_scores import path
from src.evaluate import rollout
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

TICKS = {"inside": 32, "near": 36, "half": 48, "double": 64, "combined": 48}
CONDITIONS = ("id", "drive", *TICKS)
BASELINES = ("linear", "linear_shear", "global", "least_squares", "liquid_map", "floor")


def view(key, branch):
    return key if key in ("id", "drive", "combined") else key + "_" + branch


def project(bank, ref, net):
    x, y = bank["train"]
    w, labels = (fit_steps(x, y), y) if net is None else probe(net, x[:2048])
    stats, extra, curves = evaluate(bank, ref, w, labels)
    if net is None:
        del extra["labels"]  # Already present in the original training bank.
    curves["id"] = extra["free"]
    curves["drive"] = rollout(lambda z: apply(w, z), bank["drive"][0].double(), 2).numpy()
    for key in ("inside", "combined"):
        curves[key] = path(w, bank[view(key, "low")][0], TICKS[key], "balanced")
    return stats, extra, curves


def collect(root, cfg, task, seed, records, raw):
    prefix = f"{task}/{seed}"
    base = records[prefix + "/linear"]
    bank = open_bank(root, base["data"])
    ref = base["references"]["id"]["persistence"]
    branch = task.split("_")[1]
    result = {}
    diag = []

    def projection(name, net, eligible):
        stats, extra, curves = project(bank, ref, net)
        np.savez_compressed(raw / f"{task}-{seed}-{name}.npz", **(extra | curves))
        result[name] = (stats["id_ok"] and eligible, curves)
        diag.append(dict(task=task, seed=seed, model=name, source_ok=eligible, **stats))

    projection("least_squares", None, True)
    for name, spec in cfg["models"].items():
        rec = records[prefix + "/" + name]
        folder = root / "trials" / rec["key"] / f"attempt-{rec['attempt']:03}"
        with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
            curves = {k: saved[view(k, branch) + "_path"] for k in CONDITIONS}
            for k in ("inside", "near", "half", "double"):
                if not np.array_equal(saved[k + "_low_path"], saved[k + "_high_path"]):
                    raise ValueError("A rollout changed across identical test commands")
        result[name] = (rec["id_ok"], curves)
        net = build_model(task, spec, cfg["training"]["width"]).eval()
        net.load_state_dict(
            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        )
        if name in ("swiglu", "liquid"):
            projection(name + "_map", net, rec["id_ok"])
        elif hasattr(net, "matrices"):
            other = curves.copy()
            for key, k in TICKS.items():
                x = bank[view(key, branch)][0]
                other[key] = path(net.matrices(), x, k, "forward", net)
                if key == "double":
                    np.testing.assert_allclose(curves[key], other[key], atol=1e-5, rtol=1e-4)
            np.savez_compressed(raw / f"{task}-{seed}-{name}-forward.npz", **other)
            result[name + "_forward"] = (rec["id_ok"], other)
    return bank, result, diag


def contrasts(rows, seeds):
    if len(seeds) != 12:
        raise ValueError("Expected twelve systems")
    table = {(r["kind"], r["model"], r["shift"], r["seed"]): r for r in rows}
    if len(table) != len(rows):
        raise ValueError("Duplicate system score")
    tests, pairs = [], []
    for kind in ("sensor", "twist"):
        for model in BASELINES:
            vals = []
            for seed in seeds:
                pair = dict(kind=kind, baseline=model, seed=seed, qualified=True)
                for shift in ("near", "half"):
                    a = table[kind, "warp", shift, seed]
                    b = a if model == "floor" else table[kind, model, shift, seed]
                    control = b["floor" if model == "floor" else "joint"]
                    pair["qualified"] &= bool(a["qualified"] and b["qualified"])
                    pair[shift] = (
                        None if a["joint"] is None or control is None else control - a["joint"]
                    )
                    if shift == "half":
                        pair.update(candidate=a["joint"], control=control)
                vals.append(pair)
            pairs.extend(vals)
            ok = all(r["near"] is not None and r["half"] is not None for r in vals)
            test = dict(
                kind=kind, baseline=model, qualified=sum(r["qualified"] for r in vals), complete=ok
            )
            if ok:
                test.update(effect([r["half"] for r in vals]))
                for k in ("near", "candidate", "control"):
                    test[k] = np.mean([r[k] for r in vals])
            else:
                test["p"] = 1.0
            tests.append(test)
    holm(tests)
    for r in tests:
        r["passes"] = bool(
            r["complete"]
            and r["qualified"] == 12
            and r["p_holm"] < 0.05
            and r["low"] > 0
            and r["benefit"] >= 0.1 * r["control"]
            and r["near"] >= 0
        )
    return tests, pairs


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["kind"], r["model"], r["shift"]), []).append(r)
    result = []
    for (kind, model, key), records in groups.items():
        n = len(records)
        ok = sum(r["joint"] is not None for r in records)
        numbers = {
            k: np.mean([r[k] for r in records]) if ok == n else None
            for k in ("low", "high", "joint", "floor")
        }
        result.append(
            dict(
                kind=kind,
                model=model,
                shift=key,
                n=n,
                complete=ok,
                qualified=sum(r["qualified"] for r in records),
                **numbers,
            )
        )
    return result


@torch.inference_mode()
def run(name):
    configure()
    root, meta, fits, previous = load_resumed(name)
    cfg = meta["config"]
    out = root.parent / (name + "_scores")
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows, details = [], []
    for seed in cfg["seeds"]:
        for kind in ("plain", "sensor", "twist"):
            a, low, low_stats = collect(root, cfg, kind + "_low", seed, fits, raw)
            b, high, high_stats = collect(root, cfg, kind + "_high", seed, fits, raw)
            details.extend(low_stats + high_stats)
            for key in CONDITIONS:
                x, y = a[view(key, "low")]
                z, t = b[view(key, "high")]
                if not torch.equal(x[..., 2:], z[..., 2:]) or (
                    (key in ("inside", "double")) != torch.equal(y, t)
                ):
                    raise ValueError("Unpaired commands or unexpected equality")
                for m, (ok, p) in low.items():
                    qualified, q = high[m]
                    if np.isfinite(p[key]).all() and np.isfinite(q[key]).all():
                        scores = geometry(y.numpy(), t.numpy(), p[key], q[key])
                    else:
                        scores = dict(low=None, high=None, joint=None, floor=None)
                    rows.append(
                        dict(
                            kind=kind,
                            seed=seed,
                            model=m,
                            shift=key,
                            qualified=ok and qualified,
                            **scores,
                        )
                    )
            print(seed, kind, flush=True)
    if name == "coordinates":
        tests, pairs = contrasts(rows, cfg["seeds"])
        write_csv(out / "contrasts.csv", tests)
        write_csv(out / "pairs.csv", pairs)
    write_csv(out / "scores.csv", rows)
    write_csv(out / "summary.csv", summarize(rows))
    write_csv(out / "projections.csv", details)
    write_json(
        out / "laws.json",
        {str(s): {k: v.tolist() for k, v in law(s).items()} for s in cfg["seeds"]},
    )
    files = {str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()}
    names = (
        Path(__file__),
        ROOT / "scripts/time_input.py",
        ROOT / "scripts/transport_scores.py",
        ROOT / "scripts/alias_scores.py",
        ROOT / "scripts/resumed_study.py",
        ROOT / "transport/__init__.py",
    )
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            interrupted=previous,
            files=files,
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in names},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=("deformation_pilot", "coordinates"))
    with installed():
        run(parser.parse_args().study)
