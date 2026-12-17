"""ML2 verification of trained real-valued peak models and rate interventions."""

import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from harness import TASKS, build_model
from harness.plan import digest, source_hashes
from harness.storage import history, read_manifest, require
from latching import installed
from latching.cells import Direct
from latching.data import TESTS, ideal, rms, system
from scripts.peak_intervals import RULES, GUARD, enclose, grid
from scripts.peak_reach import finite
from study.run import configure, file_hash, put_data

NAME = "peak_pilot"
VARIANTS = (
    "adaptive",
    "input",
    "positive",
    "frozen",
    "timeblind",
    "viscous",
    "instant",
)
ARMS = [
    f"{style}{n}_{rule}"
    for style, n in (
        ("cell", 1),
        ("cell", 4),
        ("cell", 8),
        ("direct", 1),
        ("direct", 8),
    )
    for rule in RULES
]


def sources():
    return {
        f: file_hash(Path(f"scripts/{f}.py"))
        for f in (
            "peak_export",
            "peak_intervals",
            "peak_reach",
            "simplex_certificate",
            "excitation",
        )
    }


def last(model, mem, x):
    # Different query perturbations share the same memory. Only the last five attention tokens matter.
    clean = x.chunk(3)[0]
    z = mem(clean)[:, -GUARD:].repeat(3, 1, 1)
    with patch.object(mem, "forward", return_value=z):
        return model(x[:, -GUARD:])[:, -1, 0].numpy().copy()


@torch.inference_mode()
def evaluate(model, bank, alphabets, basis, expected):
    mem = model.memory if isinstance(model, Direct) else model.last.sub.memory
    n = mem.direction.out_features
    panels = np.zeros((2, 9, 79), dtype=np.int64)
    estimates = {}
    for i, (k, abc) in enumerate(alphabets.items()):
        panel = enclose(model, basis, abc)
        panels[i, :, : panel.shape[1]] = panel
        estimates[k] = finite(panel, n, k)
    model.double()
    x = {k: v[0].double() for k, v in bank.items() if k != "train"}
    changes = {}
    traces = {}
    drift = 0.0
    rules = VARIANTS if mem.rule == "adaptive" else (mem.rule,)
    for rule in rules:
        with patch.object(mem, "rule", rule):
            stats = {}
            for k, v in x.items():
                if k in TESTS:
                    y = last(model, mem, v)
                    e = np.abs(y.reshape(3, -1) - ideal(TESTS[k]))
                    stats[k] = float(e.max())
                    stats[k + "_clean"] = float(e[0].max())
                else:
                    y = model(v).numpy()
                    stats[k] = rms(y - bank[k][1].numpy())
                if rule == rules[0]:
                    drift = max(drift, float(np.abs(expected[k] - y).max()))
                    if k in TESTS:
                        require(
                            stats[k] <= float(estimates[k]) + 1e-10,
                            "Unenclosed reference",
                        )
                else:
                    traces[rule + "_" + k] = y
            changes[rule] = stats
    require(drift < 2e-4, "GPU drift exceeds threshold")
    return panels, changes, traces, drift


def extract(path, out, save):
    meta = read_manifest(path)
    cfg = meta["config"]
    require(source_hashes(cfg) == meta["sources"], "Source revision changed")
    fit = cfg["training"]
    rows, values, times = [], [], []
    cache = out.with_name(out.name + "_traces")
    if save:
        cache.mkdir()
    for task, seed in product(cfg["tasks"], cfg["seeds"]):
        start = perf_counter()
        t = TASKS[task]
        basis = system(seed)[0]
        alphabets = {k: grid(basis, k) for k in TESTS}
        bank = t.batches(
            seed,
            cfg["eval_size"],
            fit["batch_size"] * fit["steps"],
            case_seed=cfg["case_seed"],
        )
        with TemporaryDirectory(dir=out) as tmp:
            data = put_data(Path(tmp), bank)
        for name in ARMS:
            key = f"{task}/{seed}/{name}"
            d = path / "trials" / key
            (r,) = history(d, meta, key, data, bank)
            require(r["status"] == "ok", "No successful fit")
            folder = d / "attempt-001"
            model = build_model(t, cfg["models"][name], fit["width"]).eval()
            model.load_state_dict(
                torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
            )
            with np.load(folder / "predictions.npz", allow_pickle=False) as f:
                expected = {
                    k: f[k][:, -1, 0] if k in TESTS else f[k]
                    for k in bank
                    if k != "train"
                }
            panel, changes, traces, drift = evaluate(
                model, bank, alphabets, basis, expected
            )
            raw = None
            if traces:
                p = cache / (r["trial"] + ".npz")
                if save:
                    with p.open("xb") as fp:
                        np.savez_compressed(fp, **traces)
                with np.load(p, allow_pickle=False) as fp:
                    require(set(fp.files) == set(traces), "Missing traces")
                    for k, v in traces.items():
                        np.testing.assert_array_equal(fp[k], v, strict=True)
                raw = file_hash(p)
            rows.append(
                dict(key=key, trial=r["trial"], drift=drift, scores=changes, trace=raw)
            )
            values.append(panel)
        elapsed = perf_counter() - start
        print(task, seed, len(rows), round(elapsed, 3), flush=True)
        times.append(elapsed)
    panel = np.stack(values)
    file = out / (NAME + ".npy")
    if save:
        with file.open("xb") as f:
            np.save(f, panel, allow_pickle=False)
    np.testing.assert_array_equal(np.load(file, allow_pickle=False), panel, strict=True)
    info = dict(
        study=meta["identity"],
        code=sources(),
        file=file_hash(file),
        rows=rows,
        keys=digest(rows),
    )
    receipt = file.with_suffix(".json")
    if save:
        with receipt.open("x") as f:
            json.dump(info | dict(seconds=times), f, allow_nan=False)
    saved = json.loads(receipt.read_text())
    watched = saved.pop("seconds")
    require(
        len(watched) == len(times) and min(watched) > 0 and info == saved,
        "Changed proof data",
    )
    print(panel.shape, file_hash(receipt))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--record", action="store_true")
    args = a.parse_args()
    if args.record:
        args.out.mkdir()
    configure()
    with installed():
        extract(args.root / NAME, args.out, args.record)
