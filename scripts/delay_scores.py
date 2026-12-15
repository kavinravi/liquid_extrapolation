"""Audit the delay study, score the terminal state, and compare memory controls."""

import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from delay import TASK, installed
from harness.storage import open_bank
from scripts.alias_scores import rms
from scripts.compare import effect, holm, write_csv
from scripts.resumed_study import load_resumed
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

DEST = OUT / "delay_scores"
TESTS = [(s + "_fixed", s + "_zero") for s in ("swiglu", "gru", "liquid", "local")] + [
    ("liquid_fixed", "gru_fixed"),
    ("liquid_fixed", "swiglu_fixed"),
    ("token_liquid", "token_gru"),
    ("local_learned", "local_zero"),
    ("local_learned", "linear_learned"),
]


def overlap(dt, edges):
    hi = dt.cumsum(1)[:, :, None]
    lo = hi - dt[:, :, None]
    return np.maximum(0, np.minimum(hi, edges[:, None, 1:]) - np.maximum(lo, edges[:, None, :-1]))


def references(x):
    q = x.shape[1] // 2
    u, b, dt = x.transpose(2, 0, 1)
    u, b = u[:, :q], b[:, q:]
    write, read = dt[:, :q], dt[:, q:]
    if not all((v.sum(1) == 1).all() for v in (write, read)):
        raise ValueError("Expected two unit windows")
    before = 0.5 * write * u
    for bins in (0, 4, 8, 16, 32):
        edges = np.pad(write.cumsum(1), ((0, 0), (1, 0)))
        values = u
        if bins:
            edges = np.linspace(0, 1, bins + 1)[None]
            values = np.einsum("bqr,bq->br", overlap(write, edges), u) * bins
        past = np.einsum("bqr,br->bq", overlap(read, edges), values)
        after = (0.25 * b - 0.5) * past
        yield f"bins{bins}" if bins else "exact", np.concatenate((before, after), axis=1).cumsum(1)
    h = np.zeros(len(x))
    path = []
    for ui, t in zip(u.T, write.T, strict=True):
        h = np.exp2(-t) * (h - ui) + ui
        path.append(h)
    angle = np.pi * ((1 - b) / 2 * read).cumsum(1)
    yield "ode", np.column_stack(path + [h[:, None] * np.exp2(-read.cumsum(1)) * np.cos(angle)])
    yield "zero", np.zeros_like(dt)


def scores(p, y, k):
    if p.shape != y.shape or y.ndim != 2 or not np.isfinite(p).all():
        raise ValueError("Unexpected forecast")
    err = p.astype(float) - y
    terminal = rms(err[:, -1])
    return dict(
        rmse=rms(err),
        terminal=terminal,
        peak=float(abs(err).max()),
        zero=rms(y[:, -1]),
        aligned=rms(err[:, 7::8]) if k == "subdivide" else None,
        relative=terminal * 4 * np.sqrt(y.shape[1] // 2) if k in ("q16", "q32", "q64") else None,
    )


def comparisons(data, seeds):
    if len(seeds) != 12 or len(set(seeds)) != 12:
        raise ValueError("Expected 12 distinct seeds")
    pairs, decisions = [], []
    for model, control in TESTS:
        common = dict(model=model, control=control)
        group = []
        for seed in seeds:
            row = dict(**common, seed=seed, qualified=True)
            for k in ("id", "q16", "q32", "q64", "jitter64"):
                c, t = [data[seed, name, k] for name in (control, model)]
                if c["zero"] != t["zero"]:
                    raise ValueError("Different targets")
                row["qualified"] &= t["id_ok"] and c["id_ok"]
                row["qualified"] &= t["attempt"] == c["attempt"] == 1
                if k == "id":
                    row["qualified"] &= max(c["terminal"], t["terminal"]) < 0.5 * t["zero"]
                row[k] = c["terminal"] - t["terminal"]
                if k == "q64":
                    row.update(baseline=c["terminal"], candidate=t["terminal"])
            group.append(row)
        pairs.extend(group)
        test = dict(
            **common,
            qualified=sum(r["qualified"] for r in group),
            **effect([r["q64"] for r in group]),
        )
        for key in ("baseline", "candidate", "id", "q16", "q32", "jitter64"):
            test[key] = fmean(r[key] for r in group)
        if test["qualified"] < 12:
            test["p"] = 1.0
        decisions.append(test)
    holm(decisions)
    for r in decisions:
        r["passes"] = bool(
            r["qualified"] == 12
            and r["low"] > 0
            and r["p_holm"] < 0.05
            and r["candidate"] <= 0.9 * r["baseline"]
            and min(r["q16"], r["q32"], r["jitter64"]) >= 0
        )
    return decisions, pairs


def analyze():
    meta = json.loads((DEST / "manifest.json").read_text())
    with (DEST / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = {
        (int(r["seed"]), r["model"], r["split"]): dict(
            terminal=float(r["terminal"]),
            zero=float(r["zero"]),
            id_ok=r["id_ok"] == "True",
            attempt=int(r["attempt"]),
        )
        for r in rows
    }
    if (
        len(data) != len(rows)
        or len(data) != 17 * 12 * 8
        or file_hash(DEST / "scores.csv") != meta["files"]["scores.csv"]
    ):
        raise ValueError("Incomplete or altered scores")
    tests, pairs = comparisons(data, meta["seeds"])
    write_csv(DEST / "contrasts.csv", tests)
    write_csv(DEST / "pairs.csv", pairs)
    print(sum(r["passes"] for r in tests), "of", len(tests), "contrasts passed")


@torch.inference_mode()
def run():
    configure()
    root, meta, records, previous = load_resumed("delay")
    view = index(OUT / "delay/report")
    if view["replayed"] != 204 or view["max_abs"] or view["id"] != meta["identity"]:
        raise ValueError("Require a complete study and exact replay")
    dest = root.parent / "delay_scores"
    raw = dest / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    cfg = meta["config"]
    first = next(iter(records.values()))
    inputs = {k: v for k, v in first["data"].items() if k != "train"}
    bank = open_bank(root, inputs)
    rows, params, controls = [], [], []
    paths = {}
    for k, (x, y) in bank.items():
        y = y.numpy()[..., 0].astype(float)
        for rule, p in references(x.numpy().astype(float)):
            if rule == "exact":
                np.testing.assert_array_equal(p, y)
            paths[rule + "_" + k] = p
            controls.append(dict(split=k, model=rule, **scores(p, y, k)))
    np.savez_compressed(raw / "controls.npz", **paths)
    for seed in cfg["seeds"]:
        digest = records[f"{TASK.name}/{seed}/token_gru"]["data"]
        for model in cfg["models"]:
            r = records[f"{TASK.name}/{seed}/{model}"]
            if r["data"] != digest or {k: v for k, v in digest.items() if k != "train"} != inputs:
                raise ValueError("Unmatched banks")
            base = root / "trials" / r["key"] / f"attempt-{r['attempt']:03}"
            w = torch.load(base / "weights.pt", map_location="cpu", weights_only=True)
            shift = float(w["shift"]) if "shift" in w else None
            p, q, s = w["rates"].tolist() if "rates" in w else [None] * 3
            params.append(
                dict(
                    seed=seed,
                    model=model,
                    shift=shift,
                    delay=np.clip(shift, 0.6, 1.4)
                    if shift is not None
                    else (1 if model.endswith("_fixed") else None),
                    alpha=p,
                    beta=q,
                    gamma=s,
                )
            )
            with np.load(base / "predictions.npz") as pred:
                for k, (_, y) in bank.items():
                    row = scores(pred[k][..., 0], y.numpy()[..., 0].astype(float), k)
                    for metric in ("rmse", "terminal"):
                        np.testing.assert_allclose(
                            row[metric], r["metrics"][k][metric], rtol=1e-12, atol=1e-12
                        )
                    rows.append(
                        dict(
                            seed=seed,
                            model=model,
                            split=k,
                            id_ok=r["id_ok"],
                            attempt=r["attempt"],
                            **row,
                        )
                    )
    for name, items in [("scores", rows), ("controls", controls), ("parameters", params)]:
        write_csv(dest / f"{name}.csv", items)
    write_json(
        dest / "manifest.json",
        dict(
            study=meta["identity"],
            interrupted=previous,
            seeds=cfg["seeds"],
            replay=file_hash(OUT / "delay/replay.json"),
            sources={
                str(p.relative_to(ROOT)): file_hash(p)
                for p in [
                    Path(__file__),
                    ROOT / "scripts/resumed_study.py",
                    ROOT / "scripts/alias_scores.py",
                ]
            },
            files={
                str(p.relative_to(dest)): file_hash(p)
                for p in sorted(dest.rglob("*"))
                if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
