"""Known-law estimates and finite-bank ambiguity with a noisy setting."""

import json
from functools import lru_cache
from itertools import combinations
from unittest.mock import patch

import numpy as np

import settings
from conditional import installed, notch, tilt
from harness import TASKS
from harness.storage import require
from keyed import SIZE, commands
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

SPLITS = ("outside", "mild", "joint", "far", "release", "third", "third_mild")


def rms(x):
    return np.mean(np.asarray(x, dtype=float) ** 2) ** 0.5


def enclosing(y):
    """For an obtuse triangle take the longest diameter. For an acute one use the circumcenter."""
    y = np.asarray(y, dtype=float)
    require(y.ndim == 2 and y.shape[0] == 3 and np.isfinite(y).all(), "Expected three targets")
    i, j = max(combinations(range(3), 2), key=lambda pair: rms(y[pair[0]] - y[pair[1]]))
    center = (y[i] + y[j]) / 2
    diameter = rms(y[i] - y[j])
    if rms(y[3 - i - j] - center) > diameter / 2:
        edges = y[1:] - y[0]
        gram = edges @ edges.T
        center = y[0] + np.linalg.solve(gram, np.diag(gram) / 2) @ edges
    return center, max(rms(v - center) for v in y)


@lru_cache(None)
def nodes(n):
    return np.polynomial.legendre.leggauss(n)


def posterior(w, n):
    """Retain the same sign and truncate the Gaussian at 12 SD for these well-separated bands."""
    x, weights = nodes(n)
    w = np.asarray(w, dtype=float)[:, None]
    d = settings.NOISE
    lo, hi = np.maximum(-12, (0.68 - abs(w)) / d), np.minimum(12, (0.95 - abs(w)) / d)
    require(np.all((lo <= 6) & (hi >= -6)), "Reading too far from supported interval")
    z = lo + (x + 1) * (hi - lo) / 2
    p = weights * np.exp(-0.5 * z**2)
    return np.sign(w) * (abs(w) + d * z), p / p.sum(1, keepdims=True)


def terminal(x, c, law):
    """Vectorize over quadrature nodes, using a separate complex state per setting."""
    z = np.zeros_like(c, dtype=complex)
    for j in range(SIZE, x.shape[1]):
        u, h = x[:, j, [SIZE + 1, -1]].astype(float).T
        v = z - u[:, None]
        z = u[:, None] + v * np.exp(1j * h[:, None] * settings.rate(abs(v) ** 2, c, law))
    return z.real


def forecast(x, law, n):
    w = commands(x)[:, -1, 0].astype(float)
    c, p = posterior(w, n)
    values = terminal(x, c, law)
    mean = (values * p).sum(1)
    var = (p * (values - mean[:, None]) ** 2).sum(1)
    return mean, var, terminal(x, w[:, None], law)[:, 0]


def score(task, seed, bank):
    name = task.split("_")[-1]
    data, rows = {}, []
    with patch.object(settings, "rate", {"notch": notch, "tilt": tilt}.get(name, settings.rate)):
        for split in SPLITS:
            x, y = (v.numpy() for v in bank[split])
            target = y[:, -1, 0].astype(float)
            mean, var, raw = forecast(x, name, 96)
            row = dict(
                task=task,
                seed=seed,
                split=split,
                realized=rms(mean - target),
                conditional=np.sqrt(var.mean()),
                plugin=rms(raw - target),
                zero=rms(target),
            )
            m, v, _ = forecast(x, name, 64)
            row["check"] = max(abs(m - mean).max(), abs(v - var).max())
            require(row["check"] < 1e-9, "Inconsistent integration")
            if "opposite" in bank and split == "joint":
                worlds = np.stack(
                    [bank[s][1].numpy()[:, -1, 0] for s in ("joint", "neutral", "opposite")]
                )
                center, row["radius"] = enclosing(worlds)
                row["pair"] = rms(worlds[0].astype(float) - worlds[-1]) / 2
                data.update(center=center, worlds=worlds)
            data[split] = np.stack((target, mean, var, raw, m, v))
            rows.append(row)
    return data, rows


def run():
    cfgfile = "configs/conditional_replication.json"
    cfg = json.loads((ROOT / cfgfile).read_text())
    require(cfg["case_seed"] is None, "Require independent cases")
    local = ROOT / "results/local/conditional_reference/raw"
    dest = OUT / "conditional_reference"
    local.mkdir(parents=True)
    rows, files = [], {}
    for task in cfg["tasks"]:
        for seed in cfg["seeds"]:
            bank = TASKS[task].batches(seed, cfg["eval_size"])
            data, table = score(task, seed, bank)
            rows.extend(table)
            target = local / f"{task}-{seed}.npz"
            with target.open("xb") as f:
                np.savez_compressed(f, **data)
            files["raw/" + target.name] = file_hash(target)
        print(task, len(rows), max(r["check"] for r in rows), flush=True)
    require(len(rows) == 672 and len(files) == 96, "Incomplete reference grid")
    dest.mkdir()
    write_csv(dest / "scores.csv", rows)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    sources = (
        cfgfile,
        "notes/conditional_checks.md",
        "conditional/__init__.py",
        "settings/__init__.py",
        "keyed/__init__.py",
    )
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(ROOT / "scripts/conditional_reference.py"),
            sources={k: file_hash(ROOT / k) for k in sources},
            files=files,
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
