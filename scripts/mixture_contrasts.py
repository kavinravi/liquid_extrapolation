"""Worst RMSE and uniform MSE improvements on signed mixtures of measured signals."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import helmert

from differentials import GRIDS, META, installed
from harness import TASKS
from harness.plan import digest
from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.gap_contrasts import BLOCKS, CLASSICAL, references
from scripts.gap_controls import predict
from scripts.mixture_export import N, TASK, gram, grouping
from scripts.orbit_contrasts import statistics
from scripts.sweep_audit import LOCAL, OUT, file_hash, load, sources, study

K = ("all", "balanced", "pairs", "mean", "sphere")
SEEDS = [s for v in BLOCKS.values() for s in v]
SCORES = OUT / "mixture_scores.csv"
FOLDER = OUT / "private/mixture_export"


def panels():
    trials = {}
    for name, seeds in BLOCKS.items():
        folder = OUT / name
        cfg = load(folder / "plan.json")["config"]
        meta = study(folder)
        require(
            cfg["tasks"] == [TASK]
            and cfg["seeds"] == list(seeds)
            and meta["attempts"] == meta["complete"] == meta["replayed"] == 384
            and meta["max_abs"] == 0,
            "Incomplete study",
        )
        for (t, m, s), r in rows(folder / "report/trials.csv"):
            if m.startswith(("project_", "ridge_")):
                require(
                    t == TASK
                    and s in seeds
                    and r["status"] == "ok"
                    and r["study_id"] == meta["id"]
                    and (m, s) not in trials,
                    "Wrong trial",
                )
                trials[m, s] = r
    models = [m for m in cfg["models"] if m.startswith(("project_", "ridge_"))]
    require(len(models) == 18 and len(trials) == 432, "Missing model")
    return {
        m: np.array([trials[m, s]["id_ok"] == "True" for s in SEEDS]) for m in models
    }, trials


def matrices(models, trials):
    cohorts = []
    for name, seeds in BLOCKS.items():
        f = FOLDER / (name + ".npy")
        receipt = load(f.with_suffix(".json"))
        ids = {f"{TASK}/{s}/{m}": trials[m, s]["trial"] for m in models for s in seeds}
        require(
            receipt
            == dict(
                models=list(models),
                trials=digest(ids),
                study=load(OUT / name / "plan.json")["identity"],
                file=file_hash(f),
                source=file_hash(Path(__file__).with_name("mixture_export.py")),
            ),
            "Wrong export",
        )
        a = np.load(f, allow_pickle=False)
        require(
            a.shape == (216, 3, N, N) and a.dtype == np.float64, "Wrong second moments"
        )
        cohorts.append(a.reshape(len(seeds), len(models), 3, N, N))
    return np.concatenate(cohorts).transpose(2, 1, 0, 3, 4)


def controls(k, bank):
    x, y = bank[k]
    group = grouping(k, x)
    with np.load(LOCAL / f"gap_controls_test/{k}.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["truth_" + k], y.numpy(), strict=True)
        opposite = x.clone()
        opposite[:, 0, 2:META:4].neg_()
        weights = {
            m: data[m]
            for m in data
            if m == "shared" or m.startswith("bilinear_") and data[m].ndim == 1
        }
        reverse = predict(opposite, weights)["refit"]
        out = {}
        for m in CLASSICAL if k == "rapid" else CLASSICAL[:-1]:
            key = "local_0.1" if m == "linear" else m
            p, q = data[f"{key}_{k}"], data[f"{key}_gap_{k}"]
            if m == "refit":
                p = (p - reverse) / 2
                odd = (q[::2] - q[1::2]) / 2
                q = np.stack((odd, -odd), 1).reshape(q.shape)
            out[m] = gram(p, q, y.numpy(), group)
        return out


def basis(t):
    require(
        t.shape == (N, N) and np.allclose(t, t.T, atol=1e-10, rtol=1e-13),
        "Nonsymmetric target",
    )
    w = np.linalg.eigvalsh(t)
    require(w[0] > 1e-10 * w[-1] and w[-1] > 0, "Singular target")
    for a in (np.eye(N), helmert(N).T):
        yield a @ np.linalg.inv(np.linalg.cholesky(a.T @ t @ a).T)


def extreme(d, t, b):
    """Check the extremal quotients directly in the original measurement space."""
    w, v = np.linalg.eigh(b.T @ d @ b)
    v = b @ v[..., [0, -1]]
    v = v / np.linalg.norm(v, axis=-2, keepdims=True)

    def value(q):
        return (v * (q @ v)).sum(-2)

    scores = w[..., [0, -1]]
    np.testing.assert_allclose(value(d) / value(t), scores, atol=1e-9, rtol=1e-9)
    if b.shape[1] < N:
        require(np.max(abs(v.sum(-2))) < 1e-9, "Unbalanced weights")
    return scores, v


def produce(grid, maps, output):
    t = maps["persist"]
    spaces = list(basis(t))
    i, j = np.triu_indices(N, 1)

    def pair(e):
        return e[..., i, i] + e[..., j, j] - 2 * e[..., i, j]

    def trace(e):
        return np.trace(e, axis1=-2, axis2=-1)

    def add(a, b, k, z, v=None):
        if v is not None:
            output[f"{grid}.{a}.{b}.{k}"] = v
        z = np.broadcast_to(z, (len(SEEDS),))
        return dict(
            grid=grid,
            model=a,
            control=b,
            metric=k,
            **{str(s): float(y) for s, y in zip(SEEDS, z, strict=True)},
        )

    for a, e in maps.items():
        require(
            np.isfinite(e).all()
            and np.allclose(e, e.swapaxes(-1, -2), atol=1e-10, rtol=1e-13),
            "Bad second moments",
        )
        vals = []
        for b in spaces:
            w, v = extreme(e, t, b)
            require(w[..., 0].min() > -1e-9, "Negative error matrix")
            vals.append(w[..., 1])
            output[f"{grid}.{a}.{K[len(vals) - 1]}"] = v[..., 1]
        vals.extend(
            [
                (pair(e) / pair(t)).max(-1),
                e.sum((-2, -1)) / t.sum(),
                trace(e) / trace(t),
            ]
        )
        for k, z in zip(K, vals, strict=True):
            yield add(a, "", k, np.sqrt(z))
    for a, b in combinations(maps, 2):
        for k, q in zip(K[:2], spaces, strict=True):
            w, v = extreme(maps[b] - maps[a], t, q)
            yield add(a, b, k + "_margin", w[..., 0], v[..., 0])
            yield add(b, a, k + "_margin", -w[..., 1], v[..., 1])


def record(ok, trials):
    sources(load(OUT / "gap_references.json")["private"])
    references()
    saved = matrices(ok, trials)
    with installed():
        bank = TASKS[TASK].batches(0, 20760)
    scores = []
    directions = {}
    for k, maps in zip(GRIDS, saved, strict=True):
        values = dict(zip(ok, maps, strict=True)) | controls(k, bank)
        scores.extend(produce(k, values, directions))
    return scores, directions


def decide(r):
    b = r["benefit"]
    if r["p_holm"] > 0.05 or abs(b) < 0.05:
        return 0
    if r["metric"] in K and abs(b) < 0.1 * max(r["target"], r["reference"]):
        return 0
    if r["wins"] > r["n"] / 2 and r["low"] > 0:
        return 1
    if r["n"] - r["wins"] - r["ties"] > r["n"] / 2 and r["high"] < 0:
        return -1
    return 0


def summarize(data, ok):
    obs = {
        (r["grid"], r["model"], r["control"], r["metric"]): np.array(
            [float(r[str(s)]) for s in SEEDS]
        )
        for r in data
    }
    require(
        len(data) == len(obs) == 5 * 64 + 4 * 651, "Unexpected number of measurements"
    )
    means, tests = [], []
    for g in GRIDS:
        methods = tuple(ok) + (CLASSICAL if g == "rapid" else CLASSICAL[:-1])

        def scores(m):
            return np.stack([obs[g, m, "", k] for k in K])

        def eligible(a):
            return ok.get(a, np.ones(len(SEEDS), dtype=bool))

        for a in methods:
            values = scores(a)
            require(
                np.isfinite(values).all()
                and values.min() >= 0
                and (values[0] >= values[1:].max(0) - 1e-8).all()
                and (values[1] >= values[2] - 1e-8).all(),
                "Impossible risks",
            )
            if a in CLASSICAL:
                require((values == values[:, :1]).all(), "Unstable control")
            if a == "persist":
                np.testing.assert_allclose(values, 1, atol=1e-10, rtol=1e-10)
            means.append(
                dict(
                    grid=g,
                    model=a,
                    passed=int(eligible(a).sum()) if a in ok else "",
                    **dict(zip(K, values.mean(1), strict=True)),
                )
            )
        for a, b in combinations(methods, 2):
            n = int((eligible(a) & eligible(b)).sum()) if a in ok or b in ok else 0
            for k, x, y in zip(K, scores(a), scores(b), strict=True):
                tests.append(
                    dict(
                        grid=g,
                        model=a,
                        control=b,
                        metric=k,
                        target=x.mean(),
                        reference=y.mean(),
                        **statistics(y - x, n),
                    )
                )
            for k in ("all_margin", "balanced_margin"):
                x, y = obs[g, a, b, k], obs[g, b, a, k]
                require((x + y < 1e-8).all(), "Inconsistent margins")
                for i, j, z in ((a, b, x), (b, a, y)):
                    require(
                        (z <= obs[g, i, j, "balanced_margin"] + 1e-8).all(),
                        "Nested class violation",
                    )
                    tests.append(
                        dict(
                            grid=g,
                            model=i,
                            control=j,
                            metric=k,
                            target="",
                            reference="",
                            **statistics(z, n),
                        )
                    )
    require(len(tests) == 5859, "Wrong comparisons")
    holm(tests)
    for r in tests:
        r["direction"] = decide(r)
    return means, tests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    opts = p.add_mutually_exclusive_group()
    opts.add_argument("--record", action="store_true")
    opts.add_argument("--compact", action="store_true")
    args = p.parse_args()
    ok, trials = panels()
    path = FOLDER / "directions.npz"
    if args.record:
        require(not path.exists() and not SCORES.exists(), "Existing measurements")
        data, angles = record(ok, trials)
        summarize(data, ok)
        with path.open("xb") as f:
            np.savez(f, **angles)
        write_csv(SCORES, data)
        print(len(data), file_hash(SCORES), file_hash(path))
        return
    with SCORES.open() as f:
        data = list(csv.DictReader(f))
    if args.compact:
        require(
            load(OUT / "mixture_references.json")["public"][
                "results/sweeps/mixture_scores.csv"
            ]
            == file_hash(SCORES),
            "Changed measurements",
        )
    else:
        repeated, angles = record(ok, trials)
        require(
            data == [{k: str(v) for k, v in d.items()} for d in repeated],
            "Changed risks",
        )
        with np.load(path, allow_pickle=False) as f:
            require(tuple(angles) == tuple(f), "Changed directions")
            for k, v in angles.items():
                np.testing.assert_array_equal(f[k], v, strict=True)
    means, tests = summarize(data, ok)
    write_csv(OUT / "mixture_means.csv", means)
    write_csv(OUT / "mixture_contrasts.csv", tests)
    print(len(tests), sum(bool(r["direction"]) for r in tests))


if __name__ == "__main__":
    main()
