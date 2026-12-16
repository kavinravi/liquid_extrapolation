"""Compare training grids, including a continuous range of unseen log intervals."""

from pathlib import Path
from time import perf_counter

import numpy as np

from harness.storage import require
from scripts import transport_pilot as tp
from scripts.clock_experiment import interval
from scripts.compare import holm, write_csv
from scripts.surface_contrasts import statistics
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

SEEDS = range(41001, 41097)
PRIMARY = (
    ("ends", "odd_steps"),
    ("middle", "odd_middle"),
    ("middle", "odd_integral"),
    ("ends", "slope"),
    ("ends", "odd_integral"),
)
CANDIDATE = ("spread", "odd_integral")


def comparisons():
    for control in PRIMARY:
        yield CANDIDATE, control
    for basis in tp.BASES:
        base = ("spread", basis + "_integral")
        yield ("spread", basis + "_pulled"), base
        if basis != "odd":
            yield base, ("middle", basis + "_integral")
            yield base, ("ends", basis + "_integral")
            yield base, ("ends", basis + "_steps")


def summarize(rows):
    keys = {(r["design"], r["method"]) for r in rows}
    index = {(r["law"], r["design"], r["method"], r["seed"], r["n"]): r for r in rows}
    require(len(keys) == 42 and len(index) == len(rows) == 108864, "Changed training panel")
    scores, pairs = [], []
    whole = np.array([0, 4, 6, 8])
    other = np.array([1, 2, 3, 5, 7])
    subsets = {"all": np.arange(9), "whole": whole, "fraction": other}
    subsets.update({str(n): [i] for i, n in enumerate(tp.LENGTHS)})
    for law in tp.FAMILIES:
        for metric in ("mse", "sign_mse", "response"):
            a = {
                k: np.array([[index[law, *k, s, n][metric] for n in tp.LENGTHS] for s in SEEDS])
                for k in sorted(keys)
            }
            for span, ids in subsets.items():
                data = {k: v[:, ids].mean(1) for k, v in a.items()}
                tags = dict(law=law, span=span, metric=metric)
                for (d, m), v in data.items():
                    scores.append(tags | dict(design=d, method=m, **interval(v)))
                if metric != "mse":
                    continue
                for x, y in comparisons():
                    delta = data[y] - data[x]
                    stat = statistics(delta, len(SEEDS))
                    pairs.append(
                        tags
                        | dict(
                            design=x[0],
                            method=x[1],
                            other=y[0],
                            control=y[1],
                            candidate=data[x].mean(),
                            baseline=data[y].mean(),
                            primary=span == "all" and x == CANDIDATE and y in PRIMARY,
                            **stat,
                        )
                    )
    main = [r for r in pairs if r["primary"]]
    require(len(main) == 15 and len(scores) == 4536 and len(pairs) == 504, "Changed endpoint count")
    holm(main)
    for r in main:
        r["passes"] = bool(
            r["p_holm"] < 0.05
            and r["wins"] > 48
            and r["low"] > 0
            and r["benefit"] >= 0.1 * r["baseline"]
        )
    return scores, pairs


def validate(rows, raw):
    for nidx, n in enumerate(tp.LENGTHS):
        group = [r for r in rows if r["n"] == n]
        require(len(group) == 126, "Missing query")
        pred = raw[f"pred_{n}"]
        idx = [tp.FAMILIES.index(r["law"]) for r in group]
        np.testing.assert_allclose(
            np.mean((pred - raw[f"target_{n}"][idx]) ** 2, axis=1),
            [r["mse"] for r in group],
            rtol=1e-14,
        )
        np.testing.assert_allclose(
            np.mean((pred - raw[f"sign_{n}"][idx, :, -1]) ** 2, axis=1),
            [r["sign_mse"] for r in group],
            rtol=1e-14,
        )
        methods = {
            (r["law"], r["design"], r["method"]): raw["curves"][r["curve"], nidx] for r in group
        }
        for law in tp.FAMILIES:
            for name in ["slope"] + [b + "_" + s for b in tp.BASES for s in ("half", "steps")]:
                np.testing.assert_array_equal(
                    methods[law, "middle", name], methods[law, "spread", name]
                )
            if n in (64, 256, 1024, 4096):
                for b in tp.BASES:
                    np.testing.assert_array_equal(
                        methods[law, "middle", b + "_middle"], methods[law, "middle", b + "_steps"]
                    )


def run():
    configure()
    private = ROOT / "results/local/transport_replication/raw"
    private.mkdir(parents=True)
    files, times = {}, []
    rows = []
    for seed in SEEDS:
        start = perf_counter()
        data, raw = tp.experiment(seed)
        times.append(dict(seed=seed, seconds=perf_counter() - start))
        validate(data, raw)
        rows.extend(data)
        path = private / f"{seed}.npz"
        with path.open("xb") as f:
            np.savez(f, **raw)
        files["raw/" + path.name] = file_hash(path)
        print(seed, len(rows), flush=True)
    means, tests = summarize(rows)
    dest = OUT / "transport_replication"
    dest.mkdir()
    for name, data in (
        ("scores", rows),
        ("timings", times),
        ("intervals", means),
        ("comparisons", tests),
    ):
        path = dest / (name + ".csv")
        write_csv(path, data)
        files[path.name] = file_hash(path)
    sources = (
        "scripts/transport_pilot.py",
        "scripts/link_test.py",
        "scripts/clock_experiment.py",
        "scripts/compare.py",
        "scripts/surface_contrasts.py",
        "signed/__init__.py",
        "notes/transport_pilot.md",
        "notes/transport_replication.md",
    )
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            files=files,
            sources={s: file_hash(ROOT / s) for s in sources},
        ),
    )
    print(len(means), len(tests), sum(r.get("passes", False) for r in tests))


if __name__ == "__main__":
    run()
