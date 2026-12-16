"""Audit and summarize the independent switched-system forecasts."""

import csv
import json
import math
from itertools import product, combinations
from statistics import mean, median

from harness.storage import require
from scripts import motifs_recovery_summary as prior, motifs_validation as study
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from study.run import file_hash

main, MODELS, SEEDS = prior.main, study.MODELS, study.SEEDS
ROOT = OUT / study.NAME


def comparisons():
    for d in main.ORDERS:
        for m in ("final", "mean", "projected"):
            yield d, "proposals", d, m
        for m in ("final", "proposals", "projected"):
            yield d, "selected", d, m
    for (a, b), m in product(
        combinations(main.ORDERS, 2), ("clean", "final", "proposals", "selected")
    ):
        yield b, m, a, m


def compute(data, seeds=SEEDS):
    roster = list(comparisons())
    require(
        len(set(roster)) == len(roster) == 30
        and set(data) == set(product(main.PANELS, main.ORDERS, MODELS, seeds)),
        "Incomplete design",
    )
    tests, draws = main.compare(data, seeds, roster)
    more, changes = prior.extra(data, seeds, MODELS)
    require(len(tests) == 420 and len(more) == 48, "Wrong comparison family")
    prior.decide(tests, more)
    return tests, draws, more, changes


def tables(folder, seeds):
    rows, errors, exposed = {}, {}, []
    for seed in seeds:
        d = folder / str(seed)
        meta = json.loads((d / "manifest.json").read_text())
        require(
            (meta["seed"], meta["labels"], meta["eval_size"], meta["splits"])
            == (seed, study.N, study.TEST, list(study.prev.SPLITS)),
            "Incorrect design",
        )

        def records(name):
            path = d / (name + ".csv")
            require(file_hash(path) == meta["files"][path.name], "Mismatched digest")
            with path.open() as f:
                return list(csv.DictReader(f))

        expected = product(main.ORDERS, main.SYSTEMS, MODELS)
        for x, (design, system, m) in zip(records("scores"), expected, strict=True):
            metrics = {k: float(x[k]) for k in main.METRICS}
            ok = metrics["id"] < 0.5 * metrics["zero_id"]
            require(
                (int(x["seed"]), x["policy"], x["system"], x["model"], x["id_ok"], x["first"])
                == (seed, design, system, m, str(ok), "True")
                and all(0 <= v < math.inf for v in metrics.values())
                and metrics["consistency"] < 1e-10
                and int(x["size"]) in (1, 8, 16, 32, 64)
                and (
                    m not in ("clean", "selected")
                    or (0 <= float(x["double"]) <= 1e-10 and 0 <= float(x["single"]) <= 2e-4)
                ),
                "Invalid score",
            )
            task = system + "_" + design
            rows[task, m, seed] = metrics | dict(first=True, id_ok=ok)
            if m == "selected" and x["size"] == "64":
                require(
                    rows[task, "proposals", seed] == rows[task, m, seed], "Full window mismatch"
                )
            if (
                system in main.PANELS["dense"]
                or design == "four"
                or (design == "three" and system in main.PANELS["sign"])
            ):
                exposed.append(
                    {
                        k: x[k]
                        for k in (
                            "seed",
                            "policy",
                            "system",
                            "model",
                            "size",
                            "id_ok",
                            "decay",
                            "true_decay",
                        )
                    }
                    | metrics
                    | dict(above_point_one=metrics["probe"] > 0.1)
                )
        expected = product(main.ORDERS, main.PAIRS, MODELS)
        for r, (design, p, m) in zip(records("pairs"), expected, strict=True):
            blind = design == "two" or (design == "three" and p == "damping")
            require(
                (int(r["seed"]), r["policy"], r["pair"], r["model"], r["blind"])
                == (seed, design, p, m, str(blind)),
                "Incorrect pairing",
            )
            errors[p, design, m, seed] = r
    data, means, floors = {}, [], {}
    for d in main.ORDERS:
        groups = {p: tuple(k + "_" + d for k in names) for p, names in main.PANELS.items()}
        grid, summary = main.pc.panels(rows, MODELS, seeds, groups=groups, metrics=main.METRICS)
        for (p, m, s), r in grid.items():
            if p in main.PAIRS:
                z = errors[p, d, m, s]
                diff = math.sqrt(float(z["difference_mse"]))
                floor = float(z["half_rms"])
                require(
                    0 < floor == floors.setdefault((p, s), floor)
                    and math.isclose(float(z["rms"]), r["probe"], abs_tol=1e-13)
                    and math.isclose(
                        diff**2 + float(z["center_mse"]), r["probe"] ** 2, abs_tol=1e-13
                    )
                    and (z["blind"] == "False" or math.isclose(diff, floor)),
                    "Wrong decomposition",
                )
                r.update(difference=diff, floor=floor, excess=float(z["excess"]))
            data[p, d, m, s] = r
        means.extend(dict(policy=d) | r for r in summary)
    return data, means, exposed


def tails(exposed, seeds):
    for m in MODELS:
        cases = [r for r in exposed if r["model"] == m]
        assert len(cases) == len(seeds) * 12
        v = [r["probe"] for r in cases]
        yield dict(
            model=m,
            n=len(v),
            mean=mean(v),
            median=median(v),
            maximum=max(v),
            over=sum(t > 0.1 for t in v),
            draws=len({r["seed"] for r in cases if r["above_point_one"]}),
            active=sum(r["id_ok"] == "True" for r in cases),
        )


if __name__ == "__main__":
    data, means, exposed = tables(ROOT, SEEDS)
    write_csv(ROOT / "means.csv", means)
    write_csv(ROOT / "exposed.csv", exposed)
    write_csv(ROOT / "tails.csv", list(tails(exposed, SEEDS)))
    for name, items in zip(
        ("contrasts", "contrast_seeds", "thresholds", "threshold_seeds"), compute(data), strict=True
    ):
        print(name, len(items))
        write_csv(ROOT / (name + ".csv"), items)
