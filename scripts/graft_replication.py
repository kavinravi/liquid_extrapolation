"""Verify the ID selection and evaluate all paired comparisons in the independent sample."""

import json
from itertools import combinations
from statistics import fmean

from harness.plan import assignment, load_config, resolve_config
from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.graft_tuning import RATES, summarize
from scripts.orbit_contrasts import statistics
from scripts.sweep_audit import study
from scripts.sweep_summary import OUT
from src.pilot import ROOT

METRICS = {
    **{k: (k, "rollout") for k in ("id", "dt1", "dt2", "dwell2", "long")},
    "fine": ("dt2", "fine_rollout"),
    "one": ("dt2", "one"),
}


def seeds():
    groups = [[] for _ in range(4)]
    s = 65001
    while min(map(len, groups)) < 7:
        g = groups[assignment("switching", s, 4)]
        if len(g) < 7:
            g.append(s)
        s += 1
    return sorted(i for g in groups for i in g[1:])


def configs(selection):
    original = json.loads((ROOT / "configs/graft_tune_mid.json").read_text())
    chosen = {r["model"]: r["tier"] for r in selection if r["selected"]}
    for tier, rate in RATES.items():
        models = {k: v for k, v in original["models"].items() if chosen.get(k, "mid") == tier}
        if models:
            yield (
                "graft_rep_" + tier,
                original
                | dict(
                    models=models,
                    seeds=seeds(),
                    baseline=next(iter(models)),
                    training=original["training"] | dict(learning_rate=rate),
                    extra_sources=original["extra_sources"]
                    + ["notes/graft_replication.md", "retime/__init__.py"],
                ),
            )


def collect():
    selection = list(summarize())
    eligible = {r["model"] for r in selection if r["selected"]}
    names = list(dict.fromkeys(r["model"] for r in selection))
    data = {}
    for name, expected in configs(selection):
        root = OUT / name
        info = study(root)
        cfg = json.loads((root / "plan.json").read_text())["config"]
        require(
            cfg == load_config(ROOT / f"configs/{name}.json") == resolve_config(expected)
            and info["complete"] == info["replayed"] == info["attempts"] == len(cfg["models"]) * 24
            and info["max_abs"] == 0,
            "Unexpected replication",
        )
        for (task, m, s), r in rows(root / "report/trials.csv"):
            require(task == "switching" and (m, s) not in data, "Unexpected fit")
            data[m, s] = dict(
                model=m,
                seed=s,
                rate=cfg["training"]["learning_rate"],
                passed=int(r["id_ok"] == "True"),
                qualified=int(m in eligible and r["id_ok"] == "True" and r["attempt"] == "1"),
                params=int(r["params"]),
                train_s=float(r["train_s"]),
                ms=float(r["ms"]),
            )
        for (_, m, s), r in rows(root / "report/metrics.csv"):
            for metric, pair in METRICS.items():
                if (r["split"], r["metric"]) == pair:
                    row = data[m, s]
                    require(metric not in row, "Repeated metric")
                    row[metric] = float(r["value"])
    require(len(data) == 576, "Missing fits")
    for r in data.values():
        r["margin"] = r["dt2"] - r["id"]
    return names, data


def direction(r):
    gap = r["benefit"]
    if (
        r["p_holm"] > 0.05
        or r["qualified"] != r["n"]
        or abs(gap) < max(0.001, 0.1 * max(abs(r["candidate"]), abs(r["baseline"])))
    ):
        return 0
    if gap > 0 and r["low"] > 0 and r["wins"] > r["n"] / 2:
        return 1
    if gap < 0 and r["high"] < 0 and r["n"] - r["wins"] - r["ties"] > r["n"] / 2:
        return -1
    return 0


def compare(names, data):
    draws = seeds()
    means = []
    for model in names:
        group = [data[model, s] for s in draws]
        means.append(
            dict(model=model)
            | {
                k: (sum if k in ("passed", "qualified") else fmean)(r[k] for r in group)
                for k in group[0]
                if k not in ("seed", "model")
            }
        )
    contrasts = []
    for base, candidate in combinations(names, 2):
        matched = [(data[candidate, s], data[base, s]) for s in draws]
        n = sum(a["qualified"] and b["qualified"] for a, b in matched)
        for metric in (*METRICS, "margin"):
            x = [a[metric] for a, _ in matched]
            y = [b[metric] for _, b in matched]
            contrasts.append(
                dict(
                    model=candidate,
                    control=base,
                    metric=metric,
                    candidate=fmean(x),
                    baseline=fmean(y),
                )
                | statistics([b - a for a, b in zip(x, y, strict=True)], n)
            )
    require(len(contrasts) == 2208, "Incomplete family")
    holm(contrasts)
    for r in contrasts:
        r["direction"] = direction(r)
    return means, contrasts


if __name__ == "__main__":
    names, data = collect()
    means, contrasts = compare(names, data)
    for key, table in (("fits", list(data.values())), ("means", means), ("contrasts", contrasts)):
        write_csv(OUT / f"graft_{key}.csv", table)
        print(key, len(table))
