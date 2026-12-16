"""Prespecified comparisons of calibration transfer and order selection."""

import math
from itertools import combinations, product
from statistics import fmean, geometric_mean

from commission import GRIDS, LAWS
from harness.storage import require
from scripts.commission_controls import BLOCKS, CONTROLS, EVAL
from scripts.compare import holm, write_csv
from scripts.context_summary import METRICS
from scripts.exposure_contrasts import rows
from scripts.held_summary import read, save
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT

SEEDS = tuple(s for block in BLOCKS.values() for s in block)
TASK = "commission_test"
PANELS = {k: (k,) for k in LAWS} | {"delayed": LAWS[:3], "unseen": LAWS[4:]}
ID = {("id", k): "id_" + k for k in METRICS}
SCORES = (
    "rmse",
    "floor",
    "zero",
    "terminal",
    "contrast",
    "spread",
    "predicted",
    "regret",
    "blind",
    "swapped",
    "random",
    "outside",
    "blind_outside",
    "missed",
    "attainable",
    "absolute",
    "span",
    "tied",
    "switched",
)
FIELDS = ID | {
    (t + "_" + g, k): t + "_" + g + "_" + k for t, g, k in product(LAWS, GRIDS, SCORES)
}
ACTION_FIELDS = set(FIELDS.values()) - set(ID.values())
TESTS = (
    "short_rmse",
    "longer_rmse",
    "delta_rmse",
    "longer_contrast",
    "short_regret",
    "longer_regret",
    "delta_regret",
    "longer_outside",
    "extreme_regret",
    "equal_regret",
    "uneven_regret",
)
FLOORS = {g + "_regret": g + "_blind" for g in GRIDS} | {
    "longer_rmse": "longer_floor",
    "longer_outside": "longer_blind_outside",
}


def selection():
    configs, profiles = [], []
    for name, lr in (("commission_dev_low", 0.001), ("commission_dev_high", 0.003)):
        cfg, d = read(name, ID)
        require(
            cfg["training"]["learning_rate"] == lr
            and cfg["tasks"] == ["commission_dev"]
            and cfg["seeds"] == list(range(113005, 113009))
            and cfg["eval_size"] == 256
            and len(d) == 128
            and len(cfg["models"]) == 32,
            "Wrong validation design",
        )
        configs.append(cfg)
        save(name, cfg, d)
        profiles.append(
            dict(
                name=name,
                rate=lr,
                passed=sum(r["passed"] for r in d.values()),
                geometric=geometric_mean(r["id_rmse"] for r in d.values()),
            )
        )
    a, b = configs
    require(
        a | {"training": a["training"] | {"learning_rate": 0.003}} == b,
        "Changed validation conditions",
    )
    selected = min(range(2), key=lambda j: profiles[j]["geometric"])
    for j, r in enumerate(profiles):
        r["selected"] = int(j == selected)
    write_csv(OUT / "commission_validation.csv", profiles)
    print(profiles)
    return configs[selected]


def configuration(dev, name):
    return dev | {"tasks": [TASK], "seeds": list(BLOCKS[name]), "eval_size": EVAL}


def verify(r, checks):
    require(
        r["passed"] == int(r["id_rmse"] < 0.5 * r["id_zero"]), "Wrong ID qualification"
    )
    for k in ("id_floor", "id_zero"):
        require(checks.setdefault((r["seed"], k), r[k]) == r[k], "Unmatched ID targets")
    blind = r["model"] == "blind_swiglu"
    for law, g in product(LAWS, GRIDS):
        prefix = law + "_" + g + "_"
        d = {k: r[prefix + k] for k in SCORES}
        require(all(0 <= v < math.inf for v in d.values()), "Missing action scores")
        grid = "longer" if g in ("uneven", "equal") else g
        for k in (
            "floor",
            "zero",
            "spread",
            "blind",
            "blind_outside",
            "random",
            "attainable",
            "span",
            "tied",
        ):
            key = r["seed"], law, grid, k
            require(
                checks.setdefault(key, d[k]) == d[k], "Different decisions or targets"
            )
        require(
            d["blind"] <= d["random"] + 1e-12
            and d["outside"] <= d["missed"] <= 1
            and d["regret"] <= 1 + 1e-9
            and d["attainable"] <= d["absolute"] + 1e-10
            and abs(d["predicted"] - d["spread"]) <= d["contrast"] + 1e-9
            and d["contrast"] <= d["terminal"] + 1e-9,
            "Invalid order cost",
        )
        if blind:
            require(
                d["switched"] == 0
                and d["regret"] + 1e-9 >= d["blind"]
                and d["outside"] + 1e-9 >= d["blind_outside"]
                and d["rmse"] + 1e-9 >= d["floor"],
                "Blind controller distinguished twins",
            )


def panel(name, dev):
    cfg, data = read(name, FIELDS)
    require(cfg == configuration(dev, name), "Unmatched test plan")
    control_rows = list(rows(OUT / f"{name}_controls.csv"))
    require(
        len(control_rows) == len(BLOCKS[name]) * len(CONTROLS),
        "Incomplete reference file",
    )
    for key, r in control_rows:
        t, m, s = key
        require(key not in data and m in CONTROLS, "Unexpected reference")
        v = {k: float(r[k]) for k in FIELDS.values()}
        data[key] = dict(
            task=t, model=m, seed=s, passed=int(v["id_rmse"] < 0.5 * v["id_zero"]), **v
        )
    methods = tuple(cfg["models"]) + CONTROLS
    require(set(data) == set(product([TASK], methods, BLOCKS[name])), "Incomplete grid")
    checks = {}
    for r in data.values():
        verify(r, checks)
    return data


def reduce_panel(raw, panel):
    fields = tuple(g + "_" + k for g, k in product(GRIDS, SCORES))
    out = {k: fmean(raw[t + "_" + k] for t in PANELS[panel]) for k in fields}
    for k in ("rmse", "regret"):
        out["delta_" + k] = out["longer_" + k] - out["short_" + k]
    return {k: v for k, v in raw.items() if k not in ACTION_FIELDS} | out


def hypotheses(methods):
    for a, b in combinations(methods, 2):
        yield "id", a, b, "id_rmse", "id_rmse"
        for t, k in product(PANELS, TESTS):
            yield t, a, b, k, k
    for t, a in product(PANELS, methods):
        for k, v in FLOORS.items():
            yield t, a, "bound", k, v
        yield t, a, "swap", "longer_regret", "longer_swapped"


def contrast(task, a, b, metric, ref, data):
    panel = "delayed" if task == "id" else task
    x = data[panel, a]
    y = x if b in ("bound", "swap") else data[panel, b]
    qualified = sum(i["passed"] and j["passed"] for i, j in zip(x, y, strict=True))
    values = [j[ref] - i[metric] for i, j in zip(x, y, strict=True)]
    return dict(
        task=task,
        model=a,
        control=b,
        metric=metric,
        target=fmean(i[metric] for i in x),
        reference=fmean(j[ref] for j in y),
        **statistics(values, qualified),
    )


def direction(r):
    if r["qualified"] != r["n"] or r["p_holm"] > 0.05:
        return 0
    plus = r["benefit"] > 0
    worse = r["reference" if plus else "target"]
    sign = 1 if plus else -1
    votes = r["wins"] if plus else r["n"] - r["wins"] - r["ties"]
    level = {"outside": 0.02, "regret": 0.005}.get(r["metric"].split("_")[-1], 0.002)
    if (
        votes <= r["n"] // 2
        or sign * r["low" if plus else "high"] <= 0
        or abs(r["benefit"]) < max(level, 0.1 * abs(worse))
    ):
        return 0
    return sign


def main():
    dev = selection()
    raw = {}
    for name in BLOCKS:
        raw.update(panel(name, dev))
    methods = tuple(dev["models"]) + CONTROLS
    data = {}
    means = []
    for t, m in product(PANELS, methods):
        d = data[t, m] = [reduce_panel(raw[TASK, m, s], t) for s in SEEDS]
        avg = {
            k: (sum if k == "passed" else fmean)(r[k] for r in d)
            for k in d[0]
            if k not in ("task", "seed", "model")
        }
        means.append(dict(task=t, model=m, n=len(d), **avg))
    cases = list(hypotheses(methods))
    require(len(cases) == len(set(cases)) == 65592, "Test family changed")
    results = [contrast(*case, data) for case in cases]
    holm(results)
    for r in results:
        r["direction"] = direction(r)
    write_csv(OUT / "commission_means.csv", means)
    write_csv(OUT / "commission_contrasts.csv", results)
    print(len(results), "tests", sum(abs(r["direction"]) for r in results), "decisions")


if __name__ == "__main__":
    main()
