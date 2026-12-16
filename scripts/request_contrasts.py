"""Fixed comparisons for command orders under continuous requests."""

from itertools import product
import math
from statistics import fmean

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.orbit_contrasts import statistics
from scripts.request_scores import METHODS, GRIDS, TASKS
from scripts.schedule_contrasts import SEEDS, direction
from scripts.sweep_summary import OUT

GRAFTS = ("liquid", "two_stage_both")
COMPARISONS = tuple(
    product(GRAFTS, ("swiglu", "gru", "power", "affine", "filters", "quadratic"))
) + tuple(("liquid", m) for m in ("liquid_const", "low_rank", "two_stage_both"))
MEASURES = (
    "within_id",
    "within_longer",
    "within_margin",
    "fixed_id",
    "fixed_longer",
    "fixed_margin",
    "disagreement_longer",
    "centered_longer",
)


def collect():
    verify = {
        (t, m, s, g): float(x["regret_" + g])
        for tag in ("a", "b")
        for (t, m, s), x in rows(OUT / f"schedule_confirm_{tag}/fits.csv")
        if m in METHODS
        for g in GRIDS
    }
    data = {}
    seen = set()
    for key, r in rows(OUT / "request_scores.csv"):
        g = r["grid"]
        pair = (*key, g)
        require(
            pair not in seen and r["passed"] in ("0", "1"), "Repeated request scores"
        )
        seen.add(pair)
        record = data.setdefault(key, dict(passed=int(r["passed"])))
        require(record["passed"] == int(r["passed"]), "Inconsistent gate")
        for k in (
            "within",
            "fixed",
            "centered",
            "disagreement",
            "rmse",
            "offset",
            "residual",
            "regret",
        ):
            value = float(r[k])
            require(
                math.isfinite(value)
                and value >= 0
                and (k in ("rmse", "offset", "residual") or value <= 1),
                "Invalid continuous request score",
            )
            record[k + "_" + g] = value
        if pair in verify:
            require(
                math.isclose(verify[pair], record["regret_" + g], abs_tol=1e-10),
                "Changed six goals",
            )
        require(
            math.isclose(
                record["rmse_" + g] ** 2,
                record["offset_" + g] ** 2 + record["residual_" + g] ** 2,
                abs_tol=1e-12,
            ),
            "Wrong error decomposition",
        )
    require(
        seen == set(product(TASKS, METHODS, SEEDS, GRIDS)) and len(verify) == 5120,
        "Incomplete request scores",
    )
    for r in data.values():
        for k in ("within", "fixed"):
            r[k + "_margin"] = r[k + "_longer"] - r[k + "_id"]
    return data


def cases():
    for task, (a, b), k in product(TASKS, COMPARISONS, MEASURES):
        yield task, a, b, k, k
    for task, m in product(TASKS, GRAFTS):
        yield task, m, m, "within_longer", "centered_longer"


def evaluate(data, task, model, control, metric, ref):
    x = [data[task, model, s] for s in SEEDS]
    y = [data[task, control, s] for s in SEEDS]
    n = sum(a["passed"] * b["passed"] for a, b in zip(x, y, strict=True))
    delta = [b[ref] - a[metric] for a, b in zip(x, y, strict=True)]
    return dict(
        task=task,
        model=model,
        control=control,
        metric=metric,
        ref=ref,
        target=fmean(a[metric] for a in x),
        reference=fmean(b[ref] for b in y),
        **statistics(delta, n),
    )


def main():
    data = collect()
    means = []
    for t, m in product(TASKS, METHODS):
        block = [data[t, m, s] for s in SEEDS]
        means.append(
            dict(
                task=t,
                model=m,
                n=len(block),
                passed=sum(r["passed"] for r in block),
                **{k: fmean(r[k] for r in block) for k in block[0] if k != "passed"},
            )
        )
    keys = list(cases())
    require(len(keys) == len(set(keys)) == 1220, "Changed family")
    comparisons = [evaluate(data, *c) for c in keys]
    holm(comparisons)
    for r in comparisons:
        kind = "missed" if r["metric"].startswith("disagreement") else "regret"
        r["direction"] = direction(r | dict(metric=kind, other=""))
    write_csv(OUT / "request_means.csv", means)
    write_csv(OUT / "request_contrasts.csv", comparisons)
    print(
        len(comparisons),
        "tests",
        sum(abs(r["direction"]) for r in comparisons),
        "passed",
    )


if __name__ == "__main__":
    main()
