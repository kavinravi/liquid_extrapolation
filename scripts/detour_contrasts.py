"""Paired tests of the six presentations of the matched deadline problem."""

import math
import re
from itertools import combinations, product
from statistics import fmean

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts import deadlines_contrasts as original
from scripts.deadlines import GRIDS, TASKS
from scripts.deadlines_contrasts import RATES, SEEDS, direction
from scripts.detour import PATHS
from scripts.detour_transfer import ARMS, BLOCKS, MODELS, PREVIOUS, SOURCES
from scripts.exposure_contrasts import rows
from scripts.orbit_contrasts import statistics
from scripts.sweep_audit import OUT, ROOT, file_hash, load

METHODS = MODELS + ARMS
METRICS = (*original.METRICS, "size", "flip", "movement")
PAIRINGS = (
    ("large", "large_noise"),
    ("small", "small_noise"),
    ("shared", "shared_noise"),
    ("large", "small"),
    ("large_noise", "small_noise"),
    ("small", "shared"),
    ("small_noise", "shared_noise"),
)


def verified(out, module, study, sources):
    name = module + "_" + study[-1]
    file = out / (name + "_scores.csv")
    record = load(out / (name + "_receipt.json"))
    require(
        record["study"] == load(out / study / "plan.json")["identity"]
        and record["scores"] == file_hash(file)
        and record["sources"]
        == {n + ".py": file_hash(ROOT / f"scripts/{n}.py") for n in sources},
        "Changed probe",
    )
    seeds = BLOCKS[study]
    raw = {f"{t}_{s}.npz" for t, s in product(TASKS, seeds)}
    for r in record["runs"]:
        require(
            r["raw"] in raw
            and 0 < r["seconds"] < math.inf
            and re.fullmatch("[0-9a-f]{64}", r["sha256"]),
            "Invalid raw data",
        )
        raw.remove(r["raw"])
    require(not raw, "Incomplete archive")
    # Verify exact weights and inputs against the previously checked ranking experiment.
    fits = {
        (r["task"], r["model"], int(r["seed"])): r
        for r in original.verified(out, "deadlines", study, PREVIOUS)
    }
    pending = set(product(TASKS, METHODS, seeds, PATHS, GRIDS))
    sizes = {}
    for (task, m, s), r in rows(file):
        path, g = r["path"], r["grid"]
        key = (task, m, s, path, g)
        require(key in pending, "Unexpected score")
        pending.remove(key)
        ref = fits[task, "swiglu" if m in ARMS else m, s]
        require(
            r["bank"] == ref["bank"]
            and r["passed"] == ("1" if m in ARMS else ref["passed"])
            and all(
                r[k] == ("" if m in ARMS else ref[k]) for k in ("weights", "trial")
            ),
            "Changed model or training set",
        )
        z = {a: float(r[a]) for a in METRICS}
        j = task, s, path.startswith("large"), g == "ordinary"
        require(
            all(0 <= v < math.inf for v in z.values())
            and max(z[a] for a in (*RATES, "flip")) <= 1
            and z["wrong"] == (z["reverse"] + z["stable"]) / 2
            and z["either"] >= max(z["reverse"], z["stable"])
            and z["regret"] <= z["size"] + 1e-12
            and sizes.setdefault(j, z["size"]) == z["size"] > 0
            and (path not in ("small", "large") or z["flip"] == z["movement"] == 0),
            "Invalid measurements",
        )
        yield key, z | {"passed": int(r["passed"])}
    require(not pending, "Missing probe scores")


def contrasts():
    for t in TASKS:
        for path in PATHS:
            for m in METHODS:
                yield t, m, path, "ordinary", "threshold", path, "ordinary", "wrong"
                for loss in RATES:
                    yield t, m, path, "longer", "threshold", path, "longer", loss
                yield t, m, path, "longer", m, path, "equal", "wrong"
            for (m, b), g in product(combinations(METHODS, 2), ("longer", "change")):
                yield t, m, path, g, b, path, g, "wrong"
        for m, (left, right), g in product(METHODS, PAIRINGS, ("ordinary", "longer")):
            yield t, m, left, g, m, right, g, "wrong"


def contrast(data, t, m, path, g, b, other, h, loss):
    def value(a, k, f, s):
        if a == "threshold":
            return 0.5

        def get(w):
            return data[t, a, s, k, w][loss]

        return get("longer") - get("ordinary") if f == "change" else get(f)

    x = [value(m, path, g, s) for s in SEEDS]
    y = [value(b, other, h, s) for s in SEEDS]
    ok = sum(
        all(
            data[t, a, s, k, w]["passed"]
            for a, k in ((m, path), (b, other))
            if a != "threshold"
            for w in GRIDS
        )
        for s in SEEDS
    )
    return dict(
        task=t,
        model=m,
        path=path,
        grid=g,
        control=b,
        other_path=other,
        other_grid=h,
        metric=loss,
        target=fmean(x),
        reference=fmean(y),
        **statistics([v - u for u, v in zip(x, y, strict=True)], ok),
    )


def main():
    data = {
        k: v for study in BLOCKS for k, v in verified(OUT, "detour", study, SOURCES)
    }
    means = []
    for t, m, p, g in product(TASKS, METHODS, PATHS, GRIDS):
        vals = [data[t, m, s, p, g] for s in SEEDS]
        means.append(
            dict(
                task=t,
                model=m,
                path=p,
                grid=g,
                n=len(vals),
                passed=sum(r["passed"] for r in vals),
                **{a: fmean(r[a] for r in vals) for a in METRICS},
            )
        )
    panel = list(contrasts())
    require(len(panel) == len(set(panel)) == 3120, "Changed test count")
    table = [contrast(data, *args) for args in panel]
    holm(table)
    for r in table:
        r["direction"] = direction(r)
    write_csv(OUT / "detour_means.csv", means)
    write_csv(OUT / "detour_contrasts.csv", table)
    print(len(table), sum(abs(r["direction"]) for r in table))


if __name__ == "__main__":
    main()
