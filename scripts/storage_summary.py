"""Pool measured windows within each query, then average the per-query errors."""

import csv
import json
from collections import defaultdict
from math import isfinite, sqrt
from statistics import fmean

from harness.storage import require
from scripts import broad_smooth as smooth
from scripts import broad_storage as base
from scripts.broad_comparisons import COUNTS, RECORDS
from scripts.broad_storage import WIDTHS
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from study.run import file_hash


def pool(rows, sizes, seeds):
    keys = defaultdict(dict)
    original = sizes == base.SIZE
    for r in rows:
        q, k, s, w, j = r["query"], r["target"], int(r["seed"]), int(r["width"]), int(r["record"])
        m = r["method"]
        key = q, k, s, w, m
        require(
            j in range(4, 10)
            and j not in keys[key]
            and int(r["windows"]) == COUNTS["id"][j - 4]
            and all(0 <= float(r[c]) <= 2.0001 for c in ("rmse", "vector", "maximum")),
            "Invalid recording score",
        )
        require(
            ((q in ("ls", "unit") and s == 0) or (q in ("linear", "affine") and s in seeds))
            and k in ("product", "optical")
            and (k == "product" or s == 0)
            and (
                (w in WIDTHS and m in sizes and int(r["size"]) == sizes[m])
                or (original and w == 1 and m == "full" and k == "optical")
            ),
            "Unexpected method",
        )
        refined = not original and s in seeds[:2] and m in smooth.poly.SIZE
        require(bool(r.get("refinement")) == refined, "Missing accuracy check")
        keys[key][j] = r
    require(
        len(keys) == (2 * len(seeds) + 4) * len(WIDTHS) * len(sizes) + 2 * original,
        "Missing combinations",
    )
    for (q, k, s, w, m), parts in sorted(keys.items()):
        require(len(parts) == 6, "Missing recording")
        for g, ids in RECORDS.items():
            n = sum(int(parts[j]["windows"]) for j in ids)

            def error(c):
                return sqrt(
                    sum(float(parts[j][c]) ** 2 * int(parts[j]["windows"]) for j in ids) / n
                )

            row = dict(
                group=g,
                windows=n,
                query=q,
                seed=s,
                target=k,
                width=w,
                method=m,
                size=sizes.get(m, 3),
                rmse=error("rmse"),
                vector=error("vector"),
                maximum=max(float(parts[j]["maximum"]) for j in ids),
            )
            if not original and parts[4]["refinement"]:
                delta = error("refinement")
                require(isfinite(delta) and row["vector"] > 0, "Invalid refinement")
                row.update(
                    refinement=delta, ratio=delta / row["vector"], flag=delta > 0.01 * row["vector"]
                )
            yield row


def summarize(rows, seeds):
    data = defaultdict(list)
    for r in rows:
        data[r["group"], r["query"], r["target"], r["width"], r["method"]].append(r)
    for key, panel in sorted(data.items()):
        q = key[1]
        expected = set(seeds) if q in ("linear", "affine") else {0}
        require(
            len(panel) == len(expected) and {r["seed"] for r in panel} == expected, "Missing query"
        )
        result = {
            k: v
            for k, v in panel[0].items()
            if k not in ("seed", "maximum", "refinement", "ratio", "flag")
        }
        ratios = [r["ratio"] for r in panel if "ratio" in r]
        if ratios:
            result.update(checks=len(ratios), max_ratio=max(ratios), flag=max(ratios) > 0.01)
        for c in ("rmse", "vector"):
            x = [r[c] for r in panel]
            require(all(map(isfinite, x)), "Non-finite score")
            result[c] = fmean(x)
            result["min_" + c] = min(x)
            result["max_" + c] = max(x)
        yield result | dict(queries=len(panel))


def run(name, sizes, seeds):
    folder = OUT / name
    path = folder / "scores.csv"
    meta = json.loads((folder / "manifest.json").read_text())
    require(file_hash(path) == meta["files"][path.name], "Changed storage results")
    with path.open() as f:
        panel = list(pool(csv.DictReader(f), sizes, seeds))
    write_csv(folder / "pooled.csv", panel)
    write_csv(folder / "summary.csv", list(summarize(panel, seeds)))


if __name__ == "__main__":
    run(base.NAME, base.SIZE, range(49001, 49017))
    run(smooth.NAME, smooth.SIZE, smooth.SEEDS)
