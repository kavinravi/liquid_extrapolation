"""Rebuild equal-cost comparisons and slope diagnostics from per-seed terminal errors."""

from collections import defaultdict
import csv
import math

from harness.storage import require
from scripts.bridges import CASES, RULES, powers
from scripts.compare import write_csv
from scripts.sweep_summary import OUT


def summarize(data):
    groups = defaultdict(dict)
    for r in data:
        n, k, q, m, seed = (int(r[t]) for t in ("n", "k", "q", "blocks", "seed"))
        key = (n, k, q, m, r["rule"])
        require(seed not in groups[key], "Duplicate draw")
        groups[key][seed] = r
    require(all(set(g) == set(range(22401, 22417)) for g in groups.values()), "Unpaired draws")

    def avg(key, field="excess"):
        return math.fsum(float(r[field]) for r in groups[key].values()) / 16

    for n in (256, 1024, 2048):
        for k, q in CASES:
            for m in powers(n):
                for r in RULES:
                    key = n, k, q, m, r
                    e = avg(key)
                    row = dict(
                        n=n,
                        k=k,
                        q=q,
                        blocks=m,
                        rule=r,
                        excess=e,
                        full=avg(key, "full"),
                        mse=avg(key, "mse"),
                    )
                    if k and m < n:
                        if m > 1:
                            row["exponent"] = math.log2(avg((n, k, q, m // 2, r)) / e)
                        if r == "omit":
                            lead, product, u, v = (
                                avg(key, f) for f in ("lead", "product", "error_mean", "lead_mean")
                            )
                            row.update(
                                multiplier=product / lead,
                                correlation=(product - u * v)
                                / math.sqrt((e - u * u) * (lead - v * v)),
                                remainder=avg(key, "residual") / e,
                            )
                        if r == "bridge" and 2 * m < n:
                            row.update(
                                end_ratio=avg((n, k, q, 2 * m, "end")) / e,
                                omit_ratio=avg((n, k, q, m, "omit")) / e,
                            )
                    yield row


def run():
    folder = OUT / "bridges"
    with (folder / "scores.csv").open() as f:
        rows = list(summarize(csv.DictReader(f)))
    require(len(rows) == 640, "Missing bridge comparison")
    write_csv(folder / "comparisons.csv", rows)


if __name__ == "__main__":
    run()
