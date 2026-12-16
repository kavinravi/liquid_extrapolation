"""Intersect the two validated frequency cutoffs and align the streaming upper bounds."""

import csv
import json
from itertools import product

from harness.storage import require
from scripts import mixing_tail as study
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from study.run import file_hash


def read(folder, ranks, upper):
    path = OUT / folder
    meta = json.loads((path / "manifest.json").read_text())
    source = path / "bounds.csv"
    require(file_hash(source) == meta["files"][source.name], "Changed width bounds")
    result = {}
    with source.open() as f:
        expected = product(range(study.base.STEPS + 1), ranks)
        for row, (t, r) in zip(csv.DictReader(f), expected, strict=True):
            require(
                (int(row["t"]), int(row["rank"])) == (t, r)
                and 0 <= float(row["lower"]) <= float(row[upper]) + 1e-10 <= 1 + 2e-10,
                "Missing or misaligned power",
            )
            result[t, r] = row
    return result


def combine(old, new):
    results = []
    for (t, rank), tail in new.items():
        if rank == 1000000:
            narrow = old[t, study.w.width(256)]
            lower = float(tail["lower"])
            upper = float(tail["upper"])
        else:
            narrow = old[t, rank]
            lower = max(float(tail["lower"]), float(narrow["lower"]))
            upper = min(float(tail["upper"]), float(narrow["linear_upper"]))
            require(
                float(tail["top"]) + 1e-10 >= float(narrow["top"]), "Power lost on larger square"
            )
        stream = float(narrow["streaming_upper"])
        require(lower <= upper + 1e-10 and upper <= stream + 1e-10, "Disjoint width bounds")
        results.append(
            dict(
                t=t,
                rank=rank,
                lower=lower,
                linear_upper=upper,
                interval=max(upper - lower, 0.0),
                square_rank=narrow["square_rank"],
                streaming_upper=stream,
            )
        )
    return results


if __name__ == "__main__":
    original = read(study.base.NAME, study.base.RANKS, "linear_upper")
    refined = read(study.NAME, study.RANKS, "upper")
    final = combine(original, refined)
    write_csv(OUT / study.NAME / "comparison.csv", final)
    print(len(final), max(r["interval"] for r in final))
