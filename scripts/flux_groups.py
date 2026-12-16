"""Find MagNet evaluations disconnected from development and all training signals."""

import csv
from pathlib import Path

import numpy as np

from flux.data import SOURCE, read, component
from harness.storage import require
from scripts.compare import write_csv
from study.run import file_hash

OUT = Path("results/sweeps")
SPLIT = "7c19784487a2673d69e82f57f4feb7e4c2cf750c877f3fe2593869207cdc7952"


def panels(rows, groups):
    seen = {
        g
        for r, g in zip(rows, groups, strict=True)
        if r["material"] == "3C92" or r["partition"].startswith("fit_")
    }
    for r, g in zip(rows, groups, strict=True):
        if r["material"] != "3C92" and r["partition"] == "test_dense":
            yield dict(
                material=r["material"],
                row=int(r["row"]),
                sequence=r["sequence"],
                group=int(g),
                loop=int(bool(r["loop_start"])),
                separate=int(g not in seen),
            )


def partition():
    p = OUT / "flux_split.csv"
    require(file_hash(p) == SPLIT, "Wrong partition")
    with p.open() as f:
        rows = list(csv.DictReader(f))
    records = [read(m, responses=False) for m in SOURCE]
    require(all(r.h is None for r in records), "Need excitation only")
    ids = np.concatenate([r.ids for r in records])
    require(np.array_equal(ids, [r["sequence"] for r in rows]), "Wrong ordering")
    groups = component(np.concatenate([r.b for r in records]))
    return list(panels(rows, groups))


if __name__ == "__main__":
    table = partition()
    dest = OUT / "flux_groups.csv"
    if dest.exists():
        with dest.open() as f:
            require(
                list(csv.DictReader(f))
                == [{k: str(v) for k, v in r.items()} for r in table],
                "Cross-material groups changed",
            )
    else:
        write_csv(dest, table)
    for m in list(SOURCE)[1:]:
        for k in (0, 1):
            panel = [r for r in table if r["material"] == m and r["loop"] >= k]
            keep = [r for r in panel if r["separate"]]
            print(
                m,
                "returns" if k else "regular",
                len(panel),
                len(keep),
                len({r["group"] for r in keep}),
            )
    print(file_hash(dest))
