"""Reconcile the ml2 replay passes to the archived fit ledgers by record SHA-256."""

import argparse
import json
import lzma
import re
from collections import Counter
from pathlib import Path

from scripts.compare import OUT, load, write_csv
from study.run import file_hash

STUDIES = (
    "replication",
    "sensitivity",
    "grids",
    "composition",
    "cells",
    "transfer",
    "measured",
    "circuit",
    "structured",
    "confirmation",
    "position",
    "mechanism",
)


def pack(raw):
    passes = {}
    for name in ("full-replay", "recheck", "release", "verified"):
        workers = []
        for i in range(4):
            path = raw / f"{name}-{i}.json.xz"
            data = json.loads(lzma.decompress(path.read_bytes()))
            assert data["shard"] == i and data["shards"] == 4 and data["device"] == "cuda"
            assert i == 0 or workers[0]["scripts"] == data["scripts"]
            for r in data["records"]:
                for field in ("error", "check_error"):
                    if field in r:
                        r[field] = re.sub(
                            r"/scratch/[^/]+/", "<work>/", r[field].strip().splitlines()[-1]
                        )
            workers.append(data | {"archive_sha256": file_hash(path)})
        passes[name] = workers
    return passes


def reconcile(passes):
    all_fits = [r for s in STUDIES for r in load(s)]
    fits = {r["record_sha256"]: r for r in all_fits if "error" not in r}
    assert len(fits) == len(all_fits) - 6 == 4290
    table = []
    for name, workers in passes.items():
        rows = [r for w in workers for r in w["records"]]
        assert len(rows) == len(fits) and {r["record"] for r in rows} == set(fits)
        failed = Counter()
        for r in rows:
            original = fits[r["record"]]
            tags = {k: original[k] for k in ("study", "key", "arm")}
            if "error" in r:
                failed[r["error"].split(":")[0]] += 1
            else:
                assert all(r[k] == v for k, v in tags.items())
                assert r["metrics"] == sum(map(len, original["metrics"].values()))
                assert r["values"] > 0 and r["max_abs"] >= 0 and r["flips"] == 0
            probes = list(r.get("checks", {}).values())
            peak = {
                k: max(p.get(k, 0) for p in probes)
                for k in sorted(set().union(*(p.keys() for p in probes)))
            }
            # Argmax changes here concern alternative batch/prefix shapes, not archived-vs-replayed predictions.
            shape_flips = sum(v for p in probes for k, v in p.items() if k.endswith("_flips"))
            table.append(
                {
                    "pass": name,
                    **tags,
                    **{k: v for k, v in r.items() if k != "checks"},
                    "probe_flips": shape_flips if probes else None,
                    "probed_lengths": len(probes) if probes else None,
                    **{k: v for k, v in peak.items() if not k.endswith("_flips")},
                }
            )
        checked = [r for r in rows if "error" not in r]
        print(
            name,
            len(checked),
            "matches,",
            sum(r["values"] for r in checked),
            "values,",
            sum(r["metrics"] for r in checked),
            "metrics, max absolute difference",
            max(r["max_abs"] for r in checked),
            "errors",
            dict(failed),
            "failed probes",
            sum("check_error" in r for r in checked),
            "worker seconds",
            [round(w["elapsed"], 2) for w in workers],
        )
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--raw", type=Path, help="Build the compact archive from a directory of 16 raw exports"
    )
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    dest = OUT / "replay.json.xz"
    passes = pack(args.raw) if args.raw else json.loads(lzma.decompress(dest.read_bytes()))
    table = reconcile(passes)
    if args.raw:
        dest.write_bytes(lzma.compress(json.dumps(passes, allow_nan=False).encode()))
    write_csv(OUT / "replay.csv", table)
    for label in ("batch_shape_fp64", "prefix_fp64", "probe_flips"):
        pool = [
            r
            for r in table
            if r["pass"] == "verified"
            and r.get(label) is not None
            and (label != "probe_flips" or r[label] > 0)
        ]
        print(label, len(pool), "trials", max((r[label] for r in pool), default=None))
