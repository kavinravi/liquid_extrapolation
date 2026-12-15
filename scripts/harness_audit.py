"""Verify compact acceptance outputs and their connection to the archived scientific study."""

import csv
import hashlib
import json
import lzma
from pathlib import Path

from harness import TASKS, available
from harness.plan import assignment, digest, jobs
from scripts.compare import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

BASE = OUT / "harness"


def load(path):
    with lzma.open(path, "rt") if path.suffix == ".xz" else path.open() as f:
        return json.load(f)


def check_replays(workers, n):
    rows = [r for w in workers for r in w["records"]]
    assert len(rows) == len({r["record"] for r in rows}) == n
    assert all(
        "error" not in r
        and "check_error" not in r
        and not r["max_abs"]
        and not r["flips"]
        and r["values"] > 0
        and r["metrics"] > 0
        for r in rows
    )
    return dict(
        trials=n,
        predictions=sum(r["values"] for r in rows),
        metrics=sum(r["metrics"] for r in rows),
        max_abs=0,
        elapsed_s=[w["elapsed"] for w in workers],
    )


def fixture(name, expected, sources):
    folder = BASE / name
    ml2 = name == "ml2"

    def read(k):
        path = folder / (f"catalog-{k}.csv.xz" if ml2 else f"{k}.csv")
        with lzma.open(path, "rt") if ml2 else path.open() as f:
            records = list(csv.DictReader(f))
        assert records and all(r["study_id"] == key for r in records)
        return records

    meta = load(folder / ("catalog-study.json" if ml2 else "study.json"))
    for filename, saved in meta["files"].items():
        data = (
            lzma.decompress((folder / f"catalog-{filename}.xz").read_bytes())
            if ml2
            else (folder / filename).read_bytes()
        )
        assert hashlib.sha256(data).hexdigest() == saved["sha256"]
        assert len(list(csv.DictReader(data.decode().splitlines()))) == saved["rows"]
    key = meta["identity"]
    cfg = meta["config"]
    jobs_expected = {k for k, *_ in jobs(cfg)}
    trials = read("trials")
    assert len(trials) == len({r["trial"] for r in trials}) == len(jobs_expected) == expected
    assert {"/".join([r["task"], r["seed"], r["model"]]) for r in trials} == jobs_expected
    for r in trials:
        assert r["status"] == "ok" and int(r["attempt"]) == 1
        assert int(r["updates"]) == (0 if name == "checkpoint" else cfg["training"]["steps"])
        assert assignment(r["task"], int(r["seed"]), int(r["shards"])) == int(r["shard"])
        assert int(r["forward_flops"]) > 0 and float(r["ms"]) > 0
    workers = (
        [load(folder / f"catalog-verify-{i}.json.xz") for i in range(4)]
        if ml2
        else [load(folder / "replayed.json")]
    )
    assert all(w["scripts"] == sources for w in workers)
    totals = check_replays(workers, expected)
    rows = [r for w in workers for r in w["records"]]
    assert {r["key"] for r in rows} == jobs_expected
    assert all(r["study"] == key and r["checks"] for r in rows)
    old = BASE / "v4" / name / ("catalog-metrics.csv.xz" if ml2 else "metrics.csv")

    def scores(data):
        return sorted(
            tuple(r[k] for k in ("task", "seed", "model", "split", "metric", "value")) for r in data
        )

    with lzma.open(old, "rt") if ml2 else old.open() as f:
        assert scores(csv.DictReader(f)) == scores(read("metrics"))
    return totals | dict(
        identity=key,
        tasks=len(cfg["tasks"]),
        models=len(cfg["models"]),
        seeds=cfg["seeds"],
        metrics_exported=len(read("metrics")),
        agrees_with_earlier_scores=True,
    )


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions")
    campaign = load(OUT / "replay.json.xz")
    release = campaign["verified"]
    sources = release[0]["scripts"]
    assert all(w["scripts"] == sources for w in release)
    for filename, sha in sources.items():
        # Historical workers predate the repeated-checkpoint reporting guard.
        path = ROOT / "harness" / filename
        if filename == "report.py":
            path = OUT / "versions/report-v5.py.txt"
        assert file_hash(path) == sha
    current = sources | {"report.py": file_hash(ROOT / "harness/report.py")}
    results = {
        "smoke": fixture("smoke", 30, current),
        "checkpoint": fixture("checkpoint", 10, current),
        "ml2": fixture("ml2", 368, sources),
        "current_report": current["report.py"],
    }
    folder = BASE / "reuse"
    meta = load(folder / "study.json")
    for name, record in meta["files"].items():
        assert file_hash(folder / name) == record["sha256"]
    with (folder / "paired.csv").open() as f:
        (after,) = csv.DictReader(f)
    with (folder / "paired_before.csv").open() as f:
        (before,) = csv.DictReader(f)
    assert after["study_id"] == before["study_id"] == meta["identity"]
    assert before["benefit"] == after["benefit"] and after["n"] == "8"
    assert after["reused_checkpoint"] == "True" and after["inference_ready"] == "False"
    assert float(before["p"]) == 2 / 256 and not {"p", "p_holm", "low", "high"} & after.keys()
    path = BASE / "ml2/native.log"
    *checks, status = path.read_text().splitlines()
    expected = {f"{t}/41/{m}" for t in TASKS for m in available(t)}
    assert status == "PASS" and len(expected) == len(checks) == 471
    assert {line.split()[0] for line in checks} == expected
    assert all(" OK " in line and line.endswith(" lengths  backward") for line in checks)
    results["native"] = dict(
        combinations=len(checks),
        lengths=sum(int(line.split()[-3]) for line in checks),
        width=16,
        seed=41,
        case_seed=88447,
        sha256=file_hash(path),
    )
    results["legacy"] = check_replays(release, 4290)
    for name, n in (("golden", 231), ("golden_cpu", 39)):
        results[name] = check_replays([load(OUT / (name + ".json"))], n)
    records = [r for w in release for r in w["records"]]
    probes = [p for r in records for p in r["checks"].values()]
    flips = [r for r in records if any(v.get("prefix_flips") for v in r["checks"].values())]
    numeric = load(OUT / "shape_probe.json")
    assert numeric["script"] == file_hash(Path("scripts/shape_probe.py"))
    (single,) = numeric["rows"]
    assert len(flips) == 1 and flips[0]["record"] == single["record"]
    assert len(single["native"]["changes"]) == 1 and not single["precise"]["changes"]
    assert single["precise"]["max_abs"] < 1e-12
    assert sum(x for p in probes for k, x in p.items() if k.endswith("_flips")) == 1
    results["probes"] = dict(
        lengths=len(probes),
        maxima={
            k: max(p.get(k, 0) for p in probes)
            for k in sorted(set().union(*[p.keys() for p in probes]))
        },
        fallback_models=sum(
            any("batch_shape_fp64" in p or "prefix_fp64" in p for p in r["checks"].values())
            for r in records
        ),
    )
    results["release_sources"] = sources
    results["source_id"] = digest(sources)
    write_json(BASE / "verification.json", results)
    print(
        "verified",
        [(k, r["trials"]) for k, r in results.items() if isinstance(r, dict) and "trials" in r],
    )
    print(results["probes"])


if __name__ == "__main__":
    main()
