"""Four-world scores retaining diagnostic-only rows with zero eligibility."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import turns
from harness.plan import source_hashes
from harness.storage import read_manifest, read_record, require
from scripts import turn_scores as original
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.sweep_summary import OUT, index
from scripts.turn_replay import NAME
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def diagnostic(r, c, folder):
    """A failed row supplies descriptive predictions but cannot qualify a comparison."""
    require(
        r["status"] == "failed"
        and r["key"] == c["key"]
        and r["error"].splitlines()[-1] == c["error"]
        and r["files"]["weights.pt"] == c["weights"]
        and c["predictions"] == file_hash(folder / "predictions.npz"),
        "Diagnostic mismatch",
    )
    return r | dict(
        files=r["files"] | {"predictions.npz": c["predictions"]},
        metrics=c["metrics"],
        id_ok=False,
        diagnostic_id=c["diagnostic_id"],
    ), folder


def verified(root, entry):
    meta = read_manifest(root)
    cfg = meta["config"]
    require(
        meta["identity"] == entry["id"]
        and source_hashes(cfg) == meta["sources"]
        and entry["complete"] == entry["replayed"]
        and entry["max_abs"] == 0
        and entry["replayed"] + entry["failures_reproduced"] == entry["planned"],
        "Incomplete replay",
    )
    failed = json.loads((OUT / NAME / "replay.json").read_text())["order_failures"]
    failures = {item["key"]: item for item in failed}
    trials = {}
    for (task, m, s), row in rows(OUT / NAME / "report/trials.csv"):
        key = f"{task}/{s}/{m}"
        path = root / "trials" / key / "attempt-001"
        r = read_record(path / "record.json")
        require(
            r["study"] == entry["id"]
            and r["trial"] == row["trial"]
            and r["attempt"] == 1
            and r["key"] == key
            and r["status"] == row["status"]
            and r["files"]["weights.pt"] == file_hash(path / "weights.pt"),
            "Wrong trial",
        )
        if key in failures:
            c = failures.pop(key)
            require(c["record"] == file_hash(path / "record.json"), "Changed failed attempt")
            trials[task, s, m] = diagnostic(r, c, (root / c["saved"]).with_suffix(""))
        else:
            require(
                r["status"] == "ok"
                and r["primary"] == float(row["primary"])
                and r["files"]["predictions.npz"] == file_hash(path / "predictions.npz"),
                "Wrong prediction",
            )
            trials[task, s, m] = r, path
    require(not failures and len(trials) == entry["planned"], "Missing trials")
    return cfg, trials


def panel(root, cfg, trials, s, f, o, t, folder, files, replay):
    scores, systems, checks = original.panel(root, cfg, trials, s, f, o, t, folder, files, replay)
    failed = {}
    for c in checks:
        m = c["model"]
        task = f"turns_{f}_{c['world']}_{o}_{t}"
        r = trials[task, s, m][0]
        is_failed = r["status"] == "failed"
        c.update(status=r["status"], diagnostic_id=r.get("diagnostic_id", ""))
        if is_failed:
            c["id_ok"] = ""
            failed[m] = failed.get(m, 0) + 1
    for row in scores:
        row["diagnostic_worlds"] = n = failed.get(row["model"], 0)
        require(row["id_passes"] <= 4 - n, "Diagnostic qualified")
    return scores, systems, checks


def run(replay=False):
    configure()
    root = ROOT / "results/local" / NAME
    out = OUT / (NAME + "_scores")
    folder = root.with_name(out.name) / "raw"
    if not replay:
        folder.mkdir(parents=True)
    entry = index(OUT / NAME / "report")
    files, scores, systems, checks = {}, [], [], []
    with turns.installed():
        cfg, trials = verified(root, entry)
        for s, f, o, t in product(cfg["seeds"], turns.FAMILIES, turns.ORDERS, turns.SCHEDULES):
            a, b, c = panel(root, cfg, trials, s, f, o, t, folder, files, replay)
            scores.extend(a)
            systems.extend(b)
            checks.extend(c)
            print(s, f, o, t, len(scores), flush=True)
    require(
        len(checks) == entry["planned"] == 23040
        and len(systems) == 1152
        and len(scores) == 59616
        and sum(c["status"] == "failed" for c in checks) == entry["failed"],
        "Trial count",
    )
    if not replay:
        out.mkdir()
    for filename, table in (
        ("scores.csv", scores),
        ("systems.csv", systems),
        ("models.csv", checks),
    ):
        path = out / filename
        if replay:
            with path.open() as f:
                for row, saved in zip(table, csv.DictReader(f), strict=True):
                    require(
                        row.keys() == saved.keys()
                        and all(k.endswith("_s") or str(v) == saved[k] for k, v in row.items()),
                        "Different table",
                    )
        else:
            write_csv(path, table)
        files[filename] = file_hash(path)
    sources = (
        Path(__file__),
        Path(original.__file__),
        Path(original.ref.__file__),
        ROOT / "scripts/turn_replay.py",
        ROOT / "notes/turn_reference.md",
        ROOT / "notes/turn_failures.md",
    )
    manifest = dict(
        study=entry["id"],
        replay=file_hash(OUT / NAME / "replay.json"),
        files=files,
        sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
    )
    if replay:
        require(json.loads((out / "manifest.json").read_text()) == manifest, "Different manifest")
    else:
        write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
