"""Index the compact reports and verify their identities, table hashes and replay coverage."""

import csv
import json
import math

from harness.plan import jobs
from scripts.compare import write_csv
from src.pilot import ROOT
from study.run import file_hash

OUT = ROOT / "results/sweeps"


def index(report):
    meta = json.loads((report / "study.json").read_text())
    cfg = meta["config"]
    identity = meta["identity"]
    for name, evidence in meta["files"].items():
        if file_hash(report / name) != evidence["sha256"]:
            raise ValueError(f"Report mismatch in {report / name}")

    def table(name):
        with (report / name).open() as f:
            data = list(csv.DictReader(f))
        if len(data) != meta["files"][name]["rows"] or any(r["study_id"] != identity for r in data):
            raise ValueError(f"Wrong study or size in {report / name}")
        return data

    trials = table("trials.csv")
    attempts = table("attempts.csv")

    def key(row):
        return "/".join([row["task"], row["seed"], row["model"]])

    if sorted(k for k, *_ in jobs(cfg)) != sorted(key(r) for r in trials):
        raise ValueError("Wrong trial inventory")
    finished = [r for r in trials if r["status"] == "ok"]
    row = dict(
        run=report.parent.name,
        device="+".join(sorted({r["device"] for r in attempts})),
        tasks=len(cfg["tasks"]),
        models=len(cfg["models"]),
        seeds=len(cfg["seeds"]),
        width=cfg["training"]["width"],
        steps=cfg["training"]["steps"],
        planned=len(trials),
        complete=len(finished),
        fitted=sum("checkpoint" not in cfg["models"][r["model"]] for r in finished),
        loaded=sum("checkpoint" in cfg["models"][r["model"]] for r in finished),
        id_pass=sum(r["id_ok"] == "True" for r in finished),
        attempts=len(attempts),
        failed=sum(r["status"] == "failed" for r in attempts),
        interrupted=sum(r["status"] == "interrupted" for r in attempts),
        tokens=sum(int(r["tokens"] or 0) for r in attempts),
        labels=sum(int(r["labels"] or 0) for r in attempts),
        id=identity,
        report_sha256=file_hash(report / "study.json"),
    )
    records, failures = [], []
    for path in sorted(report.parent.glob("replay*.json")):
        replay = json.loads(path.read_text())
        if not replay["records"] or replay["scripts"] != {
            p.name: file_hash(p) for p in (ROOT / "harness").glob("*.py")
        }:
            raise ValueError(f"Missing records or different replay source in {path}")
        records.extend(replay["records"])
        if "nonfinite" in replay:
            if replay["source"] != file_hash(ROOT / "scripts/latent_replay.py"):
                raise ValueError(f"Different failure replay source in {path}")
            failures.extend(replay["nonfinite"])
        if "shape_failures" in replay:
            if replay["source"] != file_hash(ROOT / "scripts/vote_replay.py"):
                raise ValueError(f"Different shape replay source in {path}")
            failures.extend(replay["shape_failures"])
        if "order_failures" in replay:
            if row["run"] != "settings_pilot" or replay["source"] != file_hash(
                ROOT / "scripts/settings_replay.py"
            ):
                raise ValueError(f"Different row-order replay source in {path}")
            failures.extend(replay["order_failures"])
    if records:
        failed = [r for r in trials if r["status"] == "failed"]
        expected_failures = [
            key(r)
            for r in failed
            if row["run"] in ("vote_replication", "settings_pilot")
            or r["failure"].startswith("FloatingPointError: Nonfinite predictions for ")
        ]
        if sorted(r["key"] for r in failures) != sorted(expected_failures):
            raise ValueError(f"Wrong failure replay coverage in {report}")
        errors = {key(r): r["failure"] for r in failed}
        for r in failures:
            expected = "failed_predictions/" + r["key"].replace("/", "-") + ".npz"
            if row["run"] == "settings_pilot":
                from scripts.settings_replay import recognized

                task, _, arm = r["key"].split("/")
                checks = r["checks"]
                splits = {
                    "id",
                    "outside",
                    "joint",
                    "mild",
                    "far",
                    "split",
                    "release",
                    "exact",
                    "time",
                }
                if task in ("settings_blind", "settings_open"):
                    splits.update(("opposite", "neutral"))
                if (
                    r["saved"] != expected
                    or r["error"] != errors[r["key"]]
                    or not recognized(arm, r["error"])
                    or len(checks) != 2 * len(splits)
                    or {(c["split"], c["bits"]) for c in checks}
                    != {(s, b) for s in splits for b in (32, 64)}
                    or not any(c["bad"] for c in checks if c["bits"] == 32)
                    or any(
                        not 0 <= c[k] < math.inf
                        for c in checks
                        for k in ("maximum", "single", "rmse")
                    )
                ):
                    raise ValueError(f"Different row-order failure in {report}")
                continue
            if row["run"] == "vote_replication":
                from scripts.vote_replay import shape_failure

                checks = r["checks"]
                if (
                    r["saved"] != expected
                    or r["error"] != errors[r["key"]]
                    or not shape_failure(r["key"].split("/")[-1], r["error"])
                    or len(checks) != 72
                    or len({(c["split"], c["bits"], c["check"]) for c in checks}) != 72
                    or any(
                        not (0 <= c["flips"] <= c["positions"] and 0 <= c["maximum"] < math.inf)
                        for c in checks
                    )
                ):
                    raise ValueError(f"Different shape failure in {report}")
                continue
            if (
                r["saved"] != expected
                or not r["bad"]
                or min(r["bad"].values()) < 1
                or errors[r["key"]]
                != "FloatingPointError: Nonfinite predictions for " + next(iter(r["bad"]))
            ):
                raise ValueError(f"Different failure in {report}")
        if any(
            "error" in r
            or "check_error" in r
            or not r.get("checks")
            or r["study"] != identity
            or r["arm"] != r["key"].split("/")[-1]
            or r["values"] < 1
            or r["metrics"] < 1
            or r["flips"] != 0
            or not math.isfinite(r["max_abs"])
            or r["max_abs"] < 0
            for r in records
        ):
            raise ValueError(f"Failed replay or checks in {report}")
        if sorted(r["key"] for r in records) != sorted(key(r) for r in finished) or (
            len({r["record"] for r in records}) != len(records)
        ):
            raise ValueError(f"Wrong replay coverage in {report}")
        raw = ROOT / "results/local" / row["run"]
        if (raw / "manifest.json").is_file():
            for r in failures:
                if file_hash(raw / r["saved"]) != r["sha256"]:
                    raise ValueError(f"Failure predictions changed in {report}")
            hashes = {r["key"]: r["record"] for r in records + failures}
            for r in finished + failed:
                if key(r) not in hashes:
                    continue
                folder = raw / "trials" / key(r) / f"attempt-{int(r['attempt']):03}"
                if file_hash(folder / "record.json") != hashes[key(r)]:
                    raise ValueError(f"Replay has different input for {folder}")
        row.update(
            replayed=len(records),
            failures_reproduced=len(failures),
            values=sum(r["values"] for r in records),
            max_abs=max(r["max_abs"] for r in records),
            flips=sum(r["flips"] for r in records),
        )
    return row


def main():
    rows = [
        index(p.parent)
        for p in sorted(OUT.glob("*/report/study.json"))
        if p.parent.parent.name != "private"
    ]
    write_csv(OUT / "index.csv", rows)
    print(
        {
            k: sum(r.get(k, 0) for r in rows)
            for k in (
                "planned",
                "complete",
                "fitted",
                "loaded",
                "id_pass",
                "attempts",
                "tokens",
                "labels",
                "replayed",
                "failures_reproduced",
                "values",
                "flips",
            )
        }
    )


if __name__ == "__main__":
    main()
