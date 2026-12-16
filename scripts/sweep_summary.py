"""Index the compact reports and verify their identities, table hashes and replay coverage."""

import csv
import hashlib
import json
import lzma
import math

from harness.plan import jobs
from scripts.compare import write_csv
from src.pilot import ROOT
from study.run import file_hash

OUT = ROOT / "results/sweeps"
CURVES = ("curves_pilot", "curves_replication", "velnorm_pilot", "velnorm_replication")


def open_metrics(report, mode="rt"):
    # The full 23,040-run metrics export exceeds the per-file GitHub limit.
    packed = report / "metrics.csv.xz"
    return lzma.open(packed, mode) if packed.exists() else (report / "metrics.csv").open(mode)


def index(report):
    meta = json.loads((report / "study.json").read_text())
    cfg = meta["config"]
    identity = meta["identity"]
    for name, evidence in meta["files"].items():
        if name == "metrics.csv" and (report / "metrics.csv.xz").exists():
            with open_metrics(report, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != evidence["sha256"]:
                    raise ValueError(f"Report mismatch in {report / 'metrics.csv.xz'}")
            if not (report / name).exists():
                continue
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
        if "numerical_failures" in replay:
            if row["run"] != "harmonic_replication" or replay["source"] != file_hash(
                ROOT / "scripts/harmonic_replay.py"
            ):
                raise ValueError(f"Different numerical replay source in {path}")
            failures.extend(replay["numerical_failures"])
        if "nonfinite" in replay:
            if replay["source"] != file_hash(ROOT / "scripts/latent_replay.py"):
                raise ValueError(f"Different failure replay source in {path}")
            failures.extend(replay["nonfinite"])
        if "shape_failures" in replay:
            if replay["source"] != file_hash(ROOT / "scripts/vote_replay.py"):
                raise ValueError(f"Different shape replay source in {path}")
            failures.extend(replay["shape_failures"])
        if "mixing_failures" in replay:
            if row["run"] != "mixing_replication" or replay["source"] != file_hash(
                ROOT / "scripts/mixing_replay.py"
            ):
                raise ValueError(f"Different field replay source in {path}")
            failures.extend(replay["mixing_failures"])
        if "curves_failures" in replay:
            if (
                row["run"] not in CURVES
                or replay["source"] != file_hash(ROOT / "scripts/curves_replay.py")
                or replay["diagnostic_source"] != file_hash(ROOT / "scripts/mixing_replay.py")
            ):
                raise ValueError(f"Different curve replay source in {path}")
            failures.extend(replay["curves_failures"])
        if "order_failures" in replay:
            script = {"settings_pilot": "settings", "turn_replication": "turn"}.get(row["run"])
            if not script or replay["source"] != file_hash(ROOT / f"scripts/{script}_replay.py"):
                raise ValueError(f"Different row-order replay source in {path}")
            failures.extend(replay["order_failures"])
    if records:
        failed = [r for r in trials if r["status"] == "failed"]
        expected_failures = [
            key(r)
            for r in failed
            if row["run"]
            in ("vote_replication", "settings_pilot", "turn_replication", "harmonic_replication")
            or row["run"] in ("mixing_replication", *CURVES)
            or r["failure"].startswith("FloatingPointError: Nonfinite predictions for ")
        ]
        if sorted(r["key"] for r in failures) != sorted(expected_failures):
            raise ValueError(f"Wrong failure replay coverage in {report}")
        errors = {key(r): r["failure"] for r in failed}
        for r in failures:
            expected = "failed_predictions/" + r["key"].replace("/", "-") + ".npz"
            if row["run"] in ("mixing_replication", *CURVES):
                if row["run"] == "mixing_replication":
                    from scripts.mixing_replay import check_failure
                elif row["run"].startswith("velnorm_"):
                    from scripts.velnorm_replay import check_failure
                else:
                    from scripts.curves_replay import check_failure

                if r["saved"] != expected:
                    raise ValueError("Unexpected diagnostic path")
                check_failure(r, errors[r["key"]])
                continue
            if row["run"] == "harmonic_replication":
                from scripts.harmonic_replay import GRAD, LOSS, PRED

                trial = next(t for t in failed if key(t) == r["key"])
                error = errors[r["key"]]
                if r["saved"] != expected or r["error"] != error or trial["attempt"] != "1":
                    raise ValueError(f"Different failure record in {report}")
                if not error.startswith(PRED):
                    if not (
                        (error.startswith(GRAD) or error == LOSS + trial["attempted"])
                        and r["attempted"] == int(trial["attempted"]) == int(trial["updates"]) + 1
                        and r["tokens"] == int(trial["tokens"])
                        and len(r["trace"]) == 64
                    ):
                        raise ValueError(f"Different training failure in {report}")
                    continue
            if row["run"] in ("settings_pilot", "turn_replication"):
                task, _, arm = r["key"].split("/")
                checks = r["checks"]
                if row["run"] == "turn_replication":
                    from scripts.turn_replay import recognized
                    from turns import SPLITS

                    splits = set(SPLITS[1:])
                    if set(r["metrics"]) != splits or any(
                        not math.isclose(c["rmse"], r["metrics"][c["split"]]["rmse"], rel_tol=1e-12)
                        for c in checks
                        if c["bits"] == 32
                    ):
                        raise ValueError("Changed supplementary predictions")
                else:
                    from scripts.settings_replay import recognized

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
                if (
                    row["run"] == "turn_replication"
                    and file_hash((raw / r["saved"]).with_suffix("") / "predictions.npz")
                    != r["predictions"]
                ):
                    raise ValueError("Supplementary prediction file changed")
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
