"""Read-only audit of the post-release studies. Add --raw to rescore local artifacts."""

import argparse
import io
import json
import re
from contextlib import contextmanager, redirect_stdout
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness import TASKS
from harness.plan import digest
from harness.report import report
from harness.storage import read_record, require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash

LOCAL = ROOT / "results/local"
ARCHIVES = {
    "early/__init__.py": "early.py.txt",
    "scripts/ml2_telemetry.py": "ml2_telemetry.py.txt",
    "notes/response_rule.md": "response_rule.md.txt",
    "passive/__init__.py": "rearrangement/passive.py.txt",
    "scripts/action_shortest.py": "action_shortest/action_shortest.py.txt",
    "scripts/projective_search.py": "action_shortest/projective_search.py.txt",
    "scripts/cached_cost.py": "cached_check/cached_cost.py.txt",
    "scripts/coordinates.py": "deformation_pilot_scores/coordinates.py.txt",
    "latent/__init__.py": "latent_pilot/latent.py.txt",
    "scripts/latent_scores.py": "latent_retry_scores/latent_scores.py.txt",
}


def load(path):
    return json.loads(path.read_text())


def child(folder, name):
    path = folder / name
    require(
        not Path(name).is_absolute() and path.resolve().is_relative_to(folder.resolve()),
        f"Unsafe evidence path {name}",
    )
    return path


def check(path, sha):
    require(path.is_file() and file_hash(path) == sha, f"Digest mismatch or missing file {path}")


def sources(hashes):
    for name, sha in hashes.items():
        path = child(ROOT, name)
        if name in ARCHIVES and file_hash(path) != sha:
            path = OUT / ARCHIVES[name]
        check(path, sha)


@contextmanager
def tasks(first):
    if first in TASKS:
        yield
    elif first.startswith("single_challenge_"):
        from challenge import installed

        with installed():
            yield
    elif "_probe_" in first:
        from research.evaluate import install

        with patch.dict(TASKS):
            install()
            yield
    else:
        provider = {
            "silverbox": "silverbox.evaluate",
            "drive": "ced",
            "sparse": "multirate",
            "lifting": "lifting",
            "delay": "delay",
            "volume": "volume",
            "exposure": "exposure",
            "cadence": "cadence",
            "plant": "plants",
            "schedule": "scheduling",
            "array": "transients",
            "response": "responses",
            "retro": "retrofits",
            "settle": "settling",
            "span": "spans",
            "probe": "probes",
            "modes": "switchpaths",
            "buffer": "workload",
            "charge": "capacitance",
            "peak": "latching",
            "ring": "rings",
            "stick": "stiction",
            "cohort": "cohorts",
            "regrid": "regrid",
            "share": "shares",
            "flux": "flux",
            "twin": "twins",
            "joint": "joint",
            "ranking": "ranking",
            "early": "early",
            "retrain": "budgets",
            "extend": "budgets",
            "commission": "commission",
            "held": "dwell",
            "responsecurve": "chains",
            "gap": "differentials",
            "course": "curricula",
            "blend": "blends",
            "pulse": "voltages",
            "context": "contexts",
            "mixsensor": "observables",
            "align": "alignment",
            "phase": "phase",
            "keyed": "keyed",
            "recall": "recall",
            "settings": "settings",
            "conditional": "conditional",
            "signed": "signed",
            "surfaces": "surfaces",
            "orbits": "orbits",
            "torus": "torus",
            "turns": "turns",
            "readouts": "readouts",
            "planar": "planar",
            "retiming": "retiming",
            "motifs": "motifs",
            "encoders": "encoders",
            "mixing": "mixing",
            "impact": "impact",
            "curves": "curves",
            "attitude": "attitude",
            "evidence": "sensor" if first == "evidence_turn" else "evidence",
            "feature": "interactions"
            if first in ("feature_twist", "feature_even", "feature_single")
            else "curved"
            if first in ("feature_local", "feature_poly")
            else "feature",
            "pulses": "displacements",
            "exchange": "exchange",
            "interference": "interference",
            "fixed": "fractional",
            "kick": "resonance",
            "latent": "latent",
            "order": "orders",
            "clock": "aliasing",
            "plain": "deformations",
            "sensor": "deformations",
            "twist": "deformations",
        }
        with import_module(provider[first.split("_")[0].rstrip("0123456789")]).installed():
            yield


def receipt_for(folder, identity, archive, transfer, expected):
    receipt = load(folder / "ml2.json")
    require(
        receipt["study"] == identity
        and receipt["archive"] == archive + ".tar.zst"
        and all(
            re.fullmatch("[0-9a-f]{64}", receipt[tag + "_sha256"]) and receipt[tag + "_bytes"] > 0
            for tag in ("transfer", "archive")
        ),
        f"Invalid ml2 archive metadata in {folder}",
    )
    require(set(receipt["verified_files"]) == expected, f"Wrong ml2 files in {folder}")
    for name, sha in receipt["verified_files"].items():
        check(child(folder, name), sha)
    compact = OUT / "private" / (transfer + ".tar.xz")
    if compact.exists():
        check(compact, receipt["transfer_sha256"])
        require(compact.stat().st_size == receipt["transfer_bytes"], "Wrong transfer size")
    return receipt


def check_remote(folder, identity):
    expected = {"plan.json", "report/study.json", *(f"replay-{i}.json" for i in range(4))}
    receipt_for(folder, identity, folder.name, folder.name, expected)
    for i in range(4):
        replay = load(folder / f"replay-{i}.json")
        require(
            (replay["device"], replay["shards"], replay["shard"]) == ("cuda", 4, i),
            f"Wrong replay shard in {folder}",
        )


def study(folder, raw=False):
    plan = load(folder / "plan.json")
    identity = plan.pop("identity")
    require(digest(plan) == identity, f"Plan changed in {folder}")
    sources(plan["sources"])
    published = load(folder / "report/study.json")
    require(
        identity == published["identity"] and published["config"] == plan["config"],
        f"Plan and report disagree in {folder}",
    )
    for name in published["files"]:
        child(folder / "report", name)
    row = index(folder / "report")
    require(row.get("replayed", 0) == row["complete"], f"Missing replay in {folder}")
    if row["device"] == "cuda":
        if folder.name == "early_serialization":
            # All trials stopped in the score writer. The retry has its own replay.
            require(
                row["failed"] == row["planned"] == row["attempts"] == 64
                and not row["complete"]
                and not any(folder.glob("replay*.json")),
                "Unexpected status for the failed validation run",
            )
            receipt_for(folder, identity, folder.name, folder.name, {"plan.json", "report/study.json"})
        else:
            check_remote(folder, identity)
        if raw and not (LOCAL / folder.name).exists():
            return row
    if raw:
        # The frozen adapter runs reuse the source task name for checkpoint paths.
        config = plan["config"]
        first = config["tasks"][0]
        if any(v.get("factory") == "retrofits:Graft" for v in config["models"].values()):
            first = "retro_" + first
        if any(v.get("factory") == "spans:Span" for v in config["models"].values()):
            first = "span_" + first
        with (
            TemporaryDirectory() as tmp,
            tasks(first),
            redirect_stdout(io.StringIO()),
        ):
            report(LOCAL / folder.name, tmp)
            require(load(Path(tmp) / "study.json") == published, f"Raw rescore changed {folder}")
    return row


def evidence(path, ids, raw):
    m = load(path)
    folder = path.parent
    local = LOCAL / folder.relative_to(OUT)
    sources(m.get("sources", {}))
    if "prior_cost" in m:
        parent = "observed_cost" if folder.name == "corrections" else "observed_check"
        check(OUT / parent / "manifest.json", m["prior_cost"])
    timing_exports = {
        "observed_cost": "observed_results",
        "corrections": "correction_results",
        "filter_cost": "filter_results",
    }
    if folder.name in timing_exports:
        transfer = timing_exports[folder.name]
        receipt_for(folder, file_hash(path), folder.name, transfer, {path.name, "scores.csv"})
        if raw and not local.exists():
            print("Checked ml2 timing export", folder.name, flush=True)
            raw = False
    if folder.name in ("passive_pilot", "passive_replication"):
        from scripts.passive_scores import compare

        pilot = folder.name == "passive_pilot"
        bank = OUT / ("exposure_pilot_banks" if pilot else "exposure_banks")
        compare(folder, bank)
        if raw and not pilot:
            from scripts.study_audit import verify_data
            import csv

            with (folder / "banks.csv").open() as f:
                keys = {(r["task"], r["seed"], r["split"]): r["key"] for r in csv.DictReader(f)}
            root = LOCAL / "passive_inputs"
            seen = {}
            for summary in root.glob("exposure_*.json"):
                task, seed = summary.stem.split("-")
                data = load(summary)
                for split, item in data.items():
                    require(keys.pop((task, seed, split)) == item["key"], "Changed training bank")
                verify_data(root, data, seen)
            require(not keys, "Missing training banks")
    if path.name == "proofs.json":
        m["study"] = m["study_id"]
        check(folder / "scores.csv", m["scores"])
        if folder.name == "sparse_pilot":
            local = LOCAL / "pilot-actions"
            if raw:
                check(local / path.name, file_hash(path))
    if "upstream_pulses" in m:
        upstream = OUT / "pulse_recovery/manifest.json"
        check(upstream, m["upstream_pulses"])
        inputs = load(upstream)["files"]
        for name, sha in m["input_files"].items():
            require(inputs["raw/" + name] == sha, f"Different pulse inputs in {folder}")
    if "source" in m:
        script = "time_gates" if folder.name == "gate_intervals" else folder.name
        parent, _, suffix = folder.name.rpartition("_")
        if parent in {
            "evidence_pilot",
            "evidence_replication",
            "innovation_pilot",
            "innovation_replication",
        } and suffix in {
            "scores",
            "moments",
        }:
            require(ids.get(m["study"]) == parent, f"Unexpected sensor bank in {folder}")
            script = "evidence_scores" if suffix == "scores" else "sign_moments"
        check(ROOT / "scripts" / (script + ".py"), m["source"])
    for key, target in {
        "upstream": OUT / "clock_queries/manifest.json",
        "calibration": OUT / "shear_calibration/manifest.json",
        "displacement_scores": OUT
        / (folder.name.removesuffix("_precision") + "_scores")
        / "scores.csv",
        "timing_reference": OUT
        / ("rollout_check2" if folder.name.startswith("cached_check") else "rollout_cost")
        / "manifest.json",
        "forecasts": OUT / (folder.name.removesuffix("_scores") + "_forecast") / "manifest.json",
        "scoring": ROOT / "scripts/alias_scores.py",
        "rate_source": OUT / (folder.name.removesuffix("_depth") + "_scores/manifest.json"),
        "interruption": folder / "interruption.json",
        "original": OUT / (folder.name.removesuffix("_recheck") + "_twins/scores.csv"),
    }.items():
        if key in m:
            check(target, m[key])
    if folder.name == "mixing_width":
        from scripts.mixing_width import RADII, REF, STEPS

        # This calculation's reference is a Fourier grid radius, not a parent run.
        require(
            m.pop("reference", None) == REF
            and m.get("steps") == STEPS
            and m.get("radii") == list(RADII),
            "Unexpected reference grid",
        )
    for sid in [m[k] for k in ("study", "reference") if k in m] + list(
        m.get("studies", {}).values()
    ):
        require(sid in ids, f"Unknown parent in {folder}")
    remote = {
        "graft_timing": ("graft_rep_high", "graft_timing"),
        "rollout_cost": ("hybrid_sweep", "rollout_results"),
        "cached_retry": ("hybrid_sweep", "cached_results"),
        "volume_replication_scores": ("volume_replication", "volume_results"),
        "action-exec": ("action_sweep", "action_results"),
        "action_weights": ("action_sweep", "weight_results"),
        "action_transfer": ("action_sweep", "transfer_results"),
        "vote_replication_scores": ("vote_replication", "vote_results"),
        "exposure_replication_scores": ("exposure_replication", "exposure_results"),
        "cadence_replication_scores": ("cadence_replication", "cadence_results"),
        "displacement_replication_scores": ("displacement_replication", "displacement_results"),
        "exchange_replication_scores": ("exchange_replication", "exchange_results"),
        "interference_replication_scores": ("interference_replication", "interference_results"),
        "interference_replication_depth": ("interference_replication", "interference_passes"),
        "feature_replication_scores": ("feature_replication", "feature_results"),
        "harmonic_replication_scores": ("harmonic_replication", "harmonic_results"),
        "displacement_replication_precision": (
            "displacement_replication",
            "displacement_precision_results",
        ),
        "embedding_replication": ("exposure_replication", "embedding_results"),
        "exposure_banks": ("exposure_replication", "exposure_banks"),
    }
    if folder.name in remote:
        parent, transfer = remote[folder.name]
        require(ids[m["study"]] == parent, f"Unexpected ml2 parent in {folder}")
        separate = folder.name in (
            "graft_timing",
            "rollout_cost",
            "cached_retry",
            "action_transfer",
            "displacement_replication_precision",
        )
        public = {path.name, "scores.csv"}
        if folder.name in (
            "volume_replication_scores",
            "vote_replication_scores",
            "feature_replication_scores",
            "harmonic_replication_scores",
        ):
            public.add("parameters.csv")
        receipt = receipt_for(
            folder, m["study"], folder.name if separate else parent, transfer, public
        )
        if not separate:
            source = load(OUT / parent / "ml2.json")
            for field in ("archive_sha256", "archive_bytes"):
                require(source[field] == receipt[field], f"Different archive in {folder}")
        if raw and not local.exists():
            print("Checked ml2 secondary export", folder.name, flush=True)
            raw = False
    if "replay" in m:
        check(OUT / ids[m["study"]] / "replay.json", m["replay"])
    for name, sha in m.get("files", m.get("logs", {})).items():
        private = name.startswith("raw/") or name == "measurements.npz"
        if not private:
            check(child(folder, name), sha)
        if raw and (private or (local / "manifest.json").exists()):
            check(child(local, name), sha)
    if raw:
        if (local / "manifest.json").exists():
            check(local / "manifest.json", file_hash(path))
        for name, sha in m.get("raw", {}).items():
            check(child(local / "raw", name), sha)
        for seed, sha in m.get("training_records", {}).items():
            check(record(ids[m["study"]], f"kick_nonlinear/{seed}/gru"), sha)


def record(name, key):
    files = list(child(LOCAL / name / "trials", key).glob("attempt-*/record.json"))
    require(len(files) == 1, f"Missing or ambiguous completed record for {name}/{key}")
    return files[0]


def links(ids, raw):
    for path in sorted(OUT.glob("*_references.json")):
        hashes = load(path)
        sources(hashes["public"])
        if raw:
            sources(hashes["private"])
    for name in ("boundary/hashes", "sparse_pilot/observation_hashes", "sparse_pilot/integers"):
        sources(load(OUT / (name + ".json")))
    for folder, script, key in (
        ("drive_scores", "drive_verify", "inputs"),
        ("multirate_scores", "multirate_verify", "scores"),
        ("silver_official", "silver_verify", "scores"),
    ):
        d = load(OUT / folder / "independent.json")
        check(ROOT / f"scripts/{script}.py", d["source"])
        check(OUT / folder / "scores.csv", d[key])
    d = load(OUT / "silver_pilot/references.json")
    check(ROOT / "scripts/circuit_reference.py", d["source"])
    check(OUT / "silver_pilot/references.csv", d["references.csv"])
    if not raw:
        return
    check(LOCAL / "silver_references/arrays.npz", d["arrays.npz"])
    weights = load(OUT / "calibration/weights.json")
    require(ids[weights["study"]] == "time_input", "Unexpected calibration source")
    for name, sha in weights["files"].items():
        check(child(LOCAL / "calibrated_weights", name), sha)
    for path in OUT.glob("*/paired_banks.json"):
        d = load(path)
        for trial, sha in d["records"].items():
            name, key = trial.split("/", 1)
            require(name in ids.values(), f"Unknown bank {name}")
            p = record(name, key)
            check(p, sha)
            require(
                read_record(p)["data"] == d["banks"][key.rsplit("/", 1)[0]], f"Different bank {p}"
            )
    for key, d in load(OUT / "latent_retry/comparison.json").items():
        for name, field in (("latent_pilot", "before"), ("latent_retry", "after")):
            p = record(name, key)
            check(p, d[field])
            files = read_record(p)["files"]
            require(
                files["weights.pt"] == d["weights"]
                and files.get("predictions.npz") == d["outputs"],
                f"Inconsistent retry {p}",
            )


def run(raw):
    configure()
    rows = []
    for folder in sorted(
        p.parent.parent
        for p in OUT.glob("*/report/study.json")
        if p.parent.parent.name != "private"
    ):
        rows.append(study(folder, raw))
        if raw:
            label = "Rescored" if (LOCAL / folder.name).exists() else "Checked ml2 export"
            print(label, folder.name, flush=True)
    ids = {row["id"]: row["run"] for row in rows}
    require(len(ids) == len(rows), "Duplicated study")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "index.csv"
        write_csv(path, rows)
        check(OUT / "index.csv", file_hash(path))
    manifests = [p for p in OUT.rglob("manifest.json") if "private" not in p.parts]
    manifests.extend(OUT.glob("*/proofs.json"))
    for path in manifests:
        evidence(path, ids, raw)
    links(ids, raw)
    print(
        f"{len(rows)} studies, {sum(r['attempts'] for r in rows)} attempts, "
        f"{len(manifests)} secondary manifests. Local raw rescore {raw}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true")
    run(parser.parse_args().raw)
