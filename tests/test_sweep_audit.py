import json
import shutil

import pytest

from scripts import sweep_audit as audit
from study.run import file_hash


def test_width_reference_grid_and_study_references(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "OUT", tmp_path)
    width = tmp_path / "mixing_width" / "manifest.json"
    width.parent.mkdir()
    grid = dict(reference=1024, steps=96, radii=[2**i for i in range(10)])
    width.write_text(json.dumps(grid))
    audit.evidence(width, {}, False)
    width.write_text(json.dumps(grid | dict(reference=512)))
    with pytest.raises(ValueError, match="reference grid"):
        audit.evidence(width, {}, False)
    other = tmp_path / "ordinary" / "manifest.json"
    other.parent.mkdir()
    other.write_text(json.dumps(grid))
    with pytest.raises(ValueError, match="Unknown parent"):
        audit.evidence(other, {}, False)


def test_digest_is_bound_to_plan_report_and_replay(tmp_path):
    root = tmp_path / "study"
    shutil.copytree(audit.OUT / "hybrid_pilot", root)
    result = audit.study(root)
    assert result["replayed"] == result["complete"] == 42
    plan = root / "plan.json"
    original = plan.read_bytes()
    plan.write_text(json.dumps(json.loads(original) | {"schema": 0}))
    with pytest.raises(ValueError, match="Plan changed"):
        audit.study(root)
    plan.write_bytes(original)
    (root / "replay.json").unlink()
    with pytest.raises(ValueError, match="Missing replay"):
        audit.study(root)


def test_sources_and_secondary_evidence(tmp_path, monkeypatch):
    out = tmp_path / "exports"
    private = tmp_path / "local"
    monkeypatch.setattr(audit, "OUT", out)
    monkeypatch.setattr(audit, "LOCAL", private)
    folder = out / "test"
    folder.mkdir(parents=True)
    path = folder / "manifest.json"
    scores = folder / "scores.csv"
    scores.write_text("a,b\n1,2\n")
    held = private / "test/raw/signal"
    held.parent.mkdir(parents=True)
    held.write_bytes(b"example")
    m = dict(study="ref", files={"scores.csv": file_hash(scores), "raw/signal": file_hash(held)})
    path.write_text(json.dumps(m))
    ids = {"ref": "parent"}
    audit.evidence(path, ids, True)
    held.write_bytes(b"changed")
    audit.evidence(path, ids, False)
    with pytest.raises(ValueError, match="signal"):
        audit.evidence(path, ids, True)
    with pytest.raises(ValueError, match="Unknown parent"):
        audit.evidence(path, {}, False)
    scores.write_text("changed")
    with pytest.raises(ValueError, match="scores.csv"):
        audit.evidence(path, ids, False)
    with pytest.raises(ValueError, match="Digest mismatch"):
        audit.sources({"README.md": "wrong"})


def test_confine_evidence_to_its_directory(tmp_path):
    folder = tmp_path / "primary"
    folder.mkdir()
    (folder / "other").symlink_to(tmp_path)
    for unsafe in ("/etc/passwd", "../unrelated", "other/log"):
        with pytest.raises(ValueError, match="Unsafe evidence"):
            audit.child(folder, unsafe)


def test_ml2_export_checks_transcripts_without_claiming_a_local_rescore(tmp_path, monkeypatch):
    folder = tmp_path / "screen"
    shutil.copytree(audit.OUT / "screen", folder)
    monkeypatch.setattr(audit, "OUT", tmp_path)
    monkeypatch.setattr(audit, "LOCAL", tmp_path / "absent")
    assert audit.study(folder, raw=True)["replayed"] == 240
    path = folder / "replay-0.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="Digest mismatch"):
        audit.study(folder)


def test_one_completion_after_a_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "LOCAL", tmp_path)
    root = tmp_path / "run/trials/task/1/gru"
    for i in ("001", "002"):
        (root / f"attempt-{i}").mkdir(parents=True)
    good = root / "attempt-002/record.json"
    good.write_text("{}")
    assert audit.record("run", "task/1/gru") == good
    (root / "attempt-001/record.json").write_text("{}")
    with pytest.raises(ValueError, match="ambiguous"):
        audit.record("run", "task/1/gru")


def test_secondary_receipt_tracks_parent_and_checks_local_raw_if_present(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "OUT", tmp_path)
    monkeypatch.setattr(audit, "LOCAL", tmp_path / "private")
    folder = tmp_path / "volume_replication_scores"
    parent = tmp_path / "volume_replication"
    folder.mkdir()
    parent.mkdir()
    data = {"scores.csv": "ok", "parameters.csv": "coefficients"}
    for name, s in data.items():
        (folder / name).write_text(s)
    sha = {f: file_hash(folder / f) for f in data}
    path = folder / "manifest.json"
    path.write_text(json.dumps(dict(study="ref", files=sha | {"raw/x": "invalid"})))
    sha[path.name] = file_hash(path)
    receipt = dict(
        study="ref",
        archive=parent.name + ".tar.zst",
        archive_sha256="a" * 64,
        transfer_sha256="b" * 64,
        archive_bytes=71,
        transfer_bytes=31,
        verified_files=sha,
    )
    ids = {"ref": parent.name}
    (folder / "ml2.json").write_text(json.dumps(receipt))
    (parent / "ml2.json").write_text(json.dumps(receipt))
    audit.evidence(path, ids, True)
    local = audit.LOCAL / folder.name
    local.mkdir(parents=True)
    with pytest.raises(ValueError, match="raw/x"):
        audit.evidence(path, ids, True)
    (parent / "ml2.json").write_text(json.dumps(receipt | {"archive_bytes": 75}))
    with pytest.raises(ValueError, match="Different archive"):
        audit.evidence(path, ids, False)


def test_pulse_fit_is_bound_to_input_files(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "OUT", tmp_path)
    upstream = tmp_path / "pulse_recovery/manifest.json"
    upstream.parent.mkdir()
    upstream.write_text(json.dumps({"files": {"raw/path": "abc"}}))
    path = tmp_path / "pulse_fit/manifest.json"
    path.parent.mkdir()
    inputs = {"path": "abc"}
    m = dict(upstream_pulses=file_hash(upstream), input_files=inputs)
    path.write_text(json.dumps(m))
    audit.evidence(path, {}, False)
    inputs["path"] = "changed"
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="Different pulse inputs"):
        audit.evidence(path, {}, False)


@pytest.mark.parametrize(
    "suffix,script", [("scores", "evidence_scores"), ("moments", "sign_moments")]
)
def test_sensor_source_and_parent(tmp_path, monkeypatch, suffix, script):
    monkeypatch.setattr(audit, "OUT", tmp_path)
    path = tmp_path / f"evidence_pilot_{suffix}/manifest.json"
    path.parent.mkdir()
    m = dict(study="s", source=file_hash(audit.ROOT / f"scripts/{script}.py"))
    path.write_text(json.dumps(m))
    audit.evidence(path, {"s": "evidence_pilot"}, False)
    with pytest.raises(ValueError, match="Unexpected sensor bank"):
        audit.evidence(path, {"s": "evidence_replication"}, False)
