import json
import lzma
import shutil

import pytest

from scripts.sweep_summary import OUT, index, open_metrics


def test_compressed_metrics_checked_against_original_digest(tmp_path):
    source = OUT / "stage_check/report"
    report = tmp_path / "report"
    shutil.copytree(source, report, ignore=shutil.ignore_patterns("metrics.csv"))
    original = (source / "metrics.csv").read_bytes()
    packed = report / "metrics.csv.xz"
    packed.write_bytes(lzma.compress(original))
    assert index(report)["complete"] == 96
    with open_metrics(report) as stream:
        assert stream.readline().strip() == original.splitlines()[0].decode()
    (report / "metrics.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Report mismatch"):
        index(report)
    (report / "metrics.csv").write_bytes(original)
    packed.write_bytes(lzma.compress(b"changed"))
    with pytest.raises(ValueError, match="metrics.csv.xz"):
        index(report)


def test_replay_coverage_and_status(tmp_path):
    source = OUT / "stage_check"
    report = tmp_path / "report"
    shutil.copytree(source / "report", report)
    replay = json.loads((source / "replay.json").read_text())
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(replay))
    result = index(report)
    assert result["replayed"] == result["fitted"] == 96
    assert result["loaded"] == 0
    for change in ({"error": "bad"}, {"check_error": "failed"}, {"max_abs": float("nan")}):
        records = replay["records"]
        bad = replay | {"records": [records[0] | change, *records[1:]]}
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="Failed replay"):
            index(report)
    replay["records"].pop()
    path.write_text(json.dumps(replay))
    with pytest.raises(ValueError, match="coverage"):
        index(report)


def test_failure_counts_and_replay_details(tmp_path):
    source = OUT / "latent_retry"
    report = tmp_path / "report"
    shutil.copytree(source / "report", report)
    replay = json.loads((source / "replay.json").read_text())
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(replay))
    assert index(report)["failures_reproduced"] == 1
    replay["nonfinite"][0]["bad"] = {"near": 3}
    path.write_text(json.dumps(replay))
    with pytest.raises(ValueError, match="Different failure"):
        index(report)
    replay["nonfinite"].clear()
    path.write_text(json.dumps(replay))
    with pytest.raises(ValueError, match="coverage"):
        index(report)


def test_curve_failures_stay_disqualified_and_verified(tmp_path):
    source = OUT / "curves_pilot"
    folder = tmp_path / source.name
    report = folder / "report"
    shutil.copytree(source / "report", report)
    replay = json.loads((source / "replay-0.json").read_text())
    path = folder / "replay-0.json"
    path.write_text(json.dumps(replay))
    info = index(report)
    assert info["replayed"] == info["complete"] == 113
    assert info["failures_reproduced"] == info["failed"] == 13
    item = replay["curves_failures"][0]
    for check in item["checks"]:
        check["solo_bad"] = 0
    path.write_text(json.dumps(replay))
    with pytest.raises(ValueError, match="Failure diagnostic"):
        index(report)
