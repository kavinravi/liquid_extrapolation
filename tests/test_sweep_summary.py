import json
import shutil

import pytest

from scripts.sweep_summary import OUT, index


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
