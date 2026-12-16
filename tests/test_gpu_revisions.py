"""Verify evidence coverage while keeping the compact copy independent of Git."""

import csv
import json

import pytest

from scripts import gpu_revisions as g


def test_direct_before_backup():
    rows = [("first", "t1", {"backup": "a"}), ("next", "t2", {"main": "a"})]
    expected = {"main": "hash"}
    objects = {"hash": "a"}
    backups = {"hash": "backup"}
    assert g.locate(expected, objects, backups, rows) == ("next", "t2", {})
    assert g.locate(expected, objects, backups, rows[:1]) == (
        "first",
        "t1",
        {"main": "backup"},
    )
    assert g.locate(expected, {}, backups, rows) == ("", "", {})
    assert g.locate({"main": "hash", "other": "hash"}, objects, {}, rows) == (
        "",
        "",
        {},
    )


def test_replay_source_agreement():
    files = g.read(g.RESULTS / "study" / "replay.json.xz")["verified"]
    names, archive = g.replay(files)
    assert "harness/report.py" in names and archive == "harness5"
    with pytest.raises(ValueError):
        g.replay(files[:-1])
    with pytest.raises(ValueError):
        g.replay([files[0], *files[1:3], {"scripts": {}}])


def test_compute_links():
    saved = list(g.records(True))
    with (g.OUT / "studies.csv").open() as f:
        ledger = list(csv.DictReader(f))
    assert [(row["study"], row["worker_h"]) for row in saved] == [
        (r["study"], r["worker_h"]) for r in ledger
    ]
    assert len({(r["source"], r["study"]) for r in saved}) == len(saved)
    for r in saved:
        if r["scope"] == "plan":
            assert r["study_id"] and r["config_sha256"]
        if r["timing"] == "remote":
            assert r["ml2_package"] and not r["commit"]
        else:
            assert r["commit"] and r["committed_at"]
        assert isinstance(json.loads(r["restore"]), dict)
