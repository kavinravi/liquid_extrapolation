import copy
import json
import shutil

import numpy as np
import pytest
from torch import nn

from harness.plan import assignment, describe, load_config, manifest, resolve_config
from harness.replay import compare
from harness.report import report, summarize
from harness.runner import run
from harness.storage import audit
from study.run import file_hash


def config(**fields):
    return resolve_config(
        dict(
            tasks=["register"],
            models=dict(base="swiglu", external="examples.plugins:recurrent"),
            baseline="base",
            seeds=[19, 32],
            case_seed=7777,
            eval_size=6,
            eval_batch=4,
            training=dict(width=8, steps=3, batch_size=4, warmup=1),
        )
        | fields
    )


@pytest.mark.parametrize(
    "fields",
    [
        dict(tasks=["oops"]),
        dict(models={"a": "gru"}),
        dict(models={"base": "swiglu", "../hidden": "gru"}),
        dict(seeds=[1, 1]),
        dict(seeds=[True]),
        dict(eval_size=0),
        dict(typo=42),
        dict(training=dict(step=8)),
        dict(training=dict(width=10)),
        dict(training=dict(steps=1, warmup=8)),
        dict(training=dict(clip=float("nan"))),
        dict(models={"base": {"builtin": "gru", "factory": "x:y"}}),
        dict(models={"base": {"builtin": "gru", "checkpoint": "{task.__class__}"}}),
        dict(tasks=["parwh"], eval_size=5),
        dict(tasks=["permutation"], models={"base": "bad"}),
    ],
)
def test_bad_config_fails_before_running(fields):
    with pytest.raises(ValueError):
        config(**fields)


def test_rejects_duplicate_config_keys(tmp_path):
    file = tmp_path / "config.json"
    file.write_text('{"seeds":[1],"seeds":[2]}')
    with pytest.raises(ValueError, match="Duplicate"):
        load_config(file)


def test_run_pairing_shard_merge_resume_and_tamper_detection(tmp_path):
    seeds = [next(s for s in range(100) if assignment("register", s, 2) == i) for i in (0, 1)]
    cfg = config(seeds=seeds)
    assert describe(cfg)["train_tokens"] == 4 * 3 * 4 * 24
    assert "examples/plugins.py" in manifest(cfg)["sources"]
    assert run(cfg, tmp_path, shard=1, shards=2) == 0
    meta, r = audit(tmp_path)
    assert [v["status"] for v in r].count("missing") == 2
    assert not summarize(meta, r)["paired"][0]["complete"]
    assert run(cfg, tmp_path, shard=0, shards=2) == 0
    assert report(tmp_path)
    assert (tmp_path / "report/summary.csv").exists()
    _, r = audit(tmp_path)
    assert len({v["data"]["id"]["key"] for v in r}) == 1
    assert len({v["data"]["train"]["key"] for v in r}) == 2
    assert len({v["trial"] for v in r}) == 4
    assert all(v["tokens"] == v["labels"] == 288 for v in r)
    artifacts = {p: file_hash(p) for p in tmp_path.rglob("*.npz")}
    assert run(cfg, tmp_path, resume=True) == 0
    assert artifacts == {p: file_hash(p) for p in tmp_path.rglob("*.npz")}
    with pytest.raises(ValueError, match="Existing"):
        run(cfg, tmp_path)
    with pytest.raises(ValueError, match="changed"):
        run(cfg | dict(eval_size=12), tmp_path, resume=True)
    f = next(tmp_path.rglob("predictions.npz"))
    f.write_bytes(f.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="hash"):
        audit(tmp_path)
    with pytest.raises(ValueError, match="hash"):
        run(cfg, tmp_path, resume=True)


def test_checkpoint_only_evaluation_and_missing_source(tmp_path):
    first = tmp_path / "train"
    cfg = config(
        tasks=["single_even12"], models={"base": {"cell": "examples.plugins:Decay"}}, seeds=[1]
    )
    assert run(cfg, first) == 0
    weights = next(first.rglob("weights.pt"))
    saved = audit(first)[1][0]
    assert saved["labels"] == 12
    static = copy.deepcopy(cfg)
    static["models"]["base"]["checkpoint"] = str(weights)
    second = tmp_path / "score"
    assert describe(static)["train_tokens"] == 0
    assert run(static, second) == 0
    r = audit(second)[1][0]
    assert saved["metrics"] == r["metrics"] and r["tokens"] == 0
    assert r["input_checkpoint"] == file_hash(weights)
    assert "train" not in r["data"] and not list(second.rglob("training.npy"))
    weights.write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        run(static, second, resume=True)


def test_repeated_checkpoint_seeds_are_descriptive_only(tmp_path):
    cfg = config()
    trained = tmp_path / "trained"
    assert run(cfg, trained) == 0
    for name, spec in cfg["models"].items():
        spec["checkpoint"] = str(
            trained / f"trials/register/{{seed}}/{name}/attempt-001/weights.pt"
        )
    separate = tmp_path / "separate"
    assert run(cfg, separate) == 0
    distinct = summarize(*audit(separate))["paired"][0]
    assert distinct["inference_ready"] and "p_holm" in distinct and "low" in distinct

    for spec in cfg["models"].values():
        spec["checkpoint"] = spec["checkpoint"].format(seed=19)
    cfg["seeds"] = list(range(8))
    fixed = tmp_path / "fixed"
    assert run(cfg, fixed) == 0
    meta, records = audit(fixed)
    rows = summarize(meta, records)
    assert len(rows["pairs"]) == 8 and all(r["reused_checkpoint"] for r in rows["summary"])
    pair = rows["paired"][0]
    assert pair["reused_checkpoint"] and pair["complete"] and not pair["inference_ready"]
    assert pair["method"] == "descriptive" and pair["benefit"] == rows["pairs"][0]["benefit"]
    assert not {"p", "p_holm", "low", "high"} & pair.keys()
    # A differently serialized input can produce the same state dict in the runner.
    for i, r in enumerate(records):
        r["input_checkpoint"] = str(i)
    assert summarize(meta, records)["paired"][0]["reused_checkpoint"]


def fails(task, width):
    class Nonfinite(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(task.input_dim, task.output_dim)
            self.updates = 0

        def forward(self, x):
            self.updates += int(self.training)
            return self.head(x) * (float("nan") if self.updates >= 2 else 1.0)

    return Nonfinite()


def test_failure_retains_partial_trace_and_does_not_claim_comparison(tmp_path):
    cfg = config(models={"base": "gru", "bad": __name__ + ":fails"})
    assert run(cfg, tmp_path) == 2
    m, r = audit(tmp_path)
    assert len([x for x in r if x["status"] == "failed"]) == 2
    for row in r:
        if row["status"] == "failed":
            assert "Nonfinite loss" in row["error"] and "training.npy" in row["files"]
    assert not report(tmp_path)
    outcome = summarize(m, r)["paired"][0]
    assert outcome["n"] == 0 and "benefit" not in outcome and "p" not in outcome
    assert run(cfg, tmp_path, resume=True) == 2
    assert len(list(tmp_path.rglob("record.json"))) == 4


def test_interrupted_attempt_kept_and_duplicate_rejected(tmp_path):
    c = config(models={"base": "gru"}, seeds=[1])
    assert run(c, tmp_path) == 0
    f = next(tmp_path.rglob("record.json"))
    f.rename(f.with_name("unfinished.json"))
    assert run(c, tmp_path, resume=True) == 0
    assert audit(tmp_path)[1][0]["attempt"] == 2
    shutil.copytree(f.parent.parent / "attempt-002", f.parent.parent / "attempt-003")
    with pytest.raises(ValueError, match="Conflicting"):
        audit(tmp_path)


def test_replay_rejects_roundoff_flip():
    x = np.array([[[0.0, 1e-8]]])
    with pytest.raises(ValueError, match="discrete"):
        compare({"id": x}, {"id": x[..., ::-1]}, True)


def test_manifest_and_trace_tamper(tmp_path):
    cfg = config(models={"base": "gru"}, seeds=[1])
    assert run(cfg, tmp_path) == 0
    f = tmp_path / "manifest.json"
    data = json.loads(f.read_text())
    data["config"]["seeds"].append(9)
    f.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Manifest"):
        audit(tmp_path)


def test_killed_worker_retains_cost_and_is_retried_once(tmp_path):
    import subprocess
    import sys

    cfg = config(models={"base": "gru"}, seeds=[1])
    # Exit midway through update two, bypassing Python's finally and atexit handlers.
    cmd = """
import json, os, sys, torch
from harness.runner import run
step = torch.optim.AdamW.step
count = 0
def stop(self, *a, **k):
    global count
    count += 1
    if count == 2:
        os._exit(27)
    return step(self, *a, **k)
torch.optim.AdamW.step = stop
run(json.loads(sys.argv[1]), sys.argv[2])
"""
    child = subprocess.run([sys.executable, "-c", cmd, json.dumps(cfg), str(tmp_path)])
    assert child.returncode == 27
    meta, records = audit(tmp_path)
    before = records[0]
    assert before["status"] == "interrupted" and before["updates"] == 1
    assert before["tokens"] == 192 and before["observed_s"] > 0
    assert run(cfg, tmp_path, resume=True) == 0
    tables = summarize(*audit(tmp_path))
    assert [a["status"] for a in tables["attempts"]] == ["interrupted", "ok"]
    row = tables["summary"][0]
    assert row["observed_updates"] == 4 and row["observed_tokens"] == 480
    assert row["attempts"] == 2 and row["interrupted_attempts"] == 1
    assert row["study_id"] == meta["identity"]


def test_retry_failed_does_not_overwrite_or_refit_success(tmp_path, monkeypatch):
    import harness.runner as runner

    cfg = config()
    original = runner.trial

    def transient(*args):
        if args[5] == "external" and args[6] == 19:
            raise OSError("transient")
        return original(*args)

    with monkeypatch.context() as m:
        m.setattr(runner, "trial", transient)
        assert run(cfg, tmp_path) == 1
    originals = {p: file_hash(p) for p in tmp_path.rglob("record.json")}
    assert run(cfg, tmp_path, resume=True) == 1
    assert run(cfg, tmp_path, retry_failed=True) == 0
    assert len(list(tmp_path.rglob("record.json"))) == 5
    assert all(file_hash(p) == h for p, h in originals.items())
    results = summarize(*audit(tmp_path))
    assert len(results["attempts"]) == 5 and len(results["trials"]) == 4
    comparison = results["paired"][0]
    assert comparison["complete"] and comparison["retried"] and "p" not in comparison
    assert sum(a["failed_attempts"] for a in results["summary"]) == 1


def test_partial_family_suppresses_p_values(tmp_path):
    cfg = config(models={"base": "swiglu", "other": "gru", "bad": __name__ + ":fails"})
    assert run(cfg, tmp_path) == 2
    rows = summarize(*audit(tmp_path))["paired"]
    assert {r["complete"] for r in rows} == {True, False}
    assert not any(r["family_complete"] or "p" in r or "p_holm" in r for r in rows)


def test_sources_are_recoverable_and_verified_without_importing(tmp_path):
    from zipfile import ZipFile

    cfg = config(seeds=[1], extra_sources=["notes/implementation.md"])
    assert run(cfg, tmp_path) == 0
    meta, _ = audit(tmp_path)
    with ZipFile(tmp_path / "sources.zip") as z:
        assert z.read("examples/plugins.py") == open("examples/plugins.py", "rb").read()
        assert "notes/implementation.md" in z.namelist()
    assert "requirements.txt" in meta["sources"] and meta["packages"]
    with ZipFile(tmp_path / "sources.zip", "a") as z:
        z.writestr("extra.py", "pass")
    with pytest.raises(ValueError, match="inventory"):
        audit(tmp_path)
    with pytest.raises(ValueError, match="inventory"):
        run(cfg, tmp_path, resume=True)


@pytest.mark.parametrize(
    "extra", [["/etc/passwd"], ["../oops.py"], ["no-such-file"], ["src"], [None]]
)
def test_explicit_sources_are_checked_during_planning(extra):
    with pytest.raises(ValueError, match="extra_sources"):
        config(extra_sources=extra)


def test_replay_current_archive_needs_matching_trusted_config(tmp_path):
    from harness.replay import replay_all

    path = tmp_path / "inputs.json"
    out = tmp_path / "saved"
    cfg = config(models={"base": "examples.plugins:recurrent"}, tasks=["switching"], seeds=[1])
    path.write_text(json.dumps(cfg))
    assert run(cfg, out) == 0
    replay = tmp_path / "replay.json"
    with pytest.raises(ValueError, match="--config"):
        replay_all([out], replay, "cpu")
    assert replay_all([out], replay, "cpu", config=path) == 0
    row = json.loads(replay.read_text())["records"][0]
    assert row["checks"] and row["metrics"] and row["max_abs"] == 0.0
    path.write_text(json.dumps(cfg | {"eval_batch": 1}))
    with pytest.raises(ValueError, match="original config"):
        replay_all([out], tmp_path / "other.json", "cpu", config=path)


def test_legacy_native_record_replayed_end_to_end(tmp_path):
    from harness.replay import replay
    from src.pilot import ROOT
    from study.data import datasets
    from study.run import groups, put_data, trial, write_json

    plan = ROOT / "configs/check.json"
    _, key, cfg, arms = next(groups(json.loads(plan.read_text())))
    root = tmp_path / "check"
    root.mkdir()
    bank = datasets(cfg["task"], cfg["seed"], cfg["steps"] * cfg["batch_size"], cfg["eval_size"])
    name = arms[0]
    folder = root / key / name
    r = trial(cfg, name, bank, "cpu", folder)
    write_json(
        folder / "record.json",
        r
        | dict(
            key=key,
            config=cfg,
            hashes={"config": file_hash(plan)},
            arm=name,
            data=put_data(root, bank),
            study="check",
        ),
    )
    row = replay(folder, "cpu")
    assert row["max_abs"] == row["flips"] == 0 and row["values"] > 0
    assert folder.exists()


def test_prefix_table_uses_common_examples_and_never_conditions_spaced_words(tmp_path):
    import csv

    cfg = config(tasks=["dense_even12"], seeds=[155])
    assert run(cfg, tmp_path) == 0
    assert report(tmp_path)

    def rows(name):
        with (tmp_path / "report" / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    shared = rows("shared_prefix")
    assert {r["split"] for r in shared} == {"act192", "end192"}
    assert all(int(r["joint_n"]) <= min(int(r["model_n"]), int(r["baseline_n"])) for r in shared)
    assert {r["split"] for r in rows("metrics") if r["metric"] == "prefix_count"} == {
        "act192",
        "end192",
    }
    assert all(r["study_id"] for r in rows("curves") + rows("pairs") + rows("trials"))
    pairs = rows("paired")
    assert pairs[0]["family_complete"] == "True" and pairs[0]["inference_ready"] == "False"
    assert "p" not in pairs[0]


def test_evaluator_has_a_no_fit_preflight(tmp_path, monkeypatch, capsys):
    from harness.runner import check

    monkeypatch.chdir(tmp_path)
    check(config())
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and all("/19/" in line and "backward" in line for line in lines)
    assert not list(tmp_path.iterdir())


def test_fitting_preflight_uses_only_training_rows(tmp_path, monkeypatch):
    from harness import TASKS
    import harness.runner as runner
    import torch

    cfg = config(seeds=[19], models={"base": "gru"})
    bank = TASKS["register"].batches(19, 6, 12, case_seed=7777)
    seen = []
    original = runner.check_model

    def record(net, task, x):
        seen.append(x.clone())
        return original(net, task, x)

    monkeypatch.setattr(runner, "check_model", record)
    assert run(cfg, tmp_path) == 0
    assert len(seen) == 1 and torch.equal(seen[0], bank["train"][0][:4])
    assert not torch.equal(seen[0], bank["id"][0][:4])


def test_report_hashes_and_stale_data_on_partial_rescan(tmp_path):
    cfg = config(models={"base": "gru"}, seeds=[1])
    assert run(cfg, tmp_path) == 0
    assert report(tmp_path)
    dest = tmp_path / "report"
    meta = json.loads((dest / "study.json").read_text())
    for name, r in meta["files"].items():
        assert r["rows"] > 0 and file_hash(dest / name) == r["sha256"]
    (tmp_path / "trials").rename(tmp_path / "parked")
    assert not report(tmp_path)
    assert len((dest / "metrics.csv").read_text().splitlines()) == 1
    assert json.loads((dest / "study.json").read_text())["files"]["metrics.csv"]["rows"] == 0
