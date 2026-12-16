from itertools import product
import json
from pathlib import Path

import pytest
import torch

import budgets
from harness import TASKS
from harness.runner import initialize
from scripts import training_budget as p
from scripts.budget_inputs import check_batches
import scheduling


@pytest.mark.parametrize("task", p.TASKS)
def test_matched_banks_and_model_initialization(task, monkeypatch):
    # Exercise partial repeats at the same 2.5x and 3.5x ratios on a small training bank.
    monkeypatch.setattr(budgets, "PREFIX", 8)
    seed = 71327
    with scheduling.installed():
        base = TASKS[task]
        ref = base.batches(seed, 4, 8, case_seed=17171)
        weights = {
            k: initialize(base, dict(builtin=k), 12, seed, "cpu").state_dict()
            for k in p.CONTROLS
        }
    with budgets.installed():
        for stream in budgets.STREAMS:
            t = TASKS[task.replace("schedule_", stream + "_")]
            batches = []
            for size in (20, 28):
                bank = t.batches(seed, 4, size, case_seed=17171)
                assert bank.keys() == ref.keys()
                for name, pair in bank.items():
                    if name != "train":
                        for a, b in zip(pair, ref[name], strict=True):
                            assert torch.equal(a, b)
                batches.append(bank["train"])
            check_batches(ref["train"], *batches, stream == "retrain")
            for k in p.CONTROLS:
                model = initialize(t, dict(builtin=k), 12, seed, "cpu")
                assert all(
                    torch.equal(x, weights[k][key])
                    for key, x in model.state_dict().items()
                )


def test_changed_prefix_or_missing_new_data_fails():
    first = (torch.arange(2),)
    a, b = (torch.arange(5) % 2,), (torch.arange(7) % 2,)
    with pytest.raises(ValueError, match="extra examples"):
        check_batches(first, a, b, False)
    b[0][-1] = 17
    with pytest.raises(ValueError, match="Changed repeated"):
        check_batches(first, a, b, True)
    b[0][1] = 99
    with pytest.raises(ValueError, match="prefix"):
        check_batches(first, a, b, True)


def test_cost_family_and_per_task_timing_gate():
    tests = list(p.comparisons())
    assert len(tests) == len(set(tests)) == 3192
    models = set()
    for tag, (_, steps) in p.BUDGETS.items():
        z = json.loads(Path(f"configs/schedule_budget_{tag}.json").read_text())
        assert tuple(z["seeds"]) == p.SEEDS and tuple(z["models"]) == p.CONTROLS
        assert z["training"]["steps"] == steps
        assert len(z["tasks"]) == len(set(z["tasks"])) == 20
    for a, b, _ in p.pairs():
        models.update((a, b))
    data = {
        (t, m, s): dict(train_s=1 + float(m.startswith("gru_") and t == p.TASKS[0]))
        for t, m, s in product(p.TASKS, models, p.SEEDS)
    }
    time = list(p.timings(data))
    assert len(data) == 3840 and len(time) == 88
    assert sum(r["matched"] for r in time) == 84
    assert all(r["matched"] for r in time if r["task"] == "all")
    assert all(r["ratio"] == 2 for r in time if not r["matched"])


def test_checker_uses_fingerprints_for_both_grafts_and_longer_controls(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(p, "OUT", tmp_path)
    for run in (
        "schedule_confirm_a",
        "schedule_confirm_b",
        "schedule_budget_stage",
        "schedule_budget_feedback",
    ):
        d = tmp_path / run
        (d / "report").mkdir(parents=True)
        (d / "plan.json").write_text(json.dumps(dict(identity="example")))
        (d / "report/trials.csv").write_text(
            "task,model,seed,trial\ntest,swiglu,71327,example\n"
        )
    (tmp_path / "budget_inputs.json").write_text("{}")
    with pytest.raises(ValueError, match="Unverified inputs"):
        p.verify_receipt()
