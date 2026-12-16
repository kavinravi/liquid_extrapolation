import json
from pathlib import Path

import numpy as np
import pytest

from commission import installed, summary
from harness import TASKS
from harness.plan import assignment, load_config
from scripts import commission_contrasts as c
from scripts.commission_controls import fields


def test_rates_design_and_hypothesis_count(tmp_path):
    with installed():
        for tier in ("low", "high"):
            cfg = load_config(Path(f"configs/commission_dev_{tier}.json"))
            for cohort in c.BLOCKS:
                next_cfg = c.configuration(cfg, cohort)
                p = tmp_path / "check.json"
                p.write_text(json.dumps(next_cfg))
                assert load_config(p) == next_cfg
                counts = [assignment(c.TASK, s, 4) for s in next_cfg["seeds"]]
                assert [counts.count(i) for i in range(4)] == [4] * 4
    cases = list(c.hypotheses(tuple(cfg["models"]) + c.CONTROLS))
    assert len(cases) == len(set(cases)) == 65592
    assert len(c.SEEDS) == len(set(c.SEEDS)) == 32
    assert not set(c.SEEDS) & set(cfg["seeds"])


def test_combined_scores_check_bounds_midpoints_and_matching():
    with installed():
        data = TASKS[c.TASK].batches(122, 8)
    truth = {k: v.numpy() for k, (_, v) in data.items()}

    def row(predictions, name, passed):
        stats = dict(fields(summary(predictions, truth)))
        assert set(stats) == set(c.FIELDS.values())
        return dict(model=name, passed=passed, seed=122, **stats)

    ideal = row(truth, "oracle", 1)
    blind = row({k: np.zeros_like(v) for k, v in truth.items()}, "blind_swiglu", 0)
    checks = {}
    c.verify(ideal, checks)
    c.verify(blind, checks)
    for t in c.PANELS:
        assert c.reduce_panel(ideal, t)["delta_regret"] == 0
    v = c.reduce_panel(blind, "unseen")["longer_rmse"]
    np.testing.assert_allclose(
        v,
        np.mean([blind[t + "_longer_rmse"] for t in ("chain", "delay", "difference")]),
    )
    with pytest.raises(ValueError, match="different|Different"):
        c.verify(ideal | dict(delay_equal_zero=0.01), checks)
    with pytest.raises(ValueError, match="Blind"):
        c.verify(ideal | dict(model="blind_swiglu"), checks)


def test_contrast_uses_draw_and_qualification():
    data = {
        ("lag", m): [dict(passed=1, longer_regret=x, longer_blind=0.2) for _ in c.SEEDS]
        for m, x in (("first", 0.3), ("second", 0.1))
    }

    def run(a, b, ref="longer_regret"):
        r = c.contrast("lag", a, b, "longer_regret", ref, data)
        c.holm([r])
        return r

    assert c.direction(run("first", "second")) == -1
    assert c.direction(run("second", "first")) == 1
    r = run("second", "bound", "longer_blind")
    assert c.direction(r) == 1 and r["benefit"] == pytest.approx(0.1)
    assert c.direction(r | dict(benefit=0.001)) == 0
    assert c.direction(r | dict(p_holm=0.051)) == 0
    data["lag", "first"][-1]["passed"] = 0
    assert c.direction(run("first", "second")) == 0
