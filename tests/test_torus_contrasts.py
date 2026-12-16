import json
from itertools import product

import pytest

from scripts import torus_contrasts as tc
from src.pilot import ROOT


def test_two_id_gates_and_bidirectional_family():
    cfg = json.loads((ROOT / "configs/torus_replication.json").read_text())
    trials, systems, scored = {}, {}, []
    for task, seed in product(cfg["tasks"], cfg["seeds"]):
        _, family, d = task.split("_")
        systems[task, seed] = base = dict.fromkeys(tc.oc.ENDPOINTS, "0.15")
        for model in cfg["models"]:
            key = task, model, seed
            vals = dict.fromkeys(tc.oc.ENDPOINTS, 0.0002)
            if model == "mean_4":
                vals["short"] = 0.001
            elif model == "gru":
                vals["short"] = 0.002
            elif model == "cfc" and seed == 46002:
                vals["id"] = 0.151
            elif model == "liquid" and seed == 46002:
                vals["id"] = 0.7
            vals.update({f"zero_{k}": 1.0 for k in tc.oc.ENDPOINTS})
            trials[key] = row = vals | dict(
                attempt="1", id_ok=str(vals["id"] < 0.5), trial=str(key)
            )
            scored.append(
                (
                    key,
                    row
                    | dict(family=family, drift=d, drift_ok=str(vals["id"] < 0.15))
                    | {"constant_" + k: v for k, v in base.items()},
                )
            )
    result, draws = tc.compute(cfg, trials, scored, systems)
    assert len(draws) == 24 * len(result) == 17280
    cells = {
        r["control"]: r
        for r in result
        if r["model"] == "mean_4" and r["panel"] == "cells" and r["design"] == "unit"
    }
    assert len(cells) == 45
    assert cells["swiglu"]["direction"] == -1 and cells["swiglu"]["both"]
    assert cells["gru"]["direction"] == 1 and cells["gru"]["both"]
    assert cells["gru"]["p_holm"] == 1440 * 2**-23
    for k in ("liquid", "cfc"):
        assert cells[k]["direction"] == 0 and cells[k]["qualified"] == 23
    with pytest.raises(ValueError, match="repeated"):
        tc.compute(cfg, trials, [*scored, scored[0]], systems)
    scored[-1][1]["constant_short"] = 1
    with pytest.raises(ValueError, match="Endpoint"):
        tc.compute(cfg, trials, scored, systems)


def test_small_effects_and_ties():
    r = dict(
        qualified=24,
        n=24,
        p_holm=0.001,
        wins=0,
        ties=0,
        high=-0.0001,
        low=-0.001,
        benefit=-0.0003,
        candidate=0.001,
        baseline=0.0007,
    )
    assert tc.direction(r) == -1
    for change in (dict(benefit=-0.00024), dict(ties=12), dict(candidate=0.004), dict(high=0.0)):
        assert tc.direction(r | change) == 0
