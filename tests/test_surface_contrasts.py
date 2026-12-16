import json

import pytest

from scripts import surface_contrasts as comp
from src.pilot import ROOT


def test_sign_tests_and_ties():
    assert comp.statistics([0.0] * 96, 96)["p"] == 1
    assert comp.statistics([1.0] * 96, 95)["p"] == 1
    assert comp.statistics([1.0] * 16 + [0.0] * 80, 96)["p"] == 2**-15
    r = comp.statistics([1.0] * 96, 96)
    assert r["low"] == r["high"] == 1 and r["p"] == 2**-95
    with pytest.raises(ValueError):
        comp.statistics([1.0] * 95, 95)


def test_roster_qualification_and_gain():
    models = json.loads((ROOT / "configs/surface_replication.json").read_text())["models"]
    data = {}
    for m in (*models, *comp.METHODS):
        for s in comp.SEEDS:
            x = dict.fromkeys(
                (
                    "shape",
                    "truth_rate",
                    "truth_power",
                    "weak_zero",
                    "mild_zero",
                    "id_zero",
                    "weak_bayes_mse",
                    "mild_bayes_mse",
                    "id_bayes_mse",
                ),
                "0.35",
            )
            x.update(
                dict.fromkeys(
                    ("weak", "mild", "long", "coarse", "uneven", "weak_sign_mse"),
                    "0.4" if m == "scalar" else "0.2",
                )
            )
            data[comp.TASK, m, s] = x | dict(
                id="0.1", id_ok=str(m != "high" or s != 36001), attempt="1"
            )
    tests, pairs = comp.compute(models, data)
    assert len(tests) == 64 and len(pairs) == 6144
    assert tests[0]["larger"] and tests[0]["passes"] and tests[0]["p_holm"] == 128 * 2**-95
    assert tests[1]["qualified"] == 95 and not tests[1]["passes"]
    assert tests[2]["ties"] == 96 and not tests[2]["larger"]
