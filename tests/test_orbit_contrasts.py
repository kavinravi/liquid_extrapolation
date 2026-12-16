import json
from itertools import product

import pytest

from scripts import orbit_contrasts as oc
from src.pilot import ROOT


def test_synthetic_pairing_and_holm():
    cfg = json.loads((ROOT / "configs/orbit_replication.json").read_text())
    data = {}
    for task, m, s in product(cfg["tasks"], cfg["models"], cfg["seeds"]):
        r = dict.fromkeys(oc.ENDPOINTS, 0.01)
        r.update({"zero_" + k: 1.0 for k in oc.ENDPOINTS})
        if m == "physical_4":
            r["short"] = 0.03 if "minus" in task else 0.04
        if m == "learned_4" and "quarter" in task:
            r["id"] = 0.001
            r["short"] = 0.005
        bad = m == "physical_4" and task == "orbits_minus_pair" and s == 44001
        retry = m == "physical_4" and task == "orbits_plus_spread" and s == 44002
        data[task, m, s] = dict(**r, id_ok=str(not bad), attempt="2" if retry else "1")
    tests, pairs, scores = oc.compute(cfg, data)
    assert (len(tests), len(pairs), len(scores)) == (518, 518 * 24, 6336)
    a = tests[0]
    assert a["passes"] and a["larger"] and a["p_holm"] == 926 * 2**-23
    assert a["baseline"] == pytest.approx(0.05 / 2**0.5)
    assert tests[1]["ties"] == 24 and tests[1]["p"] == 1.0
    assert tests[34 * 2]["qualified"] == tests[34 * 3]["qualified"] == 23
    assert all(tests[i]["p_holm"] == 1.0 and not tests[i]["passes"] for i in (68, 102))
    assert tests[36]["passes"] and not tests[36]["larger"]
    assert all("margin_p" not in r and r["panel"] == "twins" for r in tests[408:])
    data["orbits_minus_pair", "learned_4", 44005]["zero_short"] += 0.01
    with pytest.raises(ValueError, match="evaluation"):
        oc.compute(cfg, data)


def test_ties_and_absolute_threshold():
    assert oc.statistics([0.1, 0.1, 0.1, 0], 4)["raw_p"] == 0.25
    assert not oc.passes(oc.statistics([0.00099] * 24, 24) | dict(p_holm=1e-7))
