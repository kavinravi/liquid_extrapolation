import math

from scripts.compare import holm
from scripts.response_contrasts import (
    direction,
    interaction_tasks,
    intervention,
    policy,
    predictions,
    select,
    MODELS,
)


def test_locked_prediction_count_and_families():
    d = predictions()
    assert len(d) == 768 and len(set(interaction_tasks())) == 15
    assert sum(r["choice"] == "liquid" for r in d.values()) == 352
    assert (
        sum(r["choice"] == "liquid" for (t, s), r in d.items() if t.endswith("keep85"))
        == 1
    )


def test_policies_compare_seeds_and_check_all_required_fits():
    data = {}
    seeds = list(range(32))
    for s in seeds:
        for t in ("a", "b"):
            block = {
                m: dict(passed=True, last=0.01, id=0.2, longer=1, log=0) for m in MODELS
            }
            block["liquid"].update(last=0.02, id=0.1, longer=0.5, log=math.log(0.5))
            assert (
                select(block, "fit_pair") == "swiglu"
                and select(block, "id_all") == "liquid"
            )
            block["rule"] = block["liquid" if t == "b" else "swiglu"]
            block["id_all"] = block["liquid"]
            block["id_pair"] = block["liquid"]
            data[t, s] = block
    data["a", 0]["power"]["passed"] = False
    rows = [
        policy(data, "pilot", ["a", "b"], seeds, m, "log")
        for m in ("swiglu", "liquid", "id_pair", "id_all")
    ]
    assert rows[0]["n"] == 32 and rows[0]["wins"] == 32
    assert math.isclose(rows[0]["benefit"], math.log(2) / 2)
    assert rows[3]["qualified"] == 31
    holm(rows)
    assert [direction(r) for r in rows] == [1, -1, -1, 0]
    assert not direction(rows[0] | dict(benefit=0.04))
    # Check the sign for an interaction. A benefit of .5 on one condition and .25 on the other.
    for s in seeds:
        data["a", s]["liquid"]["longer"] = 0.75
    row = intervention(data, "b", "a", "liquid", "swiglu", "longer", seeds)
    assert row["benefit"] == 0.25 and direction(row | dict(p_holm=row["p"])) == 1
