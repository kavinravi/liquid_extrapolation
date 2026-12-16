import pytest

from contexts import episodes, score
from scripts.context_summary import measures


def test_floor_and_qualification_verified_separately():
    exact, blind = {}, {}
    for k, (_, truth) in episodes("valve", 410, 32).items():
        y = truth.numpy().astype(float)
        c = (y[::2] + y[1::2]) / 2
        for r, p in ((exact, y), (blind, c.repeat(2, 0))):
            r.update({k + "_" + j: x for j, x in score(p, y).items()})
    for r in (exact, blind):
        r["passed"] = int(r["id_rmse"] < 0.5 * r["id_zero"])
    measures(exact)
    measures(blind, True)
    assert exact["longer_beats_bound"] == 1 and exact["longer_ratio"] == 0
    assert blind["longer_beats_bound"] == 0 and blind["longer_ratio"] == pytest.approx(1.0)
    assert blind["longer_swap_cost"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="Blind"):
        measures(exact, True)
    with pytest.raises(ValueError, match="decomposition"):
        measures(blind | dict(id_difference=1.8))
    with pytest.raises(ValueError, match="ID"):
        measures(exact | dict(passed=0))


def test_model_changes_are_allowed_but_inputs_must_match():
    from scripts.context_summary import same_inputs

    a = dict(
        config=dict(tasks=["example"], case_seed=None, seeds=[3], training={}, eval_size=128),
        numpy="1",
        sources={"contexts/__init__.py": "a", "plants/__init__.py": "b"},
    )
    same_inputs(a, a | dict(config=a["config"] | {"models": {"new": "model"}}))
    with pytest.raises(ValueError, match="design"):
        same_inputs(a, a | dict(config=a["config"] | {"seeds": [6]}))
    with pytest.raises(ValueError, match="simulator"):
        same_inputs(a, a | dict(sources=a["sources"] | {"contexts/__init__.py": "bad"}))


@pytest.mark.parametrize("name", ["course_pilot", "context_long"])
def test_alternate_training_preserves_pilot_evaluation(name):
    import json
    from pathlib import Path
    from scripts.context_summary import same_inputs

    def get(n):
        cfg = json.loads(Path(f"configs/{n}.json").read_text())
        return dict(
            config=cfg | {"case_seed": None},
            numpy="1",
            sources={"contexts/__init__.py": "a", "plants/__init__.py": "b"},
        )

    first, later = get("context_pilot"), get(name)
    same_inputs(first, later, name)
    later["config"]["training"]["steps"] += 1
    with pytest.raises(ValueError, match="design"):
        same_inputs(first, later, name)
    later["config"]["models"]["swiglu"] = {}
    with pytest.raises(ValueError, match="architecture"):
        same_inputs(first, later, name)
