import json
from functools import cache

import pytest

import scripts.memory_contrasts as contrasts
from src.pilot import ROOT


@pytest.mark.parametrize("name", ["routing", "displacement"])
def test_decisions(name, monkeypatch):
    cfg = json.loads((ROOT / f"configs/{name}_replication.json").read_text())
    disp = name == "displacement"
    who = "centered_single" if disp else "projected_single"
    tasks = list(cfg["tasks"])
    data = {
        (t, m, s): dict(
            main=0.1 if m == who else 0.2, mild=0.2, id_ok="True", attempt="1", zero=0.3
        )
        for t in tasks
        for m in cfg["models"]
        for s in cfg["seeds"]
    }
    data[tasks[0], who, cfg["seeds"][0]]["attempt"] = "2"
    data[tasks[1], "soft_single", cfg["seeds"][0]]["id_ok"] = "False"
    data[tasks[1], who + "_scan", cfg["seeds"][0]]["mild"] = 0.01
    if disp:
        for (t, m, s), v in data.items():
            if t == tasks[2]:
                v["zero"] = 0.1
    cached = cache(contrasts.effect)
    monkeypatch.setattr(contrasts, "effect", lambda x: cached(tuple(x)).copy())
    tests, pairs = contrasts.compute(data, cfg, disp)
    n = 66 if disp else 154
    assert len({(r["task"], r["model"], r["control"]) for r in tests}) == len(tests) == n
    assert len(pairs) == n * 16
    assert sum(t["passes"] for t in tests) == (1 if disp else 22)
    assert all(t["p"] == 1 for t in tests if t["qualified"] < 16)
    assert all(t["p_holm"] == n / 32768 for t in tests if t["passes"])
    data.popitem()
    with pytest.raises(ValueError):
        contrasts.compute(data, cfg, disp)


def test_alignment_of_zero_scores():
    x = dict(attempt="1", trial="x", id_ok="True", primary="0.1")
    r = x | dict(third=".1", zero_third=".2")
    for result in ([], [(1, r | dict(trial="y"))], [(1, r)] * 2):
        with pytest.raises(ValueError):
            contrasts.add_zero({1: x.copy()}, result)
    contrasts.add_zero({1: x}, [(1, r)])
    assert x["zero"] == 0.2
