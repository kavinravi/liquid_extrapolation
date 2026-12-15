import pytest

import scripts.exposure_contrasts as runner


def test_variable_panel_matches_plan_and_pilot():
    import json

    from src.pilot import ROOT

    pairs = list(runner.variable_pairs())
    cfg = json.loads((ROOT / "configs/cadence_replication.json").read_text())
    assert len(pairs) == len(set(pairs)) == 120
    assert set(r[0] for r in pairs) == set(cfg["tasks"])
    assert {m for t, a, b in pairs for m in (a, b)} == set(cfg["models"])
    for t in cfg["tasks"]:
        selected = [m for k, m, b in pairs if t == k]
        assert [selected.count(a) for a in ("fixed_feedback", "local_feedback", "local_hinge")] == [
            8,
            5,
            3,
        ]
    folder = runner.OUT / "cadence_pilot"
    if folder.is_dir():
        ref = runner.index(folder / "report")
        trial = dict(runner.rows(folder / "report/trials.csv"))
        records = runner.load(runner.OUT / "cadence_pilot_scores", ref["id"])
        assert len(runner.assemble(trial, records, None)) == 64


def test_prespecified_panel(monkeypatch):
    arms = list(runner.comparisons())
    assert len(set(arms)) == len(arms) == 96
    data = {
        (t, m, s): dict(
            id_ok="True", attempt="1", four=0.1 if m == "fixed_hybrid_feedback" else 0.2, twice=0.3
        )
        for t, a, b in arms
        for m in (a, b)
        for s in range(16)
    }
    data["exposure_linear", "fixed_hybrid_feedback", 0]["attempt"] = "2"
    data["exposure_abs", "fixed_hybrid_feedback", 2]["twice"] = 0.4
    data["exposure_skew", "fixed_hybrid_feedback", 3]["id_ok"] = "False"
    # Three possible vectors here. Reuse the expensive exact null for duplicates.
    from functools import cache

    calc = cache(runner.effect)
    monkeypatch.setattr(runner, "effect", lambda x: calc(tuple(x)).copy())
    tests, pairs = runner.compute(data, list(range(16)))
    assert len(pairs) == 1536
    good = [r for r in tests if r["passes"]]
    assert len(good) == 6 and all(r["task"] == "exposure_cubic" for r in good)
    assert all(r["p_holm"] == 96 / 32768 for r in good)
    assert sum(r["qualified"] < 16 and r["p"] == 1 for r in tests) == 12
    with pytest.raises(ValueError):
        runner.compute(data, [0] * 16)


def test_intervention_join():
    key = ("exposure_abs", "token_gru", 12)
    trial = dict(trial="a", id_ok="True", attempt="1", primary=0.1)
    scores = [(key, trial | dict.fromkeys(runner.SPLITS, 0.1))]
    embeds = [
        (
            key,
            dict(
                trial="a", alpha=i, split=k, half_gap=0, rmse=0.2 if i == 0 and k == "four" else 0.1
            ),
        )
        for i in (1, 0, -1, 2)
        for k in runner.SPLITS
    ]
    data = runner.assemble({key: trial}, scores, embeds)
    assert data["exposure_abs", "fixed_token_gru", 12]["four"] == 0.2
    for bad in (
        embeds[:-1],
        embeds + embeds[:1],
        [(key, embeds[0][1] | dict(half_gap=0.1)), *embeds[1:]],
    ):
        with pytest.raises(ValueError):
            runner.assemble({key: trial}, scores, bad)


@pytest.mark.parametrize(
    "arm,field",
    [
        ("local_diag", "contrast"),
        ("direct_diag", "contrast"),
        ("linear_reflect", "drift"),
        ("local_pair", "drift"),
        ("direct_feedback", "drift"),
    ],
)
def test_order_and_reaggregation_checks(arm, field):
    key = ("exposure_cubic", arm, 1)
    row = dict(trial="b", id_ok="True", attempt="1", primary=0.2, four=0.2, contrast=0, drift=0)
    assert runner.assemble({key: row}, [(key, row)], [])[key] == row
    with pytest.raises(ValueError):
        runner.assemble({key: row}, [(key, row | {field: 1e-4})], [])
