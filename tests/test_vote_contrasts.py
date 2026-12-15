from functools import cache

import pytest

import scripts.vote_contrasts as runner


def test_complete_seed_panel(monkeypatch):
    arms = list(runner.comparisons())
    assert len(arms) == len(set(arms)) == 15
    models = set(runner.OLD) | {k for pair in arms for k in pair}
    data = {
        (t, m, s): dict(
            id=int(m != "linear" and (m != "mix_vote1" or t != 0)),
            ordinary192=0.96 if m == "mix_carry1" else 1,
            usable=0.25 if m in ("mix_vote1", "mix_carry1", "mix_carry2") else 0,
            **{k: int(k == "chosen" and t == 0) for k in runner.NAMES},
        )
        for t in range(8)
        for m in models
        for s in range(16)
    }
    calc = cache(runner.effect)
    monkeypatch.setattr(runner, "effect", lambda x: calc(tuple(x)).copy())
    tests, pairs = runner.compute(data, range(8), range(16))
    assert len(tests) == 20 and len(pairs) == 320
    assert all(r["n"] == 16 for r in tests)
    for r in tests[:5]:
        assert r["family"] == "detection"
        assert r["benefit"] == 3 / 32 and r["p_holm"] == 5 / 32768
        assert not r["passes"]
    passing = [r for r in tests if r["passes"]]
    assert {r["control"] for r in passing} == {"carry2", "mix_vote2", "linear", "square"}
    assert all(r["candidate"] == "mix_carry2" and r["p_holm"] == 15 / 32768 for r in passing)
    with pytest.raises(ValueError):
        runner.compute(data, range(8), [1] * 16)


@pytest.mark.parametrize("ok", [True, False])
def test_paired_scores_and_id_gate(ok):
    task = "single_mixed_probe_echo12"
    trial = dict(
        task=task,
        seed="1",
        model="square",
        status="ok",
        primary=0.5,
        attempt="1",
        trial="abc",
        id_ok=str(ok),
    )
    rows = []
    for k in ("id", *runner.NAMES, *runner.LONG):
        n = 128 if k == "id" else 12 if k in runner.LONG else 8
        errors = (0 if ok else 7) if k == "id" else int(k in ("chosen", "rare2048"))
        rows.append(
            dict(
                key=f"{task}/1/square",
                split=k,
                trial="abc",
                id_ok=str(ok),
                rows=n,
                exact=1 - errors / n,
                final=1 - errors / n,
                errors=errors,
                final_bits=("80" if errors else "00") + ("00" if n == 12 else ""),
            )
        )
    r = runner.collect([trial], rows)[task, "square", 1]
    assert r["reliable"] == pytest.approx(23 / 24, abs=2e-16)
    assert r["usable"] == ok * r["reliable"]
    assert r["chosen"] and not r["rare"] and not r["all_extra"]
    for bad in (rows[:-1], rows + rows[:1], rows[:-1] + [rows[-1] | dict(final_bits="0001")]):
        with pytest.raises(ValueError):
            runner.collect([trial], bad)
    with pytest.raises(ValueError):
        runner.collect([trial | dict(attempt="2")], rows)


def test_missing_control_kept_out_of_planned_comparisons():
    failed = dict(
        task="a",
        seed="3",
        model="point_gru",
        status="failed",
        attempt="1",
        failure="ValueError: Model failed batch_shape_fp64 probe, max error 2.429e-09",
    )
    assert runner.collect([failed], []) == {}
    for m in runner.OLD:
        with pytest.raises(ValueError):
            runner.collect([failed | dict(model=m)], [])
    with pytest.raises(ValueError):
        runner.collect([failed], [dict(key="a/3/point_gru", split="id")])
