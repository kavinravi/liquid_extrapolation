import numpy as np
import pytest

from scripts import array_contrasts as a


def test_omitting_a_chronological_group_reweights_every_record():
    rng = np.random.default_rng(821)
    for n in (61, 64, 75):
        e = rng.normal(size=(n, 6, 16))

        def rms(v):
            return np.sqrt(np.mean(v**2))

        parts = np.array_split(e, 8)
        drop = a.omissions(n, rms(e), [rms(v) for v in parts])
        for i in range(8):
            assert drop[i] == pytest.approx(
                rms(np.concatenate(parts[:i] + parts[i + 1 :]))
            )
    with pytest.raises(ValueError):
        a.omissions(61, 1, [0.3] * 8)


def test_effect_is_paired_on_training_seed_and_stable_under_omission():
    tests = list(a.comparisons())
    assert len(tests) == len(set(tests)) == 948
    models = set(m + "_" + f for m in a.CELLS for f in a.TYPES)
    assert {m for r in tests for m in r[:2]} == models | {"radial"}
    d = {}
    for s in a.SEEDS:
        for m, x in (("a", 0.1), ("b", 0.2)):
            d["co", m, s] = dict(
                passed=1, longer=x, **{f"drop_longer_{j}": x for j in range(8)}
            )
    r = a.contrast("co", "a", "b", "longer", d)
    assert r["wins"] == 24 and r["benefit"] == pytest.approx(0.1)
    r["p_holm"] = 0.01
    assert a.decision(r) == 1
    assert a.decision(r | dict(min_omit=-0.01)) == 0
    assert a.decision(r | dict(qualified=23)) == 0
    assert a.decision(r | dict(benefit=0.015)) == 0
    rev = a.contrast("co", "b", "a", "longer", d)
    assert a.decision(rev | dict(p_holm=0.01)) == -1
    assert a.decision(rev | dict(p_holm=0.01, max_omit=0)) == 0
