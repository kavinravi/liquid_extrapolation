import numpy as np
import pytest

from scripts import flow_replication as fr


def test_exact_harmonic_recovery_and_nulls():
    sim = fr.sim
    n = 105
    x = np.arange(n) / n
    b = np.expm1(1j * sim.TAU * sim.MODES / 17)
    M = sim.features(sim.basis(x) * b)
    truth = np.random.default_rng(42999).standard_normal((32, 3))
    w, info = sim.fit(M, n * abs(b) ** 2, M @ truth, (12, 16), check=True)
    for idx in (1, 3):
        np.testing.assert_allclose(w[idx], truth.T, atol=1e-12)
    assert len(info) == 5
    _, saved = sim.experiment(42991, sim.settings(), check=True)
    for n in sim.BUDGETS:
        np.testing.assert_array_equal(saved[f"half_{n}_coef"][..., 2::4], 0)
        np.testing.assert_array_equal(saved[f"half_{n}_coef"][..., 3::4], 0)
        np.testing.assert_array_equal(saved[f"half_{n}_y"][:, 0], saved[f"input_{n}"][1])
        for key in ("position", "speed", "coef", "truth", "y", "h"):
            np.testing.assert_array_equal(
                saved[f"state_3_{n}_{key}"], saved[f"velocity_3_{n}_{key}"]
            )


def test_comparison_uses_paired_draws(monkeypatch):
    monkeypatch.setattr(fr, "SEEDS", range(16))
    index = fr.sim.settings()
    sample, _ = fr.sim.experiment(42991, index)
    rows = []
    for seed in fr.SEEDS:
        for v in sample:
            factor = {"golden": 0.75, "half": 1.5}.get(v["design"], 1)
            rows.append(v | dict(seed=seed, state=factor * (seed + 1), velocity=seed + 2))
    summary = fr.summarize(rows, index)
    assert len(summary["calibration"]) == 60
    for r in summary["comparisons"]:
        mark = "inconclusive"
        if r["metric"] == "state":
            mark = {"golden": "better", "half": "worse"}.get(r["design"], mark)
        assert r["decision"] == mark
    with pytest.raises(ValueError, match="order"):
        fr.summarize(rows[:-1] + rows[:1], index)
