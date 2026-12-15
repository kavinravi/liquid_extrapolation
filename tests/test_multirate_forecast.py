import numpy as np
import pytest

from scripts.multirate_forecast import geometry, past, predictions, references
from scripts.multirate_scores import analyze, groups, scores
from scripts.multirate_verify import block_queries, reconstruct


def test_causal_hypothetical_end():
    u = np.arange(100)
    t = np.arange(64, 100)

    def predict(x):
        return x.sum(1).astype(float)

    pred = predictions(predict, u, t, 4, True)
    alternate = reconstruct([predict(w) for w in block_queries(u, t, 4)], t, 4)
    for rule in pred:
        np.testing.assert_allclose(pred[rule], alternate[rule])
    for i, now in enumerate(t):
        cut = predictions(predict, u[:now], np.array([now]), 4, True)
        for method in pred:
            assert pred[method][i] == cut[method][0]
        assert pred["shift"][i] == sum(range(now - 48, now))
        base = now - now % 4
        assert pred["left"][i] == sum(range(base - 48, base))
        virtual = np.pad(u[:now], (0, 8), mode="edge")
        y = [sum(virtual[end - 48 : end]) for end in range(base, base + 9, 4)]
        a = now % 4 / 4
        for n, method in [(2, "linear"), (3, "quadratic")]:
            assert pred[method][i] == pytest.approx(
                np.polyval(np.polyfit(range(n), y[:n], n - 1), a)
            )
    with pytest.raises(ValueError):
        past(u, np.array([47]))


def test_linear_identifiability_and_validation_only_choice():
    rng = np.random.default_rng(11)
    x, z = rng.normal(size=(100, 48)), rng.normal(size=(20, 48))
    y = x[:, 3] - 0.42 * x[:, 4]
    v = z[:10, 3] - 0.42 * z[:10, 4]
    s, rank, defect, gain = geometry(x, z)
    assert len(s) == rank == 49
    assert defect.max() < 1e-12
    a, b = (np.column_stack((np.ones(len(m)), m)) for m in (x, z))
    np.testing.assert_allclose(gain, np.linalg.norm(b @ np.linalg.pinv(a), axis=1))
    _, rank, defect, _ = geometry(x[:8], z)
    assert rank == 8 and defect.min() > 0
    picked = [(name, r) for name, r, sel, pred in references(x, y, z, v) if sel]
    z[10:] -= 1
    again = [(name, r) for name, r, sel, pred in references(x, y, z, v) if sel]
    assert len(picked) == 5 and picked == again and ("fir", 1e-7) in picked


def test_phase_indexing():
    times = np.arange(801, 1000)
    y = times.astype(float)
    for k, n in [(2, 100), (4, 150)]:
        sets = list(groups(times, k))
        assert sets[0][1].sum() == n and sets[1][1].sum() == n - 1
        selected = list(scores({}, {"shift": y, "validation": np.zeros(5)}, y, times, k))
        assert len(selected) == k + 2
        for row in selected:
            assert row["rmse"] == (1 if row["split"] == "earlier" else 0)


def test_inventory_and_decisions():
    records = []
    seeds = range(1, 13)
    for system in ("dryer", "exchanger"):
        for k in (2, 4):
            times = np.arange(801, 1000)
            y = np.zeros(len(times))
            for seed in (0, *seeds):
                names = (
                    [
                        f"{level}_{cell}"
                        for level in ("fine", "block")
                        for cell in ("gru", "liquid", "affine", "swiglu")
                    ]
                    if seed
                    else ["mean"] + ["fir", "polynomial", "quadratic", "gaussian"] * 4
                )
                for i, name in enumerate(names):
                    value = 1.0 if name == "fine_liquid" else 3.0
                    info = dict(
                        task=f"sparse_{system}_{k}",
                        model=name,
                        seed=str(seed),
                        chosen=str(seed > 0 or i <= 4),
                        qualified="True",
                        validation_rmse="0.1",
                    )
                    pred = dict(shift=y + value)
                    if name.startswith("block_"):
                        pred.update(left=y + 5, linear=y + 4, quadratic=y + 1)
                    records.extend(scores(info, pred, y, times, k))
    summary, tests, pairs = analyze(records, seeds)
    assert len(records) == 5140 and len(summary) == 500
    assert len(tests) == 24 and len(pairs) == 288
    # Block predictions tie the training-mean predictor and must fail in this case.
    assert sum(r["passes"] for r in tests) == 8
    assert all(r["passes"] == (r["model"] == "fine_liquid") for r in tests)
    for r in records:
        if r["model"] == "mean":
            r["rmse"] = 6
    _, tests, _ = analyze(records, seeds)
    assert sum(r["passes"] for r in tests) == 16
