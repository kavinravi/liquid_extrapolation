import json
from pathlib import Path

import numpy as np
import pytest
import torch

from basisfit import Basis
from commission import installed
from harness import TASKS
from scripts import frozen, stair_contrasts as analysis, stair_transfer as s


def example():
    rng = np.random.default_rng(121)
    return (
        rng.normal(size=(10, 8, 2, 17)),
        rng.normal(size=(10, 8, 2, 5)),
        rng.normal(size=(10, 8, 2, 3)),
        np.arange(80).reshape(10, 8) < 50,
    )


def test_indices_and_sensor_flags():
    t = np.arange(30600)
    reference = np.repeat(np.arange(10, 91, 5), 1800)
    flag = np.zeros_like(t)
    flag[1800 + 16] = flag[3600 + 17] = 1
    y, bad = s.windows(t, reference, t / 1000, flag)
    np.testing.assert_array_equal(y[0], np.arange(1800, 1817) / 1000 - 15)
    np.testing.assert_array_equal(bad, [True, *([False] * 15)])
    with pytest.raises(ValueError, match="Unrecognized"):
        s.windows(t, reference + 1, t / 1000, flag)


def test_no_information_from_test_run_in_pooled_controls_or_future_in_any_forecast():
    data = example()
    early, h, y, flags = data
    _, before = s.evaluate(data, None)
    early[3] += 19
    y[:] = 0
    flags[:] = ~flags
    _, after = s.evaluate(data, None)
    for m in s.FIXED:
        np.testing.assert_array_equal(before[m][:, 3], after[m][:, 3])
    swapped = s.predictions(early, h[:, :, ::-1], None)
    for m in s.FIXED:
        np.testing.assert_allclose(after[m][:, :, :, ::-1], swapped[m], atol=1e-12)
    np.testing.assert_allclose(after["filters"][0], after["filters"][1], atol=1e-12)
    h[1, 0, 0] = [-55.0, -55.0, -5.0, -55.0, -55.0]
    h[1, 0, 1] = -55.0
    valid = s.controls(early, h)["last_valid"]
    np.testing.assert_array_equal(valid[1, 0], [[5.0] * 3, [55.0] * 3])


def test_scoring_symmetry_tie_regret_and_deletion():
    _, _, truth, mask = example()
    best = np.repeat(abs(truth)[None], 2, 0)
    opposite = best[:, :, :, ::-1]
    worst = s.losses(opposite, truth)
    np.testing.assert_array_equal(worst["error"], np.ones((10, 8)))
    np.testing.assert_allclose(
        worst["regret"], abs(np.diff(abs(truth), axis=2)).mean((2, 3))
    )
    for p in (best, opposite, np.zeros_like(best)):
        a = s.losses(p, truth)
        b = s.losses(p[:, :, :, ::-1], truth[:, :, ::-1])
        for k in a.keys() - {"baseline_closer"}:
            np.testing.assert_allclose(a[k], b[k])
    half = s.losses(np.zeros_like(best), truth)
    np.testing.assert_array_equal(half["error"], 0.5)
    np.testing.assert_allclose(half["regret"], worst["regret"] / 2)
    truth[:, :, 0] = truth[:, :, 1] + 1e-10
    tied = s.losses(best, truth)
    np.testing.assert_array_equal(tied["error"], 0.5)
    np.testing.assert_array_equal(tied["regret"], 0)
    rows = list(s.summarize(best, truth, mask))
    assert [r["pairs"] for r in rows if r["omit"] == "none"] == [80, 30, 50]
    assert rows[1]["pairs"] == 72 and rows[11]["pairs"] == 70


@torch.inference_mode()
def test_one_update_and_split_match_direct_regularized_solution():
    torch.manual_seed(821)
    early, h, *_ = example()
    with installed():
        model = Basis(TASKS["commission_test"], 12, spec="swiglu").eval().double()
        actual = s.predictions(early, h, model)["net"]
        for split, n in enumerate([7, 16]):
            x = torch.zeros(2, n, 3, dtype=torch.double)
            x[0, :, 0] = 1
            x[:, :, 2] = 0.25
            if n == 7:
                x[:, 4:, 2] = 1
            positive, zero = model.features(x).numpy()
            basis = positive - zero
            a = basis[:4]
            b = basis[[7, 11, 15]] if split else basis[4:]
            y = h[3, 2, 1]
            coeff = np.linalg.solve(
                a.T @ a + 0.001 * 16 * np.eye(16), a.T @ (y[1:] - y[0])
            )
            np.testing.assert_allclose(
                actual[split, 3, 2, 1], abs(y[0] + b @ coeff), atol=1e-11
            )


def test_locked_comparisons_and_input_hash(tmp_path):
    cfg = json.loads(Path("configs/commission_dev_low.json").read_text())
    grid = list(analysis.cases(frozen.methods(cfg["models"])))
    assert len(grid) == len(set(grid)) == 4432
    p = tmp_path / "data.zip"
    p.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="Wrong data"):
        s.recordings(p)
    src = Path("results/local/inputs/epef-v2.zip")
    if src.exists():
        early, h, y, flag = s.recordings(src)
        assert early.shape == (10, 8, 2, 17) and h.shape == (10, 8, 2, 5)
        assert y.shape == (10, 8, 2, 3) and flag.sum() == 50
