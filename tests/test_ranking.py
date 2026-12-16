"""Check prefix integrity and decisions without touching terminal outcomes."""

from collections import Counter
from itertools import product
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from harness import TASKS
from harness.evaluation import check_model
from harness.plan import assignment
import ranking as r
from scripts import ranking_contrasts as a, ranking_controls as c, ranking_export as e


def test_separation_and_balance():
    np.testing.assert_array_equal(np.sort(np.concatenate(r.FOLDS)), np.arange(35))
    np.testing.assert_array_equal(
        np.sort(np.r_[r.TRAIN, r.DEV, r.TEST]), np.arange(2000)
    )
    for start, seeds in zip((129101, 129601), r.STUDIES.values(), strict=True):

        def balanced(i):
            return Counter(
                assignment(t, s, 4) for t, s in product(r.NAMES, range(i, i + 16))
            ) == Counter({k: 8 for k in range(4)})

        assert balanced(seeds.start)
        assert not any(balanced(i) for i in range(start, seeds.start))


def test_late_training_and_half_epoch():
    y = np.broadcast_to(np.arange(1, 21, dtype=float), (2, 20)).copy()
    x, goal = r.checkpoints(y, np.array([1, 2]))
    np.testing.assert_array_equal(x, [[1, 2, 3, 4], [2, 4, 6, 8]])
    np.testing.assert_array_equal(goal, 2.5 * x)
    y[:, 8:] = 99
    x2, g2 = r.checkpoints(y, np.array([1, 2]))
    np.testing.assert_array_equal(x2, x)
    assert g2[1, -1] == 99
    with pytest.raises(ValueError):
        r.checkpoints(y, np.array([1, 5]))
    with pytest.raises(ValueError):
        r.checkpoints(y[:, :19], 2)


def test_fixed_reference():
    t = np.arange(1, 5, dtype=float)
    y = np.stack([3 * t + 7, np.log(t), 1 / t, np.full(4, 18.2)])
    out = list(c.fixed(y))
    assert len(out) == 7
    assert out[0][0] == 19 and out[2][0] == 17.5 and out[3][0] == 14.5
    np.testing.assert_allclose([out[j + 4][j] for j in range(3)], [37, np.log(10), 0.1])
    np.testing.assert_allclose([z[3] for z in out], 18.2)


def test_late_ties_and_uniform_picks():
    y = np.array([[4.0, 5, 5, 2], [3.0, 3, 3, 3]])
    incumbent = np.array([[9, 9, 8, 0], [7, 5, 5, 1]])
    mask = np.array([[1, 0, 1, 1], [1, 1, 1, 1]], bool)
    flip, stats = a.measures(y, incumbent, mask)
    assert not flip.any()
    np.testing.assert_allclose(stats["error"], [2 / 3, 0])
    np.testing.assert_allclose(stats["loss"], [4 / 3, 0])
    np.testing.assert_allclose(stats["change"], [2 / 3, 0.75])
    with pytest.raises(ValueError):
        a.measures(y, incumbent, mask & False)


def test_packing_and_groups():
    z = np.array([[2.0, 1, 2, 0, 1, 1, 0, 0, 0, 2]])
    goal = z[:, ::-1].copy()
    out = e.compact(z, goal)
    raw = np.unpackbits(out["winner"], axis=-1)[..., :10].astype(bool)
    np.testing.assert_array_equal(raw[0], z == 2)
    np.testing.assert_array_equal(raw[1], [[1, 0, 1, 0, 1, 1, 1, 1, 0, 1]])
    v = a.totals(goal, np.stack([z * 2, z], -1), raw)
    assert v["close_n"] == 3 and v["other_n"] == 2 and v["pool_n"] == 1
    for k in a.METRICS:
        assert v["pair_" + k] == v["close_" + k] + v["other_" + k]


@pytest.mark.parametrize("arm", r.ARMS)
def test_predictor(arm):
    y = np.random.default_rng(7).uniform(30, 80, (6, 4))
    x, _ = r.encode(y, y, 5)
    with r.installed():
        task = TASKS[r.NAMES[0]]
        torch.manual_seed(8)
        model = r.Predictor(task, 32, arm=arm, scaled=True)
        check_model(model, task, x)
        for p in model.parameters():
            p.data.zero_()
        np.testing.assert_allclose(model(x).detach().numpy()[..., 0] * 10, y, rtol=2e-7)


def test_panel_majority():
    row = dict(
        n=32,
        datasets=35,
        wins=31,
        ties=0,
        benefit=0.08,
        low=0.01,
        high=0.15,
        loo_min=0.03,
        loo_max=0.09,
        p_holm=0.004,
        qualified=32,
        panel="pool",
        metric="loss",
        target=0.5,
        reference=0.58,
        better=24,
        worse=11,
    )
    assert a.verdict(row) == 1
    for change in (
        dict(better=23),
        dict(datasets=29),
        dict(qualified=31),
        dict(loo_min=0),
        dict(p_holm=0.06),
        dict(reference=1.7),
    ):
        assert a.verdict(row | change) == 0
    assert (
        a.verdict(
            row
            | dict(
                wins=1,
                benefit=-0.08,
                low=-0.15,
                high=-0.01,
                loo_min=-0.09,
                loo_max=-0.03,
                worse=24,
                better=11,
            )
        )
        == -1
    )


def test_wrong_file(tmp_path):
    f = tmp_path / "unknown"
    f.write_bytes(b"")
    with pytest.raises(ValueError):
        r.read_prefix(f)


@pytest.mark.skipif(
    "RANKING_FILE" not in os.environ, reason="requires the pinned prefix"
)
def test_input_files():
    prefix = r.read_prefix(Path(os.environ["RANKING_FILE"]))
    with r.installed():
        early = []
        for k, name in enumerate(r.NAMES):
            b = TASKS[name].batches(7, 1000, 500)
            x, y = b["real"]
            q, z = b["short"]
            assert torch.equal(x[..., :2], q[..., :2]) and torch.equal(y, z)
            assert torch.all(x[..., -1] == 0.5) and torch.all(q[..., -1] == 0.2)
            expected = prefix[np.ix_(r.FOLDS[1 - k], r.TEST, [4, 9, 14, 19])].reshape(
                -1, 4
            )
            np.testing.assert_allclose(y.numpy()[..., 0] * 10, expected, atol=1e-5)
            assert len(b["id"][0]) == 200 * len(r.FOLDS[k])
            early.extend(r.FOLDS[1 - k])
    assert sorted(early) == list(range(35))
