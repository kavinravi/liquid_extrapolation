import numpy as np
import pytest

from ranktree import revise


def test_full_rank_split_and_grid():
    rng = np.random.default_rng(31467)
    for n in (2, 3, 8, 79, 1023, 1024, 1055, 4096):
        x = rng.normal(size=n)
        change = n // 3
        x[change:] += 0.84
        cut, value = revise.split(x)
        grid, t, den = revise.design(n)
        order = x.argsort()
        score = (n * (order[None, :-1] < grid[:, None]).cumsum(1) - grid[:, None] * t) / den[
            grid - 1, None
        ]
        # The selected threshold must do at least as well after optimizing its time.
        assert value + 1e-12 >= np.abs(score).max()
        levels = np.unique(np.where(abs(abs(score) - abs(score).max()) < 1e-12)[1]) + 1
        values = np.array(
            [
                abs(n * (x[:-1] <= x[order[level - 1]]).cumsum() - t * level) / den
                for level in levels
            ]
        )
        assert any(v.argmax() + 1 == cut and abs(v.max() - value) < 1e-12 for v in values)
    x = np.arange(128, dtype=float)
    cut, value = revise.split(x)
    assert cut == 64 and abs(value - np.sqrt(32)) < 1e-14
    estimates = revise.segments(x)
    np.testing.assert_allclose(estimates[1], np.tile(revise.ranks(x[:64]), 2))
    # A monotone sequence repeatedly splits until the contrast drops under the threshold.
    for y, m in zip(estimates[2:], (4, 8, 16), strict=True):
        np.testing.assert_allclose(y, np.tile(revise.ranks(x[:m]), 128 // m))


@pytest.mark.parametrize("n", [2, 58, 1026])
def test_pairing_and_restore(n):
    rng = np.random.default_rng(5153)
    x = rng.normal(size=(3, n))
    swaps = rng.random((3, n // 2)) < 0.5
    pred, loss = revise.select(x, swaps)
    y, d = revise.chosen(pred, loss, swaps)
    for i, row in enumerate(x):
        for j in (0, 1):
            loc = 2 * np.arange(n // 2) + (swaps[i] != j)
            z = row[loc ^ 1] <= row[loc]
            independent = revise.candidates(row[loc][None])[:, 0]
            np.testing.assert_array_equal(pred[:, i, loc], independent)
            np.testing.assert_allclose(loss[:, i, j], (((independent + 1) / 2 - z) ** 2).mean(1))
            np.testing.assert_array_equal(y[i, loc], independent[d[i, j]])
    np.testing.assert_allclose(
        revise.refit(pred, d),
        np.stack([pred[a, i] / 2 + pred[b, i] / 2 for i, (a, b) in enumerate(d)]),
    )
    np.testing.assert_array_equal(y, revise.chosen(*revise.select(x, ~swaps), ~swaps)[0])
    with pytest.raises(ValueError):
        revise.select(x[:, :-1], swaps)
    if n > 2:
        with pytest.raises(ValueError, match="Tied"):
            revise.select(x * 0, swaps)


def test_window():
    rng = np.random.default_rng(617)
    x = rng.normal(size=139)
    for w in (1, 32, 512):
        y = revise.window(x, w)
        for i in range(len(x)):
            a = x[max(0, i - w) : i + w + 1]
            assert y[i] == 2 * ((a < x[i]).sum() + 1) / (len(a) + 1) - 1


def test_reused_anchors_and_unseen_targets():
    from scripts import revision_test as panel

    data = panel.sample(31861, 64, 5)
    base, _ = panel.hidden.compare(data, 4, 31861)
    d, rows, choices = panel.compare(data, 4, 31861)
    np.testing.assert_allclose(d["out"][:, :, :5], base["out"][:, :, [0, 2, 4, 3, 10]], atol=1e-13)
    assert len(rows) == 100 and len(choices) == 3
    for counts in choices:
        assert sum(counts[k] for k in revise.NAMES) == 20
    # The selection computation cannot depend on the hidden labels or sensor gains.
    changed = data | {"sign": -data["sign"], "polarity": -data["polarity"]}
    alt, _, _ = panel.compare(changed, 4, 31861)
    for key in ("selected", "random", "refit", "choice", "loss"):
        np.testing.assert_array_equal(alt[key], d[key])
