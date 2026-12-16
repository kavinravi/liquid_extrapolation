import itertools

import numpy as np
import pytest

from ranktree import RankTree
from ranktree.batch import predict


def partitions(x, start, m):
    p = np.full(m, 0.5)
    if start:
        ref = x[start - m : start]
        p = np.array([(1 + (ref < q).sum()) / (m + 2) for q in x[start : start + m]])
    if m == 1:
        yield p, 1.0
        return
    yield p, 0.5
    left, right = partitions(x, start, m // 2), partitions(x, start + m // 2, m // 2)
    for (a, u), (b, v) in itertools.product(left, right):
        yield np.r_[a, b], u * v / 2


@pytest.mark.parametrize("likelihood", [False, True])
def test_partitions(likelihood):
    x = np.array([0.2, 0.1, 0.5, 0.7, -0.2, 1.1, 1.0, 0.7])
    arms = list(partitions(x, 0, len(x)))
    assert len(arms) == 26
    p, w = map(np.array, zip(*arms))
    assert w.sum() == 1.0
    z = np.diff(x) <= 0
    out = []
    for i in range(len(x)):
        past = np.arange(i % 2, i, 2)
        q = p[:, past]
        weights = np.where(z[past], q, 1 - q) if likelihood else np.exp(-0.5 * (z[past] - q) ** 2)
        out.append(2 * np.average(p[:, i], weights=w * weights.prod(axis=1)) - 1)
    tree = RankTree(len(x), likelihood=likelihood)
    np.testing.assert_allclose([tree.step(v) for v in x], out, atol=1e-14)
    np.testing.assert_allclose(predict(x, likelihood=likelihood), out, atol=1e-14)


@pytest.mark.parametrize("n", [1, 2, 7, 64, 517, 4096])
@pytest.mark.parametrize("likelihood", [False, True])
def test_stream_and_causality(n, likelihood):
    x = np.random.default_rng(41109).normal(size=(3, n))
    y = predict(x, likelihood=likelihood)
    stop = n // 2 + 1
    altered = x.copy()
    altered[:, stop:] += 50
    np.testing.assert_array_equal(y[:, :stop], predict(altered, likelihood=likelihood)[:, :stop])
    np.testing.assert_array_equal(y, predict(np.exp(x), likelihood=likelihood))
    for row, out in zip(x, y, strict=True):
        tree = RankTree(n, likelihood=likelihood)
        np.testing.assert_allclose([tree.step(v) for v in row], out, rtol=0, atol=1e-11)
        with pytest.raises(ValueError):
            tree.step(0)


def test_compression_and_input():
    with pytest.raises(ValueError):
        RankTree(2, cap=3)
    tree = RankTree(2048, cap=64)
    with pytest.raises(ValueError):
        tree.step(float("nan"))
    x = np.random.default_rng(48).normal(size=tree.horizon)
    for i, v in enumerate(x):
        assert abs(tree.step(v)) <= 1
        if i and i % 128 == 0:
            for k, block in enumerate(tree.samples):
                m = 2**k
                if m <= i:
                    j = (i // m) * m
                    assert len(block) == min(64, m)
                    ref = np.sort(x[j - m : j])
                    if m <= 128:
                        np.testing.assert_array_equal(block, ref[:: max(1, m // 64)])
                    else:
                        # Repeated merging bounds CDF error even when retained items differ.
                        assert np.isin(block, ref).all()
                        gap = np.searchsorted(block, ref) / 64 - np.arange(m) / m
                        assert abs(gap).max() <= (k - 6) / 128
                else:
                    assert not block
