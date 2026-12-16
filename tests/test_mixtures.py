from itertools import product

import numpy as np
import pytest
from scipy.linalg import eigvalsh, helmert

from scripts.mixture_contrasts import (
    N,
    SEEDS,
    basis,
    extreme,
    produce,
    summarize,
    decide,
)
from scripts.mixture_export import gram, moment


def test_integrating_all_partners_not_pooled_rows():
    rng = np.random.default_rng(5)
    index = np.repeat(np.arange(6), [2, 1, 3, 2, 2, 1])
    x = rng.normal(size=(len(index), 4))
    want = np.zeros((3, 3))
    for group in (0, 1):
        triples = np.array(
            list(product(*(x[index == 3 * group + j] for j in range(3))))
        )
        want += (triples @ triples.swapaxes(1, 2)).mean(0) / 8
    np.testing.assert_allclose(moment(x, index, 3), want)
    with pytest.raises(ValueError):
        moment(x[index != 1], index[index != 1], 3)


def test_resubmitted_signs_and_volts():
    a = np.arange(N)
    b = np.roll(a, 1)
    p = np.arange(N * 4, dtype=float).reshape(N, 4, 1) / 100
    d = p[a] - p[b]
    both = np.stack([d, -d], 1).reshape(-1, 4, 1)
    result = gram(p, both, p * 0.5, (a, a, b))
    r = p[..., 0] * 50
    np.testing.assert_allclose(result, r @ r.T / 4, atol=1e-11)
    both[3] += 1
    with pytest.raises(ValueError, match="Inconsistent"):
        gram(p, both, p * 0.5, (a, a, b))


def test_check_generalized_spectrum_independent_solver():
    rng = np.random.default_rng(33)
    t, d = rng.normal(size=(2, N, N))
    t = t.T @ t + np.eye(N)
    d = d + d.T
    for q, h in zip(basis(t), (np.eye(N), helmert(N).T), strict=True):
        s, v = extreme(np.stack([d, -d]), t, q)
        want = eigvalsh(h.T @ d @ h, h.T @ t @ h)
        np.testing.assert_allclose(s[0], want[[0, -1]])
        np.testing.assert_allclose(s[1], -s[0, ::-1])
        np.testing.assert_allclose(np.linalg.norm(v, axis=-2), 1)
    with pytest.raises(ValueError, match="Singular"):
        list(basis(np.ones_like(t)))


def test_better_worst_case_can_still_lose_on_specific_instrument():
    d = np.eye(N)
    a = d * 0.5
    b = d * 0.25 + np.ones_like(d) * 0.85 / N
    directions = {}
    data = list(produce("rapid", dict(fixed=a, common=b, persist=d), directions))

    def get(i, k, j=""):
        (r,) = [
            r
            for r in data
            if r["model"] == i and r["control"] == j and r["metric"] == k
        ]
        return r[str(SEEDS[0])]

    assert get("fixed", "all") < get("common", "all")
    assert get("fixed", "all_margin", "common") == pytest.approx(-0.25)
    assert get("common", "all_margin", "fixed") == pytest.approx(-0.6)
    assert get("common", "balanced_margin", "fixed") == pytest.approx(0.25)
    assert get("common", "mean") == pytest.approx(1.1**0.5)
    assert get("common", "pairs") == pytest.approx(0.5)
    assert get("common", "sphere") == pytest.approx((0.25 + 0.85 / N) ** 0.5)


def test_family_including_ineligible_and_deterministic_methods():
    ok = {f"m{i}": np.ones(24, dtype=bool) for i in range(18)}
    ok["m2"][-1] = False
    data = []
    for grid in ("ordinary", "novel", "rapid"):
        d = np.eye(N)
        m = {k: np.stack([d] * (len(SEEDS))) * (0.1 if k == "m0" else 0.4) for k in ok}
        m.update(persist=d, linear=d * 0.3, refit=d * 0.9)
        if grid == "rapid":
            m["mirror"] = d * 0.6
        data.extend(produce(grid, m, {}))
    means, tests = summarize(data, ok)
    assert len(means) == 64 and len(tests) == 5859

    def pick(i, j, k):
        return next(
            r
            for r in tests
            if r["model"] == i and r["control"] == j and r["metric"] == k
        )

    assert pick("m0", "m1", "all")["direction"] == 1
    assert pick("m1", "m0", "balanced_margin")["direction"] == -1
    assert pick("m0", "m2", "mean")["p"] == 1
    assert pick("persist", "refit", "mean")["p"] == 1
    assert decide(pick("m0", "m1", "all") | dict(benefit=0.04)) == 0
    with pytest.raises(ValueError):
        summarize(data[:-1], ok)
