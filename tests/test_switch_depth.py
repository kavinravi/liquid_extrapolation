from itertools import product

import numpy as np
import pytest

from scripts import switch_depth as depth


@pytest.mark.parametrize("d,q", [(2, 2), (3, 4), (4, 3), (5, 2), (7, 3)])
@pytest.mark.parametrize("skew", [True, False])
def test_enumerated_budgets(d, q, skew):
    row = depth.budgets(d, q, skew)
    cap = d - int(skew)
    words = [w for k in range(cap + 1) for w in product(range(q), repeat=k)]
    sparse = [w for w in words if len(w) == cap or sum(1 + (b != 0) for b in w) < cap]
    single = [w for w in words if len(w) != cap - 1 or not any(w)]
    assert len(words) * d == row["all"]
    assert len(sparse) * d == row["sparse"]
    assert len(single) * d == row["single"]
    if cap <= 2:
        assert row["lower"] == row["single"] == row["sparse"]
    if (d, q) == (4, 3):
        assert (row["lower"], row["sparse"]) == ((120, 128) if skew else (340, 364))


@pytest.mark.parametrize("skew", [True, False])
def test_excluding_one_layer_or_one_target(skew):
    rows = list(depth.hidden_length(5, skew))
    assert [x["hidden"] for x in rows] == list(range(6 - int(skew)))
    for pattern in [(0,), (2,), (1, 1), (0, 2)]:
        row = depth.hidden_pattern(pattern, skew)
        assert (row["anchor"] > 1e-9) == (not any(pattern))
        k = len(pattern)
        cap = 2 * (k + 1) - int(skew)
        expected = 2 * abs(np.sin((cap - k) * 0.6 / cap)) * np.sin(0.4 / (k * cap)) ** k
        assert row["target_gap"] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("skew", [True, False])
def test_all_linearized_words_against_directional_differences(skew):
    d = 4
    r, dx, jac, lengths, other = depth.linearize(d, skew, [0.03, 0.02, 0.01])
    p = jac.shape[-1]
    assert p == d + 3 * (d * (d - 1) // 2 if skew else d * d)
    v = np.random.default_rng(81354).standard_normal(p)
    change = np.einsum("bpij,p->bij", dx, v)
    scale = np.linalg.norm(change)
    change /= scale
    words = [w for k in range(d + 1 - int(skew)) for w in product(range(3), repeat=k)]
    assert lengths.tolist() == [len(w) for w in words]
    assert other.tolist() == [sum(b != 0 for b in w) for w in words]

    def measure(eta):
        out = []
        steps = r + eta * change
        for word in words:
            z = np.eye(d)[0] * 0.7 + eta * v[:d] / scale
            for b in reversed(word):
                z = steps[b] @ z
            out.append(z)
        return np.array(out)

    h = 1e-5
    np.testing.assert_allclose(
        jac @ (v / scale), (measure(h) - measure(-h)) / (2 * h), atol=5e-11, rtol=1e-8
    )
    assert depth.amplification(d, skew, "test", [1e-12, 0.025, 1e-12])["sparse"] >= 1 - 1e-12
