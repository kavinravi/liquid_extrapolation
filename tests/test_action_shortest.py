from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from scripts.action_shortest import D, candidate, coefficients, envelopes, linear_search
from scripts.action_analysis import softmax
from scripts.action_census import risk
from scripts.projective_search import B, exp_bound, nonlinear_search, prepare, push
from scripts.simplex_certificate import S, exp_minus, enclosed


def problem(seed, n):
    rng = np.random.default_rng(seed)
    rules = rng.integers(n, size=(3, n))
    colors = np.arange(n) % 2
    w = rng.normal(0, 0.034, size=(3, n, n))
    for matrix, op in zip(w, rules, strict=True):
        matrix[np.arange(n), op] += 0.52
    decoder = np.eye(2)[colors] + rng.normal(0, 0.05, size=(n, 2))
    return w.tolist(), decoder.tolist(), rules, colors


def exhaustive(args, q, limit):
    w, decoder, rules, colors = args
    h = np.eye(len(colors))
    s = np.arange(len(colors))
    logits = 6 * np.array(w)
    for k in range(1, limit + 1):
        scores = h @ decoder
        if (scores.argmax(1) != colors[s]).any():
            return k
        if k < limit:
            s = rules[:, s].flatten()
            if q:
                h = (np.vstack([h @ a for a in softmax(logits)])) ** q
                h /= h.sum(1, keepdims=True)
            else:
                h = softmax(np.vstack([h @ a for a in logits]))
    return None


@pytest.mark.parametrize("n", [2, 4, 9])
def test_exact_first_error_against_enumeration(n):
    for seed in range(10):
        args = problem(seed, n)
        found, _ = linear_search(*args, 8)
        length = exhaustive(args, 1, 8)
        assert (len(found) if found else None) == length
        seq = candidate(*args, 1, 8)
        if seq:
            assert len(seq) >= length


@pytest.mark.parametrize("n", [3, 10])
def test_probability_caps_include_every_prefix(n):
    w, b, rules, _ = problem(102, n)
    lo, hi = coefficients(w)
    p = softmax(6 * np.array(w))
    assert (p * D >= lo).all() and (p * D <= hi).all()
    levels = envelopes(lo, hi, rules, 5)
    sets = levels[0].T / D
    h, s = np.eye(n), np.arange(n)
    for level in levels:
        assert np.max(h @ sets.T - level[s] / D) < 1e-14
        h = np.vstack([h @ a for a in p])
        s = rules[:, s].flatten()


def test_measured_erasure_word_has_no_shorter_counterexample():
    from scripts.action_shortest import models
    from scripts.ratio_certificate import wrong_gap

    key = "single_staged_probe_erase12/2591/linear"
    w, b, rules, colors = next(args for k, _, args, _ in models() if k == key)
    word = [8, 0, 0, 0, 1, 1, 2, 1]
    assert wrong_gap(w, b, word, rules.tolist(), colors.tolist(), 1) > 0
    assert linear_search(w, b, rules, colors, 7)[0] is None
    assert len(linear_search(w, b, rules, colors, 8)[0]) == 8


@pytest.mark.parametrize("q", [None, 2, 4])
def test_all_small_nonlinear_words(q):
    for seed in range(8):
        args = problem(seed, 4)
        expected = exhaustive(args, q, 8)
        result, _ = nonlinear_search(*args, q, 8, 25)
        assert (len(result) if result else None) == expected


def test_unsigned_exponential_digits_and_reciprocal():
    values = np.array([0, 1, 255, 256, -257, -16 * B, -3 * B, B + 525, 2 * B, 38673413])
    for val, left, right in zip(values, exp_bound(values, 0), exp_bound(values, 1), strict=True):
        a, b = exp_minus(Fraction(abs(int(val)), B))
        lower, upper = (
            (Fraction(a, S), Fraction(b, S)) if val <= 0 else (Fraction(S, b), Fraction(S, a))
        )
        assert Fraction(int(left), B) <= lower <= upper <= Fraction(int(right), B)


@pytest.mark.parametrize("q", [None, 2, 4])
def test_ratio_vertices_with_exact_arithmetic(q):
    w = problem(3, 4)[0][1]
    weights = [enclosed(row, 6) for row in w]
    ops = prepare(w, q)
    rng = np.random.default_rng(20)
    lo = rng.integers(0, B // 8, size=(8, 4))
    hi = lo + rng.integers(0, B // 8, size=(8, 4))
    lo[np.arange(8), np.arange(8) % 4] = hi[np.arange(8), np.arange(8) % 4] = B
    low, high, pivots = push(lo, hi, ops, q)
    for a, b, p, left, right in zip(lo, hi, pivots, low, high, strict=True):
        for x in product(*zip(a.tolist(), b.tolist(), strict=True)):
            for j in range(4):
                if j == p:
                    assert left[j] == right[j] == B
                    continue
                if q:

                    def column(i, side):
                        return sum(row[i][side] * v for row, v in zip(weights, x, strict=True))

                    minimum = Fraction(column(j, 0), column(p, 1)) ** q
                    maximum = Fraction(column(j, 1), column(p, 0)) ** q
                else:
                    diff = sum(
                        v * (Fraction(r[j]) - Fraction(r[p])) for r, v in zip(w, x, strict=True)
                    )
                    gap = 6 * diff / sum(x)
                    lower, upper = exp_minus(abs(gap))
                    minimum, maximum = (
                        (Fraction(lower, S), Fraction(upper, S))
                        if gap <= 0
                        else (Fraction(S, upper), Fraction(S, lower))
                    )
                assert Fraction(int(left[j]), B) <= minimum <= maximum <= Fraction(int(right[j]), B)


@pytest.mark.parametrize("q", [1, 2, 4, None])
def test_complete_census_matches_direct_word_by_word(q):
    words = []
    w, decoder, rules, colors = problem(1, 3)
    # Force a difference to exercise both sides of the sign test.
    decoder[2] = decoder[2][::-1]
    logits = np.array(w) * 6
    probabilities = softmax(logits)
    for length in range(1, 5):
        for seq in product(range(3), repeat=length):
            state = seq[0]
            h = np.eye(3)[state]
            for token in seq[1:]:
                state = rules[token, state]
                if q:
                    h = (h @ probabilities[token]) ** q
                    h /= h.sum()
                else:
                    h = softmax(h @ logits[token])
            if (h @ decoder).argmax() != colors[state]:
                words.append(seq)
    census = []
    if q == 1:
        linear_search(w, decoder, rules, colors, 4, census=census)
    else:
        nonlinear_search(w, decoder, rules, colors, q, 4, 25, census=census)
    assert sorted(tuple(s) for s, gap in census if gap > 0) == sorted(words)


def test_sampling_weights_and_label_filter():
    x = np.array([[0, 0, 0], [0, 1, 2], [1, 1, 2], [0, 0, 2]], dtype=np.uint8)
    y = np.full(x.shape, -100)
    y[0, 1] = 0
    y[1, 1] = 1
    r = risk([[0, 0], [1, 1]], 2, (x, y, x[:2]))
    assert Fraction(r["probability"]) == Fraction(3, 10)
    assert Fraction(r["rare_probability"]) == Fraction(99, 200)
    assert (r["train_hits"], r["labeled_hits"], r["test_hits"]) == (3, 1, 1)
