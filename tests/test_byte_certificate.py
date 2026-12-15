from itertools import product
import pytest

from scripts.byte_certificate import S, choose, nearest, step


def test_exact_integer_cap_against_enumeration():
    d = 15
    rule = [[0, 1], [1, 0]]
    table = [[[11, 4], [5, 10]], [[1, 14], [13, 2]]]
    out = choose(d, table, [[3, -3], [-2, 2]], rule, [0, 1])
    legal = []
    for a, i, t, r in product(range(2), range(2), range(2), range(3)):
        state, cmd = [0, 0], [0, 0]
        state[i], state[1 - i] = d - r, r
        cmd[a], cmd[1 - a] = d - t, t
        p = sum(cmd[k] * state[j] * table[k][j][rule[a][i]] for j in range(2) for k in range(2))
        legal.append((state, cmd, p, d**3 - p, rule[a][i]))

    def succeeds(q):
        return all(d * p**q // (p**q + r**q) >= d - 1 for _, _, p, r, _ in legal)

    expected = next(q for q in range(1, 65) if succeeds(q))
    assert expected == out["power"] and expected > 1
    assert out["corner"] is not None
    for state, cmd, _, _, target in legal:
        h = step(state, cmd, table, expected)
        assert h[target] >= d - 1 and sum(h) == d


def test_reject_ambiguous_or_wrong():
    with pytest.raises(ArithmeticError):
        nearest((S // 2 - 1, S // 2 + 1), 15)
    t = [[[8, 8], [0, 15]]]
    assert not choose(15, t, [[1, 0], [0, 1]], [[0, 1]], [0, 1])["power"]
    assert not choose(15, t, [[0, 0], [0, 1]], [[0, 1]], [0, 1])["power"]
    with pytest.raises(ValueError):
        step([15, 0], [14], t, 2)
    with pytest.raises(ValueError):
        step([15, 0], [15], [[[0, 0], [0, 0]]], 2)
