from itertools import product

import pytest

from scripts.conformance import check, difference, exhaustive, follow


def test_small_complete_and_ambiguous():
    base = [0, 1, 1, 1, 0, 0]
    rows = [
        (i, bytes(w), follow(base, i, w))
        for i in range(2)
        for d in range(4)
        for w in product(range(3), repeat=d)
    ]
    assert exhaustive(2, rows, 2)["move"] == base
    # Knowing only one-step successors by color leaves the extra state unconstrained.
    with pytest.raises(ValueError, match="Compatible alternative"):
        exhaustive(2, [row for row in rows if len(row[1]) <= 1], 1)
    with pytest.raises(ValueError, match="Inconsistent"):
        exhaustive(2, rows + [(0, b"", 1)], 1)
    assert difference(base, [0, 1], base, [0, 1], [0, 1]) is None


def test_access_bounds_and_diversion():
    result = check()
    assert [r["forests"] for r in result["counts"]] == [1, 24, 348, 3968]
    assert all(
        r.get("defects", 0) == r.get("local", 0) + r.get("other", 0) for r in result["counts"]
    )
    assert result["alternative"]["word"] == [0, 0, 0, 0, 0, 1, 1]
    assert len(result["alternative"]["emit"]) == 12


def test_replication_detects_the_first_ambiguous_size():
    from scripts.boundary_replication import bound, verify

    rows = [(i, b"", i) for i in range(2)]
    rows.extend((i, bytes([j]), (i + j) % 2) for i in range(2) for j in range(3))
    base, alt = bound(2, rows)
    assert len(alt["emit"]) == 3
    assert len(verify(base, alt, rows)) == 3
    with pytest.raises(ValueError, match="training mismatch"):
        verify(base, alt, rows + [(0, b"", 1)])


def test_trained_rules_without_generator():
    import json

    from scripts.byte_certificate import analyze
    from scripts.conformance import BASE
    from scripts.soft_witness import verify

    model = json.loads((BASE / "boundary.json").read_text())
    witnesses = json.loads((BASE / "witnesses.json").read_text())["fits"]
    target = [[model["move"][a::3] for a in range(3)], model["emit"]]
    assert len(witnesses) == 5
    for item in witnesses.values():
        training_target = dict(item, target=target)
        assert verify(training_target) > 0
        assert all(r["power"] is not None for r in analyze(training_target) if r["bits"] >= 5)
