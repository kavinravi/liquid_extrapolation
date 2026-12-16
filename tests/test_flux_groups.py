"""MagNet confirmation has a second, cross-material similarity restriction."""

import pytest

from scripts.flux_groups import panels


def test_training_in_another_material_and_all_development_are_excluded():
    rows = [
        dict(material=mat, partition=part, row=i, sequence=str(i), loop_start=t)
        for i, (mat, part, t) in enumerate(
            (
                ("3C92", "unused", ""),
                ("3C95", "fit_fast", ""),
                ("A", "test_dense", "42"),
                ("B", "test_dense", ""),
                ("B", "test_dense", "0"),
                ("A", "fit_dense", ""),
                ("B", "test_dense", "10"),
                ("3C92", "test_dense", "11"),
            )
        )
    ]
    groups = [1, 2, 1, 2, 3, 4, 4, 5]
    result = list(panels(rows, groups))
    assert [(r["row"], r["separate"], r["loop"]) for r in result] == [
        (2, 0, 1),
        (3, 0, 0),
        (4, 1, 1),
        (6, 0, 1),
    ]
    with pytest.raises(ValueError):
        list(panels(rows, groups[:-1]))
