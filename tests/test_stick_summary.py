import pytest

from scripts.stick_summary import qualify


def test_crossing_and_decomposition():
    row = dict(
        passed=1,
        far=0.03,
        far_early=0.03,
        far_late=0.03,
        far_bias=0.018,
        far_contrast=0.024,
        far_memory_floor=0.04,
        far_time_floor=0.05,
        far_additive_floor=0.031,
    )
    qualify(row, "far")
    assert row["far_cross"] == 1
    for change in [
        dict(passed=0),
        dict(far_memory_floor=0.02),
        dict(far_time_floor=0.0300009),
        dict(far_additive_floor=0.03),
    ]:
        x = row | change
        qualify(x, "far")
        assert x["far_cross"] == 0
    with pytest.raises(ValueError, match="decomposition"):
        qualify(row | dict(far=0.031), "far")
    with pytest.raises(ValueError, match="decomposition"):
        qualify(row | dict(far_bias=0.001), "far")
