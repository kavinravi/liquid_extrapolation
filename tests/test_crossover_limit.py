import numpy as np
import pytest
from scipy.special import ndtr

from scripts.crossover_limit import grid, bracket, bounds


def test_analytic_minimum_inside_bracket():
    for phi in (0.0, 0.001, np.pi / 4, 3.14, 4.71):
        lengths = np.array([0.05, 0.4, 1.2, 2.0, 4.0])
        v = lengths[:, None] * np.array([np.cos(phi), np.sin(phi)])
        b = bracket(*grid(v, 128))
        best = ndtr(-lengths).mean()
        assert b["lower"] <= best + 1e-15 and best <= b["upper"] + 1e-15
    with pytest.raises(ValueError):
        grid(v, 7)


def test_pooled_angles_and_transport():
    data = {(r["panel"], r["deadline"]): r for r in bounds(959311)}
    assert len(data) == 10
    assert data["transport", "long"]["lower"] == 0.5
    for r in data.values():
        assert 0 <= r["lower"] <= r["upper"] <= 0.5
        assert r["upper"] - r["lower"] < 0.0005
    for t in ("short", "long"):
        each = [r["lower"] for (p, k), r in data.items() if k == t and p != "all"]
        assert np.mean(each) <= data["all", t]["upper"]
