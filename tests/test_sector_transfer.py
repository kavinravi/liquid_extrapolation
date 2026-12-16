import json
from itertools import product

import numpy as np
import pytest
import torch

from basisfit import Basis
from commission import installed
from harness import TASKS
from scripts import sector_contrasts as c, sector_transfer as s


def test_physical_support_and_endpoint_conventions():
    h, dt = s.calibration()
    ends = np.cumsum(dt[0])[s.ENDS]
    # .75 is open. Use exactly representable offsets even when subtracting from t = 3.
    for delay in (0.75 + 2**-30, 0.9, 1.25, 1.25 + 2**-30, 1.5):
        idx = ((ends - delay) * 4).astype(int)
        np.testing.assert_array_equal(h[0, idx], s.A * s.LINES)
        actions, _ = s.programs(1291, n=8)
        j = int((1.875 - delay) / 0.625)
        assert j == int(delay <= 1.25)
        y = actions[:, ::2, j] - actions[:, 1::2, j]
        np.testing.assert_allclose(y[:, 1], s.sensing.turn(y[:, 0]))


def test_worst_signed_risk_against_physical_delay_mixtures():
    u, mid = s.programs(1292, n=14)
    direction = np.concatenate((s.LINES, -s.LINES))
    first, second = (u[:, ::2, j] - u[:, 1::2, j] for j in (0, 1))
    w = np.linspace(0, s.BOUND, 1025)[:, None, None, None]
    q = w * first + (1 - w) * second
    actual = s.R * (q / np.linalg.norm(q, axis=-1, keepdims=True)) @ direction.T
    np.testing.assert_allclose(
        s.worst(direction, mid[..., None, :]), actual.min(0), atol=3e-8, rtol=0
    )
    assert s.worst(np.zeros(2), s.LINES[0]) == 0
    assert s.worst(-s.LINES[1], s.LINES[1]) == -s.R


@pytest.mark.parametrize("k", [1, 2, 3])
def test_minimax_equality_at_covering_radius(k):
    lines = s.unit(np.arange(k) * np.pi / k)
    mid = s.unit(np.pi / (2 * k))
    values = s.worst(np.concatenate((lines, -lines)), mid)
    assert max(0, values.max()) == pytest.approx(s.limit(k))
    assert (s.sensing.error(s.limit(k)) < 0.25) == (k == 3)
    assert s.limit(3, 0.366) > 2**-0.5 > s.limit(3, 0.36601)


def test_full_angular_cover_and_failure_of_second_command_rule():
    u, mid = s.programs(1293, n=10000)
    for method in ("midpoint", "second"):
        stats, trace = s.risk(*s.policy(method, u, mid, "raw"), mid)
        if method == "midpoint":
            assert trace["passed"].all() and stats["uncovered"] == 0
            assert stats["maximum"] == pytest.approx(
                s.sensing.error(s.limit(3)), abs=0.0001
            )
            assert stats["switched"] > 0.25
        else:
            assert 0.11 < stats["uncovered"] < 0.12


@pytest.mark.parametrize("grid", s.GRIDS)
@torch.inference_mode()
def test_selector_against_truncated_calibration_and_query(grid):
    torch.manual_seed(813)
    with installed():
        net = Basis(TASKS["commission_test"], 12, spec="liquid").eval().double()
    u, mid = s.programs(1294, n=3)
    gain, co = s.policy(net, u, mid, grid)
    h, t = s.calibration()
    duration = (
        np.array([0.625, 0.625, 0.625]) if grid == "raw" else np.array([0.625, 0.5])
    )
    v = s.sensing.encode(
        net,
        u[:, :, : len(duration)],
        np.broadcast_to(duration, (*u.shape[:2], len(duration))),
    )[..., -1, :]
    for j, stop in enumerate([6, 9, 12] if grid == "raw" else [3, 6, 9]):

        def encode(p):
            return s.sensing.encode(net, p[:, :stop], t[:, :stop])[0, -1]

        x = encode(h) - encode(np.zeros_like(h))
        cross = (v[:, ::2] - v[:, 1::2]) @ x
        scale = x @ x + 0.001 * len(x)
        np.testing.assert_allclose(cross / scale, co[..., j], atol=1e-11)
        np.testing.assert_allclose(cross**2 / scale, gain[..., j], atol=1e-11)


def test_sector_family_and_reversed_direction():
    models = json.loads(
        (c.OUT.parent.parent / "configs/commission_a.json").read_text()
    )["models"]
    names = [*s.frozen.methods(models), *s.CONTROLS]
    values = {k: 0.1 for k in c.SCORES}
    data = {
        (m, g, r): dict(values, passed=1, uncovered=0.2 if g == "raw" else 0.0)
        for m, g, r in product(names, s.GRIDS, c.SEEDS)
    }
    means, tests = c.summarize(data, names)
    assert len(means) == 78
    assert (
        len(tests)
        == len(
            {
                tuple(
                    r[k]
                    for k in (
                        "model",
                        "control",
                        "panel",
                        "comparison_panel",
                        "metric",
                        "ref",
                    )
                )
                for r in tests
            }
        )
        == 6310
    )
    for r in tests:
        if r["ref"] == "threshold":
            assert r["direction"] == (1 if r["panel"] == "shifted" else -1)
