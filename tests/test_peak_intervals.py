from fractions import Fraction as F
from itertools import product
import json
from math import exp
from pathlib import Path

import numpy as np
import pytest
import torch

from harness import TASKS, build_model
from latching import installed
from latching.cells import change
from latching.data import system, encode
from scripts.excitation import point
from scripts.peak_intervals import (
    RULES,
    UNIT,
    M,
    grid,
    strip,
    enclose,
    terminal,
    range_on_square,
)
from scripts.peak_reach import error, step, uniform, reachable

CFG = json.loads(Path("configs/peak_pilot.json").read_text())


def model(name):
    with installed():
        torch.manual_seed(1234)
        return build_model(TASKS["peak_slide"], CFG["models"][name], 32).eval()


@pytest.mark.parametrize("rule", RULES)
def test_strip(rule):
    for center, u, v in product(
        [-2.0, -0.1, 0.5, 0.89, 1.3, 2.3], [-5, 0, 2], [-20, -1, 4]
    ):
        p = strip(point(center), point(u), point(v), rule)
        r = 0.08 + 0.84 / (1 + exp(-u))
        nu = 0.2 + 1.5 * np.log1p(exp(v))
        h = torch.linspace(0, 1, 41, dtype=torch.float64)
        c = np.clip(center, -r, 1 + r)
        lo, hi = np.array([step((x, x), p) for x in (h * UNIT).tolist()]).T / UNIT
        for duration in (16, 21, 1000):
            y = change(
                h, h * 0 + c, h * 0 + r, h * 0 + nu, h * 0 + 1.8, h * 0 + duration, rule
            ).numpy()
            assert (lo - 1e-14 <= y).all() and (y <= hi + 1e-14).all()


@pytest.mark.parametrize(
    "name", ("cell1_adaptive", "direct8_free", "cell4_viscous", "cell8_instant")
)
@torch.inference_mode()
def test_all_words(name):
    net = model(name)
    basis = system(70001)[0]
    letters = grid(basis)
    panel = enclose(net, basis, letters)
    mem, A, W = terminal(net)
    scores = uniform(panel, len(W))
    net = net.double()
    rng = np.random.default_rng(1)
    for group in ("grid", "continuous"):
        x = rng.uniform(-1, 1, (12, 321))
        if group == "grid":
            x = np.rint(M * x) / M
            u = 0.7 * np.sin(5 * x)
            mode = np.abs(x) > 0.6
        else:
            u = rng.uniform(-1, 1, x.shape)
            mode = rng.integers(2, size=x.shape)
        dt = rng.uniform(16, 300, x.shape)
        x[:, -5:] = u[:, -5:] = mode[:, -5:] = 0
        dt[:, -5:] = 16
        inp = torch.from_numpy(encode(x, u, mode, dt, basis)).double()
        y = np.zeros(len(x))
        for col in x.T:
            y = np.clip(y, col, 1 + col)
        z = mem(inp)[:, -1]
        a = net(inp)[:, -1, 0]
        ref = float(A.lo) + z @ torch.tensor(
            [float(w.hi) for w in W], dtype=torch.float64
        )
        torch.testing.assert_close(a, ref, atol=1e-12, rtol=0)
        for sign in [-1, 0, 1]:
            inp[:, -1, 3] = sign / 64
            out = net(inp)[:, -1, 0].numpy()
            b = scores[group + ("_robust" if sign else "_clean")]
            assert np.max(np.abs(y - out)) <= float(b) + 1e-12


@pytest.mark.parametrize("rule", RULES)
@torch.inference_mode()
def test_scalar_solution(rule):
    net = model("direct1_" + rule)
    b = system(7002)[0]
    net.memory.direction.weight[0] = torch.tensor(b[0])
    net.memory.coefficients.weight.zero_()
    net.memory.coefficients.bias.zero_()
    net.read.weight.fill_(1)
    net.read.bias.zero_()
    g = grid(b)
    p = enclose(net, b, g)
    for name, e in uniform(p, 1).items():
        eps = F(1, 64) if name.endswith("robust") else F(0)
        assert eps <= e < eps + F(1, 10**6)
    for corrupted in [p[:6], p.astype(float), p.copy()]:
        corrupted[-1, -1] = 1
        with pytest.raises(ValueError, match="panel"):
            uniform(corrupted, 1)


def test_corners():
    intercept = (-3, 2)
    weights = [(-5, 1), (1, 2)]
    states = [(2, 5), (1, 2)]
    got = error(intercept, weights, states, F(1, 3), 2)
    assert got == max(
        abs(F(UNIT * b + w * x + v * z, UNIT**2) - F(1, 3))
        for b, w, v, x, z in product(intercept, *weights, [0, 7], [-1, 4])
    )
    for row in [[5, -2, 1], [-1, 1, -4], [2, -5, 0]]:
        b = system(101)[0]
        r = range_on_square(row, 3, b, True)
        for x, u, m in product([-1, 1], [-1, 1], [0, 1]):
            e = row[:2] @ (np.array([x, u]) @ b).astype("f") + m * row[2] + 3 - x
            assert float(r.lo) <= e <= float(r.hi)
    with pytest.raises(ValueError, match="Unordered"):
        reachable([[0, 1, 3, 2]] * (2 * M + 1))


def test_forbidden():
    b = system(7002)[0]
    with pytest.raises(ValueError, match="local"):
        terminal(model("global_adaptive"))
    with pytest.raises(ValueError, match="Unsupported"):
        enclose(model("cell1_affine"), b, grid(b))
