"""Numerical checks and a concrete indistinguishable pair for a local linearization."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from extension.flow import STEP
from resonance import law, simulate
from scripts.compare import write_csv
from src.pilot import ROOT
from study.run import file_hash, write_json


def merge(first, second):
    m, p = first
    n, q = second
    return n @ m, p + m.T @ q @ m


def word(d, g, eta, modes):
    for m in modes:
        s = (g / d) ** (m - 0.5)
        yield math.sqrt(d) * np.array([[0.0, 1 / s], [-s, 0]]), eta * np.diag([s, 1 / s])


def schedule(d, g, eta, n):
    p, b, modes = [1.0], [0.0], []
    for _ in range(n):
        high = abs(p[-1]) <= 1
        modes.extend((int(high), 0))
        a = -g if high else -d
        weight = eta * (g / d) ** (high - 0.5) * (1 - a)
        b.append(b[-1] + p[-1] ** 2 * weight)
        p.append(p[-1] * a)
    return np.array(p), np.array(b), modes


def jacobian(p, b, x):
    r = np.square(x[:, None])
    return p[-1] / p[1:] * ((1 + b[1:] * r) / (1 + b[-1] * r)) ** 1.5


def short(d, g, eta):
    """Match the zero-state response and its slope. An initial position breaks this match."""
    hi = eta * math.sqrt(g / d) * (1 + g)
    lo = eta * math.sqrt(d / g) * (1 + d)

    def grow(x):
        return -g * x / np.sqrt(1 + hi * x**2)

    # Uniform over the boundary of the square by oddness, up to a sampling check.
    t = np.linspace(-0.08, 0.08, 2049)
    edge = np.full_like(t, 0.08)
    p = np.r_[t, edge]
    q = np.r_[edge, t]
    first = q + grow(p)
    second = q + (grow(-0.4 + p) - grow(-0.4 - p)) / 2
    sample = np.stack((p, q, first, second), -1)
    if np.min(np.maximum(abs(first), abs(second))) < 0.00225:
        raise ArithmeticError("The sampled separation violates the bound")

    u = 0.05
    x = 0.4 / math.sqrt(g**2 - 0.16 * hi)
    commands = torch.zeros(4, 87, 3, dtype=torch.double)
    commands[:, :, 2] = STEP
    commands[2:, 0, 0] = x
    commands[:, (1, 3), 1] = 1
    commands[:, 7::2, 1] = 1
    commands[:, 2, 0] = torch.tensor([u, -u] * 2, dtype=torch.double)
    commands[:, 4, 0] = torch.tensor([-grow(u), grow(u)] * 2, dtype=torch.double)
    z = grow(-0.4 + np.array([u, -u])) - grow(np.array([u, -u]))
    center = np.mean(d * z / np.sqrt(1 + lo * z**2))
    commands[2:, 6, 0] = float(center)
    y = simulate(commands, d, g, eta)[..., 0]
    y32 = simulate(commands.float().double(), d, g, eta)[..., 0].float()
    if (commands[..., 0].abs() > 0.6).any() or y[2:, -1].abs().min() <= 1 / 3:
        raise ArithmeticError("Out of range")
    torch.testing.assert_close(y[:2, 4], torch.zeros(2, dtype=y.dtype), atol=1e-14, rtol=0)
    torch.testing.assert_close(y[2, 6:], -y[3, 6:], rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(y[2:, 4].numpy(), z, atol=1e-14)
    return commands.numpy(), y.numpy(), y32.numpy(), sample


def run():
    folder = ROOT / "results/sweeps/pulse_blocks"
    folder.mkdir(parents=True, exist_ok=True)
    cfg = ROOT / "configs/resonance_replication.json"
    raw = ROOT / "results/local/pulse_blocks/raw"
    raw.mkdir(parents=True, exist_ok=False)
    table, paths, singular = [], [], []
    for seed in [6719, *json.loads(cfg.read_text())["seeds"]]:
        d, g, eta = law(seed, True)
        x, y, rounded, sample = short(d, g, eta)
        table.append(
            dict(
                seed=seed,
                d=d,
                g=g,
                eta=eta,
                min_grid=np.abs(sample[:, 2:]).max(1).min(),
                zero_residual=np.abs(y[:2, 4]).max(),
                zero_slope=g**2 / (1 + eta * math.sqrt(g / d) * (1 + g) * 0.05**2) ** 1.5,
                block_gap=abs(y[2, 4] - y[3, 4]),
                min_amplitude=np.abs(y[2:, -1]).min(),
                peak=np.abs(y).max(),
                zero_residual_rounded=np.abs(rounded[:2, 4]).max(),
                min_amplitude_rounded=np.abs(rounded[2:, -1]).min(),
            )
        )
        for row in range(4):
            for j, (u, m, dt) in enumerate(x[row]):
                paths.append(
                    dict(
                        seed=seed,
                        row=row,
                        index=j,
                        pulse=u,
                        mode=int(m),
                        duration=dt,
                        position=y[row, j],
                        rounded_position=rounded[row, j],
                    )
                )
        full = dict(commands=x, positions=y, rounded=rounded, boundary=sample)
        for n in (1, 2, 3, 4, 6, 8, 12, 16, 32, 64):
            p, b, modes = schedule(d, g, eta, n)
            t = np.linspace(0, 1 / 256, 8 * n + 1)
            starts = np.sqrt(t / b[-1])
            j = jacobian(p, b, starts)
            sv = np.linalg.svd(j, compute_uv=False)
            full.update({f"modes{n}": modes, f"starts{n}": starts, f"j{n}": j, f"sv{n}": sv})
            rank = np.linalg.matrix_rank(j)
            for i, value in enumerate(sv):
                singular.append(
                    dict(
                        seed=seed,
                        n=n,
                        index=i + 1,
                        value=value,
                        relative=value / sv[0],
                        numerical_rank=rank,
                    )
                )
        np.savez_compressed(raw / f"system-{seed}.npz", **full)
    write_csv(folder / "examples.csv", table)
    write_csv(folder / "paths.csv", paths)
    write_csv(folder / "jacobians.csv", singular)
    sources = [Path(__file__), ROOT / "resonance/__init__.py", cfg, ROOT / "notes/pulse_blocks.md"]
    write_json(
        folder / "manifest.json",
        dict(
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={p.name: file_hash(p) for p in folder.glob("*.csv")}
            | {"raw/" + p.name: file_hash(p) for p in raw.glob("*.npz")},
        ),
    )


if __name__ == "__main__":
    run()
