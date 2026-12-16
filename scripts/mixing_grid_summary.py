"""Paired decisions on fresh systems with actuator quantization."""

from itertools import product

from scripts import mixing_active_summary as summary, mixing_grid as grid


def pairs():
    for n in summary.study.BUDGETS:
        for b in grid.BITS:
            track = (n, 16, f"track{b}")
            snap = (n, 16, f"snap{b}")
            yield track, snap
            yield track, (n, 16, "adaptive")
            yield snap, (n, 16, "adaptive")
            yield track, (n, 16, "spread")
        for m, b in product(("reset", "prefix"), ("adaptive", "track2")):
            yield (n, 16, m), (n, 16, b)
        for b in (3, 4, 6):
            yield (n, 16, f"track{b}"), (n, 16, "track2")


if __name__ == "__main__":
    summary.report(grid.PILOT, 59391, grid.SEEDS, grid.CONDITIONS, pairs, (102, 1122))
