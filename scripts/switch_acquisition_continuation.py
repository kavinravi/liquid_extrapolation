"""Complete one interrupted acquisition draw under its original error bound."""

import argparse
import json
from unittest.mock import patch

import numpy as np

from harness.storage import require
from scripts import switch_active
from scripts.motifs_fit import RADIUS, fit_block, project
from scripts.sweep_summary import OUT
from scripts.switch_acquisition_replication import NAME, SEEDS, run
from study.run import configure

CONTINUATION = "switch_acquisition_continuation"
LIMIT = 100000


def restart(x, y, skew, tol):
    """ADMM with a fixed penalty on the diagonal design from switch_active.regression."""
    s = x.diagonal()
    require(np.array_equal(x, np.diag(s)) and s.max() > 0, "Expected a nonzero SVD design")
    h, c = s**2, y * s
    rho = np.sqrt(h.max() * max(h.min(), 1e-12 * h.max()))
    b = project(c / (h + rho), skew)
    u = np.zeros_like(b)
    for j in range(1, 1000001):
        a = (c + rho * (b - u)) / (h + rho)
        b = project(a + u, skew)
        u += a - b
        if j % 25 == 0:
            # Same normal-cone certificate as fit_block in diagonal coordinates.
            e = np.linalg.norm(b * h - c + rho * u, axis=0)
            size = np.divide(e, h, out=np.full_like(e, 2 * RADIUS), where=h > 0)
            size = np.minimum(size, 2 * RADIUS)
            gap = (2 * e - h * size) @ size
            if gap <= tol**2:
                return b, [h.min(), h.max(), j + LIMIT, max(0.0, gap), np.linalg.norm(b @ x - y)]
    raise RuntimeError(f"Uncertified restart gap {gap}")


def verify(original, complete):
    files = {k: v for k, v in original["files"].items() if k.startswith("raw/")}
    law, tau, budget, method, *_ = original["key"]
    prefix = f"raw/t{int(100 * tau)}_{budget}_{law}_{method.split('_')[0]}"
    require(
        original["seed"] == complete["seed"] in SEEDS
        and original["status"] == "interrupted"
        and original["error"].startswith("Uncertified regression gap ")
        and prefix + ".npz" in files
        and f"{prefix}_{method}.npz" not in files
        and files.items() <= complete["files"].items(),
        "Changed or incomplete first attempt",
    )


def recover(seed, replay):
    original = json.loads((OUT / NAME / str(seed) / "manifest.json").read_text())
    require(original.get("status") == "interrupted", "Expected an interrupted draw")
    attempts = []

    def solve(x, y, skew, tol):
        try:
            return fit_block(x, y, skew, tol)
        except RuntimeError as err:
            if str(err) != original["error"] or attempts:
                raise
        matrix, stats = restart(x, y, skew, tol)
        attempts.append(stats)
        print(seed, original["error"], "recovered", stats, flush=True)
        return matrix, stats

    np.random.seed(seed)
    with patch.object(switch_active, "fit_block", solve):
        run(CONTINUATION, seed, replay)
    require(len(attempts) == 1, "Failed to reproduce the stop")
    verify(original, json.loads((OUT / CONTINUATION / str(seed) / "manifest.json").read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS, nargs="+")
    parser.add_argument("--replay", action="store_true")
    configure()
    args = parser.parse_args()
    for seed in args.seed:
        recover(seed, args.replay)
