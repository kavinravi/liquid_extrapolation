"""Reproduce and recover the two matched pairs of ill-conditioned Path observations."""

import argparse
import json
from unittest.mock import patch

import numpy as np

from harness.storage import require
from scripts import switch_active
from scripts.switch_acquisition_continuation import CONTINUATION, fit_block, restart, verify
from scripts.switch_acquisition_replication import NAME, run
from scripts.sweep_summary import OUT
from study.run import configure

PAIRED = "switch_acquisition_pairs"
MATCH = {57717: ("grid_minus", "4.02742034758303e-11"), 57719: ("lossy", "5.821685320064242e-11")}


def manifest(name, seed):
    return json.loads((OUT / name / str(seed) / "manifest.json").read_text())


def check(first, final):
    verify(first, final)
    seed = first["seed"]
    if seed == 57717:
        second = manifest(CONTINUATION, seed)
        verify(second, final)
        require(second["error"] == "Uncertified regression gap " + MATCH[seed][1], "Changed pair")


def recover(seed, replay):
    first = manifest(NAME, seed)
    stops = [first["error"], "Uncertified regression gap " + MATCH[seed][1]]

    def solve(x, y, skew, tol):
        try:
            return fit_block(x, y, skew, tol)
        except RuntimeError as err:
            if not stops or str(err) != stops[0]:
                raise
        b, info = restart(x, y, skew, tol)
        print(seed, stops.pop(0), "recovered", info, flush=True)
        return b, info

    np.random.seed(seed)
    with patch.object(switch_active, "fit_block", solve):
        run(PAIRED, seed, replay)
    require(not stops, "Missing limit stops")
    check(first, manifest(PAIRED, seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    for seed in MATCH:
        recover(seed, args.replay)
