"""Give the stochastic norm estimator inside logm a deterministic stream per draw."""

import argparse

import numpy as np

from scripts.switch_acquisition import run
from study.run import configure

NAME = "switch_acquisition_replication"
SEEDS = tuple(range(57701, 57733))
PILOT_SEED = 57649


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", choices=("pilot", "0", "1"))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    draws = (PILOT_SEED,) if args.worker == "pilot" else SEEDS[int(args.worker) :: 2]
    for s in draws:
        np.random.seed(s)
        run(NAME, s, args.replay)
