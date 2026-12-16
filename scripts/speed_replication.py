"""Repeat the decoder comparison on unseen systems."""

import argparse

from scripts.speed_study import run

SEEDS = tuple(range(54101, 54165))
NAME = "speed_replication"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("--replay", action="store_true")
    opts = parser.parse_args()
    for seed in SEEDS[opts.worker :: 2]:
        run(seed, opts.replay, f"{NAME}/{seed}", protocol=NAME)
