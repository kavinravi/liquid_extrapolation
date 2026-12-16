"""Recover planar flows on the 32 paired draws, retaining the pilot design."""

import argparse

from scripts.planar_contrasts import PARENT, SEEDS
from scripts.planar_recovery import run
from study.run import configure

NAME = "planar_recovery_replication"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    for seed in SEEDS[args.worker :: 2]:
        run(PARENT, f"{NAME}/{seed}", seed, args.replay, protocol=NAME)
