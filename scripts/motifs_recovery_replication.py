"""Estimate the generators independently in the existing paired draws."""

import argparse

from scripts.motifs_recovery import run
from study.run import configure

NAME = "motifs_recovery_replication"
PARENT = "motifs_replication"
SEEDS = tuple(range(57101, 57133))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int, choices=range(2))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    for s in SEEDS[args.worker :: 2]:
        run(PARENT, s, args.replay, protocol=NAME)
