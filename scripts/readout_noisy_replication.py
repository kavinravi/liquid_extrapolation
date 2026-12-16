"""Fresh designs for learning the missing direction with a fixed noisy measurement budget."""

import argparse

from scripts.readout_noisy import run

NAME = "readout_noisy_replication"
SEEDS = tuple(range(52101, 52197))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    for seed in SEEDS[args.worker :: 2]:
        run(f"{NAME}/{seed}", seed, args.replay, NAME)
