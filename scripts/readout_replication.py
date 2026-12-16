"""Apply the unchanged sensor recovery panel on new draws."""

import argparse

from scripts.readout_study import run

PARENT = "readout_replication"
NAME = "readout_recovery"
SEEDS = tuple(range(51101, 51125))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    for seed in SEEDS[args.worker :: 2]:
        run(
            PARENT,
            f"{NAME}/{seed}",
            seed,
            args.replay,
            protocols=("readout_identification", "readout_replication"),
        )
