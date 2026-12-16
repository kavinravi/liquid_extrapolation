"""Run the registered 32 paired draws with their original training and noise banks."""

import argparse

from scripts.planar_contrasts import PARENT, SEEDS
from scripts.planar_recovery_replication import NAME as PRIOR
from scripts.unitary_study import run
from study.run import configure

NAME = "unitary_replication"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    for seed in SEEDS[args.worker :: 4]:
        run(PARENT, f"{PRIOR}/{seed}", f"{NAME}/{seed}", seed, args.replay, protocol=NAME)
