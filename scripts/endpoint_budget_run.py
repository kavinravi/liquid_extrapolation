"""Reproduce the unchanged equal-budget pilot on 48 independent draws."""

import argparse
from pathlib import Path

from scripts import endpoint_budget as pilot

NAME = "endpoint_budget_replication"
SEEDS = range(50201, 50249)
WORKERS = 4

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int, choices=range(WORKERS))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    assert len(SEEDS) == 48 and pilot.PILOT not in SEEDS
    (pilot.OUT / NAME).mkdir(exist_ok=True)
    protocol = [Path(__file__), pilot.ROOT / "notes/endpoint_budget_replication.md"]
    for seed in SEEDS[args.worker :: WORKERS]:
        pilot.run(seed, f"{NAME}/{seed}", args.replay, protocol)
