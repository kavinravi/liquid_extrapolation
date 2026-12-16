"""Independent noisy training and held-out selection on fresh systems."""

import argparse
from pathlib import Path

from scripts import endpoint_noise_run as earlier, endpoint_select as sel

NAME = "endpoint_select_replication"
TRAIN = "endpoint_extra"
SEEDS = range(47601, 47633)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    assert not set(SEEDS).intersection(earlier.SEEDS) and sel.p.PILOT not in SEEDS
    protocol = [Path(__file__), sel.ROOT / "notes/endpoint_select_replication.md"]
    for directory in (TRAIN, NAME):
        (sel.OUT / directory).mkdir(exist_ok=True)
    for seed in SEEDS[args.worker :: 2]:
        train = f"{TRAIN}/{seed}"
        sel.p.run(seed, train, args.replay, protocol)
        sel.run(seed, train, f"{NAME}/{seed}", args.replay, protocol)
