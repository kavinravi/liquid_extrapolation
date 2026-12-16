"""Run the unchanged pilot on new seeds with separate, independently verified archives."""

import argparse
from pathlib import Path

from scripts.endpoint_noisy import PILOT, ROOT, run
from scripts.sweep_summary import OUT

NAME = "endpoint_noise_replication"
SEEDS = range(47501, 47533)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    replay = parser.parse_args().replay
    assert PILOT not in SEEDS and len(SEEDS) == 32
    (OUT / NAME).mkdir(exist_ok=True)
    for seed in SEEDS:
        run(
            seed,
            f"{NAME}/{seed}",
            replay,
            [Path(__file__), ROOT / "notes/endpoint_noise_replication.md"],
        )
