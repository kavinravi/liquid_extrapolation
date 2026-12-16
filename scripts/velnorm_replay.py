"""Use the same numerical checks as the parent, changing only the model and study names."""

import argparse
from unittest.mock import patch

import curves
from scripts import curves_replay
from velnorm import NEW

STUDIES = ("velnorm_pilot", "velnorm_replication")


def check_failure(item, error):
    with patch.object(curves_replay, "MODELS", NEW):
        curves_replay.check_failure(item, error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    with (
        curves.installed(),
        patch.object(curves_replay, "STUDIES", STUDIES),
        patch.object(curves_replay, "MODELS", NEW),
    ):
        curves_replay.run(args.study, args.worker, args.shards)
