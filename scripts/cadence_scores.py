"""Run the interval diagnostics with the variable-duration task registry."""

import argparse
from pathlib import Path
from unittest.mock import patch

from cadence import installed
from scripts import exposure_scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    with patch.object(exposure_scores, "installed", installed):
        exposure_scores.run(**vars(p.parse_args()))
