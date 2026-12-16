"""Prepare the only LCBench data used by the training and forecast jobs."""

from pathlib import Path
import sys

import numpy as np

from harness.storage import require
from scripts.learning_data import DATASETS, RUNS, read
from study.run import file_hash


def prefix(archive):
    names, a = read(archive, tuple(range(1, 21)))
    require(a.shape == (DATASETS, RUNS, 20), "Unexpected prefix")
    return names, np.ascontiguousarray(a, dtype="<f8")


if __name__ == "__main__":
    _, values = prefix(Path(sys.argv[1]))
    path = Path(sys.argv[2])
    with path.open("xb") as f:
        values.tofile(f)
    np.testing.assert_array_equal(
        np.fromfile(path, "<f8").reshape(values.shape), values, strict=True
    )
    print(file_hash(path), path.stat().st_size)
