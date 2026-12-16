import csv

import numpy as np
import pytest

from scripts import storage_summary as s


def test_pool_inputs_and_query_average():
    with (s.OUT / s.base.NAME / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    seeds = range(49001, 49017)
    pooled = list(s.pool(rows, s.base.SIZE, seeds))
    pick = [
        r
        for r in rows
        if r["query"] == "affine"
        and r["method"] == "moment"
        and r["width"] == "64"
        and int(r["record"]) >= 6
    ]
    errors = []
    for seed in seeds:
        x = [r for r in pick if int(r["seed"]) == seed]
        errors.append(
            np.sqrt(
                np.average(
                    [float(r["vector"]) ** 2 for r in x], weights=[int(r["windows"]) for r in x]
                )
            )
        )
    (result,) = [
        r
        for r in s.summarize(pooled, seeds)
        if r["query"] == "affine"
        and r["method"] == "moment"
        and r["width"] == 64
        and r["group"] == "fast"
    ]
    assert result["vector"] == pytest.approx(np.mean(errors))
    assert result["windows"] == 485
    with pytest.raises(ValueError, match="Invalid recording"):
        list(s.pool(rows + [rows[0]], s.base.SIZE, seeds))
    with pytest.raises(ValueError, match="Missing recording"):
        list(s.pool(rows[1:], s.base.SIZE, seeds))
