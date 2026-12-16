import math

import numpy as np

from scripts import broad_comparisons as b


def test_pairing_and_dropped_physical_records():
    scores = {}
    arms = {"fitted": b.SEEDS, "fixed": (0,)}
    for m, seeds in arms.items():
        for s in seeds:
            sq, n = [], []
            for i, j in enumerate(b.RECORDS["fast"]):
                x = 2 if m == "fixed" else float(i + s % 2)
                scores[m, s, "fast", "short", j] = dict(rmse=x, windows=i + 1)
                sq.append(x * x)
                n.append(i + 1)
            scores[m, s, "fast", "short", 0] = dict(
                rmse=math.sqrt(np.average(sq, weights=n)), windows=sum(n)
            )
    row = b.compare(scores, arms, "fitted", "fixed", "fast", "short", "short")
    assert row["n"] == 24 and row["records"] == 4 and row["favorable"] == 2
    assert row["minimum"] == -1.5 and row["maximum"] == 1.5
    assert row["sd"] > 0 and row["drop_min"] < row["benefit"] < row["drop_max"]
    assert row["without_9"] == 2 - (math.sqrt(14 / 6) + math.sqrt(36 / 6)) / 2
    assert len(set(map(frozenset, b.contrasts()))) == 40
