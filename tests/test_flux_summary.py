"""Make per-waveform reporting fail closed on a mismatched panel."""

from itertools import product

import numpy as np
import pytest

from flux import summary
from flux.data import META, PAST, FEATURES
from scripts.flux_export import compact
from scripts.flux_summary import TARGETS, detail, errors, outcomes
from harness.plan import assignment, load_config
from pathlib import Path
from collections import Counter
from flux import installed


def test_choices_and_balance():
    with installed():
        a, b = [
            load_config(Path(f"configs/flux_pilot_{i}.json")) for i in ("low", "high")
        ]
    assert len(a["models"]) == 32 and a["models"] == b["models"]
    assert a | {"training": b["training"]} == b
    assert a["training"] | {"learning_rate": 0.003} == b["training"]
    assert a["training"]["learning_rate"] == 0.001

    def balanced(start):
        return Counter(
            assignment(t, s, 4) for t, s in product(a["tasks"], range(start, start + 4))
        ) == Counter({i: 2 for i in range(4)})

    assert balanced(a["seeds"][0])
    assert not any(balanced(k) for k in range(131101, a["seeds"][0]))


def test_reading_matched_directions_and_ties():
    x = np.zeros((5, 16, FEATURES), dtype="f")
    x[:, 0, PAST - 4] = -0.01
    x[:, -2, META + 3] = -0.00999
    y = np.zeros((5, 16, 1), dtype="f")
    y[:, -1, 0] = [0, 1, 1, 1, -1]
    q, d, r = outcomes(x, y)
    e = errors(r["approach"], q, d)
    assert e["agree"] == 3 and e["oppose"] == 1
    assert e["sign_error"] == 0.3 and e["balanced"] == 0.5
    x[2, -2, META + 3] = -0.009
    with pytest.raises(ValueError):
        outcomes(x, y)
    with pytest.raises(ValueError):
        errors(d, d, d)


def test_endpoint_checks():
    rng = np.random.default_rng(146)
    y = rng.normal(size=(12, 16, 1)).astype("f")
    goals = {
        k: (np.repeat(y, 4, axis=1) if k.endswith(("_linear", "_measured")) else y)
        for k in TARGETS
    }
    raw = {k: v + rng.normal(size=v.shape).astype("f") for k, v in goals.items()}
    s = {k + "_" + m: v for k, r in summary(raw, goals).items() for m, v in r.items()}
    out = {k: v[None, None] for k, v in compact(raw, goals).items()}
    q = y[:, -1, 0].astype(float)
    d = np.ones(len(y))
    e = detail(out, 0, 0, q, d, s)
    assert e["events"] == 12 and e["coarse_max"] > 0
    for key in (
        "coarse_rmse",
        "loop_terminal",
        "loop_measured_wrong",
        "loop_short_wrong",
    ):
        with pytest.raises(ValueError):
            detail(out, 0, 0, q, d, s | {key: float(s[key]) + 1})
