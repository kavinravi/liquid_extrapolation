import pytest

from scripts.bridge_summary import summarize
from scripts.bridges import CASES, RULES, powers


def test_paired_measurement_budgets():
    data = [
        dict(
            n=n,
            k=k,
            q=q,
            blocks=m,
            rule=rule,
            seed=seed,
            full=1,
            mse=1,
            excess=m ** (-3 if rule == "bridge" else -2),
            lead=m**-2,
            product=m**-2,
            error_mean=0,
            lead_mean=0,
            residual=0,
        )
        for n in (256, 1024, 2048)
        for k, q in CASES
        for m in powers(n)
        for rule in RULES
        for seed in range(22401, 22417)
    ]
    rows = list(summarize(data))
    assert len(rows) == 640
    for r in rows:
        if "end_ratio" in r:
            assert r["end_ratio"] == r["blocks"] / 4
            assert r["omit_ratio"] == r["blocks"]
            if r["blocks"] > 1:
                assert r["exponent"] == 3
    with pytest.raises(ValueError, match="Unpaired"):
        list(summarize(data[1:]))
    with pytest.raises(ValueError, match="Duplicate"):
        list(summarize(data + [data[0]]))
