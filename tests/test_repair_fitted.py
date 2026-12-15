import numpy as np
import torch
from scripts.repair_fitted import guard, measure
from scripts.phase_variable import sample
from scripts.interference_depth import alternatives


def test_absorbing_failure_keeps_causal_prefix():
    a = torch.ones(2, 6, 3, dtype=torch.cdouble)
    a[0, 3, 0] = float("nan")
    a[1, 2, 1] = 1e10
    reset = torch.zeros(2, 3, dtype=torch.cdouble)
    b, norm, bad = guard(a, torch.full((2, 6), False), reset)
    assert norm[0, 3].isnan() and norm[1, 2] == 1e10
    assert bad.int().sum(1).tolist() == [3, 4]
    assert (b[bad] == 0).all() and (b[~bad] == 1).all()
    _, _, again = guard(b, bad, reset)
    assert (again == bad).all()


def test_panel():
    x, rate = sample(123, 7, 0.32, "fixed")
    param = rate[0, 0]
    ref = dict(alternatives(x, np.broadcast_to(param, rate.shape), 2))
    rows, data = measure(x, param, ref["full"], ref["full"], ref["scan2"], (2, 4, 7))
    assert len(rows) == 102 and len(data) == 102
    for r in rows:
        if r["n"] == 2 and r["scans"] >= 2:
            assert r["terminal"] < 1.0e-12
        assert r["terminal"] == r["discrepancy"]
