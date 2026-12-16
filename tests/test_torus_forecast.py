import numpy as np
import pytest
import torch

import torus
from charted import OrbitModel
from harness import TASKS
from scripts import torus_forecast as f
from torus.models import Flexible, Line


@pytest.mark.parametrize("family", torus.FAMILIES)
def test_dense_and_independent(family):
    q = f.queries(45991, family, "oblique", n=9)
    x = q["x"].numpy()
    law = torus.system(45991, family, "oblique")
    times = q["steps16"][:5, 1, :, 0].sum(0).numpy()
    np.testing.assert_allclose(q["target16"][4, 1], torus.target(x, times, law), rtol=0, atol=5e-9)
    assert q["steps64"].shape == (64, 2, 9, 1)


@torch.no_grad()
def test_identical_generator_and_solver_cancellation():
    torch.manual_seed(910)
    with torus.installed():
        task = TASKS["torus_shear_unit"]
        q = f.queries(45991, "shear", "unit", n=8)
        for name, m in (
            ("learned_4", OrbitModel(task, 32, frame="learned", steps=4)),
            ("flex_physical_4", Flexible(task, 32, frame="physical", steps=4)),
            ("mean_4", Line(task, 32, rule="mean", steps=4)),
        ):
            for p in m.parameters():
                p.uniform_(-0.003, 0.003)
            r, table, raw = f.assess(task, name, m, q, True)
            assert len(table) == (6 if hasattr(m, "chart") else 14)
            assert len(set(v["deploy"] for v in table)) == len(table)
            assert torch.equal(raw["swap_" + name], raw["prediction"])
            assert r["solver_delta"] < 1e-8 and r["velocity_delta"] < 1e-7
            for k in f.fo.TIMES:
                assert (
                    abs(
                        r[k] ** 2
                        - r["adaptive_" + k] ** 2
                        - r["solver_" + k] ** 2
                        - r["cross_" + k]
                    )
                    < 1e-15
                )
    v = torch.ones(4, 10, 2, dtype=torch.double)
    assert f.partition(v, 2 * v, v)["cross_short"] == -2
