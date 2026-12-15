import numpy as np
import pytest

from passive import predict
from reversals import arrange, labels, observations
from scripts import rearrangement as runner
from scripts.rearrangement_contrasts import compare
from volume.diagnostics import kernel


@pytest.mark.parametrize("stride,policy", [(2, "hold"), (2, "reverse"), (32, "sparse")])
def test_matching(stride, policy):
    u = np.random.default_rng(167).uniform(-1, 1, (512, 24)).astype("f")
    x = arrange(u, policy, 67)
    order = np.argsort(u[::stride, 0])
    ordered = x[::stride][order]
    assert np.all(np.diff(ordered[:, :22], axis=0) >= 0)
    assert np.all(np.diff(ordered[:, 22]) * (1 if policy == "hold" else -1) >= 0)
    np.testing.assert_array_equal(x[:, [0, -1]], u[:, [0, -1]])
    np.testing.assert_array_equal(np.sort(x, axis=0), np.sort(u, axis=0))
    np.testing.assert_array_equal(x[1::stride], u[1::stride])
    assert np.array_equal(arrange(u, "reverse", 123)[:, :22], arrange(u, "hold", 456)[:, :22])


def test_one_reversal_changes_the_labels():
    u = np.random.default_rng(167).uniform(-1, 1, (32, 24)).astype("f")
    x = arrange(u, "one", 5)
    diff = labels(x, "edge") - labels(x, "linear")
    assert diff[0, 22] > 0.001
    assert np.all(diff[0, :22] == 0) and np.all(diff[1:] == 0)
    assert np.array_equal(arrange(u, "atoms", 5), arrange(u, "atoms", 5))
    np.testing.assert_array_equal(arrange(u, "uniform", 5), u)


def test_probe():
    n = 32
    cmd = np.ones((1, 4 * n + 1, 3))
    cmd[0, 0, :] = [-1, 1, 4]
    cmd[0, 1:, 2] = 1 / n
    dt = cmd[..., 2]
    for law in ("edge", "linear", "cubic"):
        speed = runner.query(law, n)
        np.testing.assert_allclose(1 + observations(cmd, law), speed[None], rtol=0, atol=1e-7)
        np.testing.assert_allclose(
            kernel(dt, speed[None])[0], runner.flux_matrix(speed, n).toarray(), rtol=0, atol=1e-12
        )
    grid = np.linspace(-2, 2, 8193)
    fit = dict(field=runner.FIELDS["edge"](grid), gain=0.6)
    est = runner.forecast(fit, n)
    np.testing.assert_allclose(1 + predict(fit, cmd[..., ::2])[0], est, atol=2e-12, rtol=0)
    np.testing.assert_allclose(est, runner.query("edge", n), atol=2e-8, rtol=0)


def test_full_design_inference():
    rows = [
        dict(
            law=law,
            policy=p,
            histories=n,
            seed=s,
            status="ok",
            source=str(s),
            id_ok="True",
            id=0.002,
            tracer_128=0.3,
            tracer_1024=0.1 if p == "reverse" else 0.2,
        )
        for law in runner.FIELDS
        for p in runner.POLICIES
        for n in (1024, 24576)
        for s in range(16)
    ]
    for row in rows:
        if row["law"] == "linear" and row["policy"] == "reverse" and row["seed"] == 0:
            row.update(status="failed", failure="bad conditioning")
        if row["law"] == "abs" and row["policy"] == "hold":
            row.update(id_ok="False")
    tests, pairs = compare(rows, list(range(16)))
    assert len(tests) == 10 and len(pairs) == 160
    assert sum(r["passes"] for r in tests) == 7
    assert all(r["p_holm"] == (10 / 32768 if r["passes"] else 1) for r in tests)
    with pytest.raises(ValueError):
        compare(rows[:-1], list(range(16)))
