import itertools

import numpy as np
import pytest
from scipy.linalg import expm

from readouts import generate
from scripts import unitary as u
from scripts.endpoint_shift import features

rng = np.random.default_rng


def test_against_direct_skew_least_squares():
    x, y = rng(37).normal(size=(2, 10, 5))
    d = []
    for i, j in itertools.combinations(range(1, len(x)), 2):
        g = np.zeros((len(x), len(x)))
        g[i, j], g[j, i] = 1, -1
        d.append(g)
    cols = np.stack([(g @ x).ravel() for g in d], axis=1)
    v, _, rank, _ = np.linalg.lstsq(cols, y.ravel(), rcond=u.CUT)
    G, r, _ = u.orthogonal_fit(x, y)
    assert rank == r
    np.testing.assert_allclose(np.tensordot(v, d, axes=1), G, atol=1e-12)


def test_waves_and_translations():
    U = u.transform()
    np.testing.assert_allclose(U.conj().T @ U, np.eye(u.DIM), atol=1e-15)
    c = np.array([[0.89, -0.44], [0.2, 1.03]])
    steps = [u.Step(u.real(U.conj().T @ u.operator(a.reshape(1, 1, 2)) @ U)) for a in c]
    for k in ("id", "switch", "mixed", "fine", "long", "chain"):
        x = generate(933, k, 12)
        start = x[:, 0, :2].astype(float)
        truth = start + (c[x[..., 2].astype(int)] * x[..., 4:5]).sum(1)
        np.testing.assert_allclose(
            features(start, u.BAND) @ U, u.real_features(start, u.BAND), atol=1e-14
        )
        for refresh in (True, False):
            z = u.run(x, steps, refresh)
            np.testing.assert_allclose(z, u.real_features(truth, u.BAND), atol=1e-12)
            for rule in ("linear", "end", "ratio", "refresh"):
                np.testing.assert_allclose(u.decode(z, rule), u.real_features(truth, 2), atol=1e-12)
        if k == "id":
            np.testing.assert_allclose(u.run(x, steps, held=True), z, atol=1e-12)
        if k == "switch":
            with pytest.raises(ValueError):
                u.run(x, steps, held=True)


@pytest.mark.parametrize("fluid,band", [(True, 2), (False, 2), (True, 4), (False, 4), (False, 0)])
def test_generator_on_signed_modes_and_recovery(fluid, band):
    g = rng(144)
    q = u.waves(band)
    coeff = (g.normal(size=q.shape) + 1j * g.normal(size=q.shape)) * 0.025
    v = (coeff + coeff[::-1].conj()) / 2
    v[len(v) // 2] = [0.4, 0.8]
    if fluid:
        v -= q * (v * q).sum(1, keepdims=True) / np.maximum(1, (q * q).sum(1, keepdims=True))
    beta = v.reshape(2 * band + 1, 2 * band + 1, 2)
    A = u.operator(beta)
    for i, k in enumerate(u.K):
        cols = np.zeros(u.DIM, complex)
        for j, p in enumerate(u.K):
            if np.max(abs(k - p)) <= band:
                cols[j] = 2j * np.pi * k @ beta[tuple(p - k + band)]
        np.testing.assert_allclose(A[:, i], cols, atol=1e-14)
    if fluid:
        np.testing.assert_allclose(A + A.conj().T, 0, atol=1e-14)
    x = u.transform() @ g.normal(size=(u.DIM, 8))
    fit, rank, _ = u.infer_velocity(x, A @ x, band, fluid)
    assert rank == (len(q) + 1 if fluid else len(q) * 2)
    np.testing.assert_allclose(fit, beta, atol=1e-12)


def test_orthogonality_and_order():
    g = rng(56)
    A = g.normal(size=(2, u.DIM, u.DIM))
    A = (A - A.swapaxes(1, 2)) * 0.4
    steps = [u.Step(a) for a in A]
    x = generate(9, "switch", 6)
    z = u.real_features(x[:, 0, :2].astype(float), u.BAND)
    for j in range(x.shape[1]):
        for i in range(len(x)):
            z[i] = z[i] @ expm(A[int(x[i, j, 2])] * float(x[i, j, 4]))
    observed = u.run(x, steps)
    np.testing.assert_allclose(z, observed, atol=1e-12)
    np.testing.assert_allclose((z * z).sum(axis=1), u.DIM, atol=1e-10)
    a, b = [u.run(generate(33, k, 12), steps) for k in ("mixed", "fine")]
    np.testing.assert_allclose(a, b, atol=1e-12)
    assert np.max(abs(u.run(x, steps, True) - z)) > 0.1
    z[0, 0] = -1
    assert u.decode(z, "ratio")[0, 0] == -5


@pytest.mark.parametrize("model", u.MODELS)
def test_delayed_moments(model):
    arrays = rng(54).normal(size=(13, 13, 14, 2))
    f = arrays[..., 0] + 1j * arrays[..., 1]
    G, trace = u.fit(f + f[::-1, ::-1].conj(), model)
    assert trace["rank"] > 0
    u.Step(G)
    if model not in u.NORMALIZE:
        np.testing.assert_allclose(G[:, 0], 0, atol=1e-11)


def test_measurement_and_all_readouts():
    import readouts
    from scripts import unitary_study as study

    class Capture:
        def save(self, stem, **arrays):
            self.result = stem, arrays

    archive = Capture()
    x = {k: generate(98, k, 80) for k in readouts.SPLITS}
    values = {k: np.cos(2 * np.pi * a[:, 0, 0]) for k, a in x.items()}
    y = values.pop("train")
    z = rng(569).normal(size=(13, 13, 14))
    coeff = (z + z[::-1, ::-1]).astype(complex)
    tests = study.evaluate(
        archive, dict(model="reference", task="sample", noise=0.0), x, values, y, [coeff, coeff]
    )
    assert [r["head"] for r in tests] == ["linear", "end", "ratio", "refresh"]
    stem, data = archive.result
    assert stem == "sample_0_reference"
    for row in tests:
        h = row["head"]
        for k, v in values.items():
            assert row[k] == np.sqrt(np.mean((v - data[h + "_" + k]) ** 2))
    assert sum(len(study.heads(m)) for m in u.MODELS) == 27


def test_registered_units_and_decisions():
    from scripts import unitary_summary as s

    assert len(s.VERSIONS) == 27
    assert set(sum(s.pairs(), ())) == set(s.MODELS)
    assert len(s.MODELS) == 62
    assert ("noisy_fluid4_refresh", "noisy_fluid2_refresh") in s.pairs()
    assert ("clean_field4_linear", "clean_wide") in s.pairs()
    g = {}
    for p, m, j in itertools.product(s.pc.PANELS, s.MODELS, s.pc.SEEDS):
        g[p, m, j] = dict(
            id=0.07,
            switch=0.03 if "fluid4_linear" in m else 0.12,
            chain=0.5,
            first=True,
            id_ok=m != "gru" or j != s.pc.SEEDS[1],
        )
    tests, draws = s.compute(g)
    assert len(tests) == 2904 and len(draws) == 30976
    assert min(r["p_holm"] for r in tests) == pytest.approx(2904 * 2**-31)
    for r in tests:
        if r["metric"] == "chain":
            assert r["direction"] == 0 and r["ties"] == 32
        elif r["control"] == "gru":
            assert r["qualified"] == 31 and r["direction"] == 0
        elif r["control"] == "liquid":
            assert r["direction"] == 1
            if r["metric"] == "margin":
                assert r["both"]
