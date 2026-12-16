import numpy as np
import pytest
import torch

import motifs
from scripts import motifs_curvature as c


@pytest.mark.parametrize("kind", ["skew", "full", "direct"])
def test_derivatives(kind):
    word = motifs.ORDERS["three"]
    tokens = motifs.generate(784, word, "CAB", "train", 6).astype(float)
    x = tokens[:, 0, :4]
    t = tokens[..., -1]
    t[0] = 1.55
    theta = c.constrain(c.initial(88, kind) * 6, kind)
    # Leave room for the central difference in the unprojected coordinates.
    theta *= 0.98
    model = c.inject(theta, kind)
    args = (kind, x, motifs.letters(word), c.basis(t))
    value, jac = c.predict(theta, *args)
    target = model(torch.from_numpy(tokens))[:, -1, 0]
    np.testing.assert_allclose(value, target.detach().numpy(), rtol=0, atol=2e-13)
    if kind != "direct":
        for row, v in zip(jac, target, strict=True):
            grad = torch.autograd.grad(v, tuple(model.parameters()), retain_graph=True)
            native = torch.nn.utils.parameters_to_vector(grad).numpy()
            np.testing.assert_allclose(3 * row, native, rtol=0, atol=2e-12)
    for j, delta in enumerate(np.eye(len(theta)) * 1e-6):
        slope = c.predict(theta + delta, *args, grad=False) - c.predict(
            theta - delta, *args, grad=False
        )
        np.testing.assert_allclose(slope / 2e-6, jac[:, j], rtol=1e-6, atol=5e-9)


@pytest.mark.parametrize("name", motifs.SYSTEMS)
def test_native_roundtrip(name):
    law = motifs.system(1, name)
    a, g = motifs.physical(law)
    theta = c.pack(g, a, "full")
    torch.testing.assert_close(
        c.inject(theta, "full").rates(), torch.from_numpy(a), rtol=0, atol=1e-13
    )
    t = motifs.generate(5, motifs.ORDERS["two"], law[-1], "chain", 80)
    observed = motifs.observe(t, law)
    for kind in ("full", "direct"):
        model = c.inject(c.pack(g, a, kind), kind)
        pred = model(torch.from_numpy(t).double())[:, -1, 0].detach().numpy()
        np.testing.assert_allclose(pred, observed, atol=1e-12, rtol=0)


def test_gn_step():
    word = motifs.ORDERS["four"]
    tokens = motifs.generate(23, word, "CAB", "train", 1024).astype(float)
    x, order, t = tokens[:, 0, :4], motifs.letters(word), tokens[..., -1]
    theta = c.initial(17, "full")
    y = c.predict(theta * 1.01, "full", x, order, c.basis(t), grad=False)
    start = c.predict(theta, "full", x, order, c.basis(t), grad=False)
    final, trace = c.fit(theta, "full", x, order, t, y)
    assert trace["theta"].shape == (4, 52)
    assert trace["accepted"].all()
    pred = c.predict(final, "full", x, order, c.basis(t), grad=False)
    assert np.linalg.norm(pred - y) < 0.05 * np.linalg.norm(start - y)
    with pytest.raises(ValueError):
        c.basis(t * 2)


def test_gauss_comparison_family():
    from itertools import product
    from scripts import motifs_gauss_summary as g

    data = {}
    for p, d, m, s in product(g.main.PANELS, g.main.ORDERS, g.ALL + g.main.MODELS, g.SEEDS):
        y = 0.01 if m in g.FITS else 0.25
        data[p, d, m, s] = dict(
            first=True,
            id_ok=not (s == 57123 and m == "clean_cold_full" and p == "sign" and d == "four"),
            probe=y,
            swap=y,
            chain=y,
            id=0.1,
            difference=y,
            floor=0.2,
            zero_probe=0.8,
            zero_swap=0.8,
            zero_chain=0.8,
        )
    tests, draws, thresholds, changes = g.compute(data)
    assert (
        len(tests + thresholds) == 2304 and len(draws) == 156 * 3 * 32 and len(changes) == 120 * 32
    )
    assert len(list(g.exposed(data))) == 19 * 6 * 32
    for t in tests:
        assert t["direction"] == int(t["control"] not in g.FITS and t["qualified"] == 32)
    for t in thresholds:
        assert t["direction"] == int(t["metric"] == "floor" and t["qualified"] == 32)
    from scripts import motifs_batch_summary as batch

    for p, d, m, s in product(g.main.PANELS, g.main.ORDERS, batch.MODELS, g.SEEDS):
        data[p, d, m, s] = data[p, d, "noisy_cold_direct", s]
    tests, draws, thresholds, changes = batch.compute(data)
    assert len(tests + thresholds) == 662 and len(draws) == 45 * 3 * 32
    assert all(t["direction"] == int(t["control"] == "noisy_copy_full") for t in tests)


def test_aggregated_proposals_and_batching():
    from scripts import motifs_batch as b

    a = c.initial(700, "direct")
    step = np.zeros_like(a)
    step[0] = 5.0
    trace = dict(
        theta=np.tile(a, (128, 1)),
        step=np.tile(step, (128, 1)),
        proposal=np.tile(a + step, (128, 1)),
        accepted=np.zeros(128, bool),
        final=a,
    )
    mean, _ = b.aggregate(trace, False)
    np.testing.assert_allclose(mean, a, atol=1e-14)
    raw, _ = b.aggregate(trace, True)
    np.testing.assert_allclose(raw, c.constrain(a + step / 10, "direct"), atol=1e-14)
    tokens = motifs.generate(58217, motifs.ORDERS["four"], "CAB", "train", 32768).astype(float)
    x, t = tokens[:, 0, :4], tokens[..., 8]
    order = motifs.letters(motifs.ORDERS["four"])
    y = c.predict(a, "direct", x, order, c.basis(t), grad=False)
    for sizes in b.SIZES.values():
        updated, hist, _ = b.continuation(a, x, order, t, y, sizes)
        np.testing.assert_allclose(updated, a, atol=1e-12)
        assert tuple(hist[f"residual_{j}"].size for j in range(4)) == sizes


def test_late_descent():
    from scripts.motifs_window import window, avg_decay

    for j, n in enumerate((64, 32, 16, 8)):
        blocks = np.ones(8) * 4
        blocks[-(8 >> j) :] = 1
        assert window(blocks) == n
    assert window(np.zeros(8)) == 64
    assert avg_decay(np.array([-np.eye(4), np.zeros((4, 4))])) == 0.5
    with pytest.raises(ValueError):
        window(np.full(8, np.nan))


def test_validation_selection_and_family():
    from itertools import product
    from scripts import motifs_validation as val, motifs_validation_summary as report

    theta = c.initial(320, "direct")
    final = np.tile(theta, (128, 1))
    trace = dict(
        theta=final,
        step=np.zeros_like(final),
        accepted=np.zeros(128, bool),
        proposal=final,
        residual=np.ones((128, 256)),
    )
    trace["residual"][:-16] *= 4
    results, count, _ = val.estimates(theta, trace)
    assert count == 16 and tuple(results) == val.MODELS[1:]
    for v in results.values():
        np.testing.assert_allclose(v, theta, atol=1e-13)
    data = {}
    for p, d, m, s in product(report.main.PANELS, report.main.ORDERS, val.MODELS, val.SEEDS):
        score = 0.5 if m == "projected" else 0.01
        data[p, d, m, s] = dict(
            probe=score,
            id=0.02,
            swap=score,
            chain=score,
            first=True,
            id_ok=True,
            difference=score,
            floor=0.3,
            zero_probe=1.0,
            zero_swap=1.0,
            zero_chain=1.0,
        )
    tests, draws, more, _ = report.compute(data)
    assert len(tests + more) == 468 and len(draws) == 30 * 3 * 96
    assert all(t["direction"] == int(t["control"] == "projected") for t in tests)
