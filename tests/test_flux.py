"""Waveform isolation, exact play paths and withheld response checks."""

from dataclasses import replace
import os

import numpy as np
import pytest
import torch
from scipy.integrate import quad

import flux as f
from flux import data
from flux.cells import project, ramp, moving_fraction, response, features
from flux.sensor import Calibration, integrate
from harness import TASKS
from harness.evaluation import check_model, check_training
from scripts.flux_split import split


def waves():
    t = np.arange(1000)
    b = np.sin(2 * np.pi * t / 200)[None] * np.linspace(0.03, 0.18, 12)[:, None]
    return data.Records(
        np.arange(12),
        np.full(12, 80),
        np.tile([25, 70, 50], 4),
        b.astype("f"),
        (b * 90 + 3 * np.cos(2 * np.pi * t / 200)).astype("f"),
        np.arange(12),
    )


def batches():
    rows = waves()
    w = data.returns(rows)
    return tuple(
        tuple(
            torch.from_numpy(a)
            for a in data.encode(
                rows, w, data.scales(rows, "dense"), coarse=True, loop=True, refine=r
            )
        )
        for r in (None, "linear", "measured")
    )


def test_transitive_exclusion():
    angles = np.arange(4) * 0.22
    a = np.arange(1000) * 2 * np.pi / 1000
    rows = np.cos(a[None, :] + angles[:, None])
    g = data.component(np.vstack([rows, 2 - rows[0], np.sin(3 * a)]))
    assert len(set(g[:5])) == 1 and g[-1] != g[0]
    w = waves()
    group = w.group.copy()
    group[0] = group[2]
    z = replace(w, group=group)
    assert 0 not in z.rows("dense", True) and 1 in z.rows("dense", True)


def test_return_and_no_hidden_response():
    a = waves()
    w = data.returns(a)
    assert len(w.row) == 4
    np.testing.assert_allclose(w.d, 12.5)
    normal = data.scales(a, "dense")
    x, y = data.encode(a, w, normal, coarse=True, loop=True)
    np.testing.assert_array_equal(x[:, -1, data.META + 3], x[:, 0, data.PAST])
    np.testing.assert_allclose(y[:, -1], 0, atol=1e-6)
    # Modifiers of future H may change labels only.
    h = a.h.copy()
    for row, t in zip(w.row, w.start, strict=True):
        h[row, t + 1 :] += 5
    edited = replace(a, h=h)
    assert normal == data.scales(edited, "dense")
    x2, y2 = data.encode(edited, w, normal, coarse=True, loop=True)
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_allclose(y2 - y, 5 / normal[0], rtol=1e-6)
    np.testing.assert_array_equal(w.start, data.returns(edited).start)
    with pytest.raises(ValueError):
        data.sample(h, w.row, np.full((4, 1), 1000.0))


def test_keep_the_same_history():
    (x, y), (a, b), (c, d) = batches()
    assert torch.equal(b[:, 3::4], y) and torch.equal(d[:, 3::4], y)
    for z in (a, c):
        assert torch.equal(z[:, 0, : data.META], x[:, 0, : data.META])
        assert torch.equal(z[:, 3::4, -3], x[:, :, -3])
    assert not torch.equal(a, c)
    short = x.clone()
    short[..., -1] /= 4
    assert torch.equal(features(x)[0], features(short)[0])
    assert not torch.equal(features(x)[1], features(short)[1])
    y, b = y.numpy(), b.numpy()
    metrics = f.summary({"loop": y, "loop_linear": b}, {"loop": y, "loop_linear": b})
    assert metrics["loop"] == metrics["loop_linear"]
    with pytest.raises(ValueError):
        f.summary({"loop": y, "loop_linear": b}, {"loop": y, "loop_linear": b + 1})


def test_ramp_integral():
    a = torch.tensor(
        [0.0, 1e-15, 1e-6, 0.005, 0.02, 0.75, 1.0, 9.0, 100.0],
        dtype=torch.double,
        requires_grad=True,
    )
    y = ramp(a)
    expected = [
        quad(lambda t: x * t * np.exp(-x * (1 - t)), 0, 1)[0] for x in a.tolist()
    ]
    np.testing.assert_allclose(y.detach(), expected, rtol=1e-10, atol=1e-14)
    y.sum().backward()
    assert torch.isfinite(a.grad).all() and a.grad[0] == 0.5


def test_linear_strip_subdivision():
    gen = torch.Generator().manual_seed(151)
    ab = torch.randn((4, 8, 3, 2), generator=gen, dtype=torch.float64).sort(-1).values
    rates = torch.rand(4, 7, 3, generator=gen, dtype=torch.float64)

    def path(z, r):
        a, b = z.unbind(-1)
        p = project(a, b)
        beta = moving_fraction(p, a, b)
        assert torch.all((0 <= beta) & (beta <= 1))
        return p, response(p, r, beta), response(p, r)

    def bisect(a, b):
        return torch.stack((a, b), 2).flatten(1, 2)

    ratio = 0.18231
    mid = ab[:, :-1] + ratio * ab.diff(dim=1)
    refined = torch.cat((ab[:, :1], bisect(mid, ab[:, 1:])), 1)
    p, z, old = path(ab, rates)
    pp, zz, right = path(refined, bisect(ratio * rates, (1 - ratio) * rates))
    torch.testing.assert_close(p, pp[:, ::2], rtol=0, atol=2e-14)
    torch.testing.assert_close(z, zz[:, ::2], rtol=0, atol=2e-13)
    assert (old - right[:, ::2]).abs().max() > 0.01


def test_two_rates_at_contact():
    def run(x, w):
        def t(v):
            return torch.tensor(v, dtype=torch.double).reshape(1, -1)

        return integrate(
            t(x)[..., None], t(w)[..., None], t(0.5), t(0.1), t(1.1), t(3.0)
        )

    q, z = run([2.0, 0.0], [2.0, 1.0])
    # Hits +1 at 0.5 s, then spends 1.5 s at that wall.
    at = (
        0.1 * np.exp(-0.55)
        + quad(lambda t: 1.1 * (0.5 + t) * np.exp(-1.1 * (0.5 - t)), 0, 0.5)[0]
    )
    end = 1 + (at - 1) * np.exp(-4.5)
    np.testing.assert_allclose(q, 0.5)
    np.testing.assert_allclose(
        z.numpy().ravel() + 0.1, [end, 1 + (end - 1) * np.exp(-1.1)]
    )
    _, refined = run([0.2, 0.9, 0.9, 0.0], [0.2, 0.9, 0.9, 1.0])
    torch.testing.assert_close(z, refined[:, 2:], atol=1e-13, rtol=0)


@pytest.mark.parametrize("mode", ["contact", "tied", "unit", "hold"])
def test_physical_grid(mode):
    (x, _), (xx, _), _ = batches()
    with f.installed():
        task = TASKS["flux_dense_3c92"]
        torch.manual_seed(147)
        model = Calibration(task, 32, mode=mode)
        check_model(model, task, x)
        check_training(model, task, x)
        err = (model(x) - model(xx)[:, 3::4]).abs().max()
        if mode in ("contact", "tied"):
            assert err < 2e-6
        else:
            assert err > 0.0001


@pytest.mark.parametrize(
    "arm",
    [
        "ramp",
        "feedback",
        "hold",
        "liquid",
        "timed",
        "play",
        "linear",
        "mlp",
        "standalone",
        "swiglu",
    ],
)
def test_grafts(arm):
    x, y = batches()[0]
    with f.installed():
        task = TASKS["flux_dense_3c92"]
        model = f.Forecast(task, 32, arm=arm)
        check_model(model, task, x)
        check_training(model, task, x)
        loss = (model(x) - y).square().mean()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.skipif("FLUX_DIR" not in os.environ, reason="Optional MagNet files")
def test_split_from_inputs():
    rows = list(split())
    assert len(rows) == 5643 and len({r["sequence"] for r in rows}) == 5643
    for m, n in zip(data.SOURCE, (74, 115, 57, 67, 49), strict=True):
        examples = [r for r in rows if r["material"] == m and "loop_ticks" in r]
        assert len(examples) == n
        assert all(
            r["partition"] == "test_dense" and 10 <= r["loop_ticks"] <= 24
            for r in examples
        )


@pytest.mark.skipif("FLUX_DIR" not in os.environ, reason="Optional MagNet files")
@pytest.mark.parametrize("band", data.BANDS)
def test_development_only(band):
    with f.installed():
        task = TASKS[f"flux_{band}_3c92"]
        bank = task.batches(59, 256, 128)
        assert len(bank["loop"][0]) == 74
        x, y = bank.pop("train")
        assert x[..., -1].max() <= 6 and y.shape == (128, 16, 1)
        assert bank["coarse"][0][..., -1].min() >= 10
        labels = {k: t.numpy() for k, (_, t) in bank.items()}
        assert f.summary(labels, labels)["id"]["rmse"] == 0
