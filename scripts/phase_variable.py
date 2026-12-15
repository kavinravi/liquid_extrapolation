"""Changing durations at every letter, with arbitrary command-dependent rates."""

import mpmath as mp
import numpy as np
import torch

from interference.models import motion
from phasecorrect import predict
from scripts.compare import write_csv
from scripts.interference_depth import controls, evaluate
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

SEEDS = range(21001, 21017)
RULES = ("nominal", "scan2", "quadratic", "fixed", "cubic")


def sample(seed, n, scale, pattern):
    rng = np.random.default_rng([seed, n])
    x = np.zeros((16, n, 6))
    x[:, 0, :2] = (
        rng.uniform(-2.0, 2.0, (16, 2))
        if pattern == "fixed"
        else rng.integers(-4, 4, (16, 2)) * 0.5
    )
    x[:, 0, 2] = 1.0
    x[..., 3] = rng.integers(2, size=(16, n))
    if pattern == "alternating":
        x[..., 3] = (x[:, :1, 3] + np.arange(n)) % 2
    x[..., 4] = 1
    x[..., 5] = np.arccos(scale * rng.uniform(0.2, 1.0, size=(16, n))) * (2 / np.pi)
    rates = rng.uniform(-0.75, 0.75, (*x.shape[:2], 3))
    return x, rates


def direct(x, rate, dps=84):
    with mp.workdps(dps):
        t = mp.pi / 2
        z, v = (mp.expj(t * float(a)) for a in x[0, :2])
        w = mp.mpc(0)
        q = [mp.mpf(1), mp.mpf(1), mp.mpf(0)]
        last = prior = 0
        positions = []
        for row, coef in zip(x, rate, strict=True):
            i = int(row[3])
            time = t * float(row[5])
            if i:
                z, v = v, z
            r = abs(v)
            g = (
                1
                + float(coef[0]) * (r * r - 1)
                + float(coef[1]) * (q[1 - i] - 1)
                - float(coef[2]) * last * (prior != i)
            )
            c, s = mp.cos_sin(time * r * g)
            a = s * v / r
            z, w = a * z - c * w, a.conjugate() * w + c * z
            positions.append((z * v).real)
            if i:
                z, v = v, z
            last, prior = mp.cos(time) ** 2, i
            correction = last * (q[2] - q[i])
            q[i] += correction
            q[2] -= correction
        return np.array([float(u) for u in positions])


def scans(x, rates):
    ctrl = controls(x)
    a, b = x[:, 0, :2].T
    angles, guess = [], []
    for bit, _, _, q, *_ in ctrl:
        value = np.where(bit, a, b) % 4
        guess.append(np.sqrt(1 + q) * np.exp(1j * np.pi / 2 * value))
        a, b = np.where(bit, a, a + b) % 4, np.where(bit, b + a, b) % 4
        angles.append(np.cos(np.pi / 2 * ((a + b) % 4)))
    _, held = evaluate(x, ctrl, rates, direction=np.stack(guess, 1))
    second = evaluate(x, ctrl, rates, direction=held)[0]
    return np.stack(angles, 1), second


def predict_all(x, rates, grad):
    a, b = torch.from_numpy(x), torch.from_numpy(rates)
    zero = torch.zeros_like(b)
    basic = zero.clone()
    basic[..., 0] = -0.5
    b.requires_grad_(grad)
    y, h = predict(a, b)
    nominal, second = scans(x, rates)
    data = dict(
        x=x,
        rates=rates,
        nominal=nominal,
        scan2=second,
        quadratic=predict(a, basic)[0].numpy(),
        fixed=predict(a, zero)[0].numpy(),
        cubic=y.detach().numpy(),
        path=h.detach().numpy(),
    )
    if grad:
        expected = motion(a, b)[..., 0]
        data.update(
            reference=expected.detach().numpy(),
            true_gradient=torch.autograd.grad(expected[:, -1].sum(), b)[0].numpy(),
            approx_gradient=torch.autograd.grad(y[:, -1].sum(), b)[0].numpy(),
        )
        np.testing.assert_allclose(
            data["reference"][0], direct(x[0], rates[0]), atol=1.0e-12, rtol=0
        )
    else:
        data["reference"] = np.stack([direct(xx, bb) for xx, bb in zip(x, rates, strict=True)])
        # A zero at quadrature leaves different residuals at 84 and 123 digits.
        np.testing.assert_allclose(
            data["reference"][0], direct(x[0], rates[0], 123), rtol=0, atol=1.0e-60
        )
    return data


def configs():
    for j in range(3, 10):
        yield "fixed", 8, 2.0**-j
    for n in range(13, 62, 6):
        scale = ((1 + np.sqrt(5)) / 2) ** (-n / 3)
        for pattern in ("alternating", "random"):
            yield pattern, n, scale


def run():
    configure()
    raw = ROOT / "results/local/phase_variable/raw"
    dest = OUT / "phase_variable"
    raw.mkdir(parents=True)
    dest.mkdir()
    rows, blocks = [], []
    for idx, (pattern, n, e) in enumerate(configs()):
        x, rates = map(
            np.concatenate, zip(*(sample(seed, n, e, pattern) for seed in SEEDS), strict=True)
        )
        data = predict_all(x, rates, pattern == "fixed")
        assert all(np.isfinite(v).all() for v in data.values())
        np.savez_compressed(raw / f"{idx}.npz", **data)

        def log(rule, err):
            mse = np.mean(err.reshape(len(SEEDS), -1) ** 2, 1)
            tags = dict(index=idx, pattern=pattern, n=n, e=e, rule=rule)
            blocks.extend(tags | dict(seed=s, mse=v) for s, v in zip(SEEDS, mse, strict=True))
            rows.append(
                tags
                | dict(
                    rmse=np.sqrt(mse.mean()),
                    mse=mse.mean(),
                    se=mse.std(ddof=1) / 4,
                    peak=np.max(np.abs(err)),
                )
            )

        if pattern == "fixed":
            log("gradient", data["approx_gradient"] - data["true_gradient"])
        for rule in RULES:
            log(rule, data[rule][:, -1] - data["reference"][:, -1])
        print(idx, pattern, n, e, rows[-1]["rmse"], flush=True)
    write_csv(dest / "summary.csv", rows)
    write_csv(dest / "blocks.csv", blocks)
    files = {"raw/" + p.name: file_hash(p) for p in raw.iterdir()}
    files.update({p.name: file_hash(p) for p in dest.iterdir()})
    sources = {
        p: file_hash(ROOT / p)
        for p in (
            "scripts/phase_variable.py",
            "phasecorrect/__init__.py",
            "notes/phase_variable.md",
            "interference/models.py",
            "exchange/models.py",
            "scripts/interference_depth.py",
        )
    }
    write_json(dest / "manifest.json", dict(sources=sources, files=files))
    print(len(rows), "conditions", len(blocks), "blocks")


if __name__ == "__main__":
    run()
