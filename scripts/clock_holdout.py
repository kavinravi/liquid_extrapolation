"""Independent five-world test of the effect of changing labelled training spacings."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import t

from harness.storage import require
from scripts import clock_experiment as ce
from scripts import signed_reference as ref
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from signed import G, H0
from src.pilot import ROOT
from study.run import configure, file_hash, write_json
from surfaces import field, readings, system

SEEDS = range(38001, 38257)
M = 131072
METHODS = ("design", "wide", "two", "given", "joint")


def linear_loss(params, amount, sign):
    r, g = params
    time = H0 * np.arange(amount.shape[1])
    lag = time[None, :] - time[:, None]
    discount = np.exp(-r * lag) * (lag >= 0)
    z = amount @ discount
    y = np.tanh(g * z)
    diff = y - sign
    d = 2 * diff * (1 - y**2)
    return np.mean(diff**2), np.array(
        [np.mean(d * g * (amount @ (-lag * discount))), np.mean(d * z)]
    )


def fit_linear(amount, sign, rate):
    trace = []

    def objective(p):
        loss, d = linear_loss(p, amount, sign)
        trace.append([*p, loss, *d])
        return loss, d

    res = minimize(
        objective,
        [rate, 1.0],
        method="L-BFGS-B",
        jac=True,
        bounds=((0, 16), (0, 3)),
        options=dict(gtol=1e-9, ftol=1e-13, maxiter=100),
    )
    require(res.success and np.isfinite(trace).all(), "Linear training failed")
    return res.x, np.array(trace)


def check_density(raw):
    z = G * field(raw["shape"], *raw["test"][1:3]) / np.sqrt(raw["test"].shape[2])
    gain = np.exp(ce.gains(raw["power"], ce.L))
    signal = raw["test_keys"][[1, 1, 2, 2]] * np.tanh(gain[[1, 2, 1, 2], None, None] * z)
    a = np.exp(-raw["rate"] / z.shape[-1])
    u = v = 0.5
    for obs in signal.transpose(2, 0, 1):
        change = (1 - a) * (u - v) / 2
        u, v = (u - change) * (1 + obs), (v + change) * (1 - obs)
    np.testing.assert_allclose(np.log(u + v), raw["density"][1:], atol=2e-11, rtol=1e-11)
    np.testing.assert_allclose((u - v) / (u + v), raw["posterior"][1:], atol=2e-11, rtol=1e-11)
    # Compute the weighted squared residuals to the mixture directly.
    mass = (u + v).reshape(2, 2, -1)
    posterior = ((u - v) / (u + v)).reshape(mass.shape)
    mix = (mass * posterior).sum(1) / mass.sum(1)
    risk = (mass * (posterior - mix[:, None]) ** 2).sum(1) / mass.sum(1)
    np.testing.assert_allclose(risk, raw["bayes"], atol=2e-11, rtol=1e-11)


def predictions(raw, rows, w, joint, params, keys, sign, targets):
    xy = raw["test"][1:3].reshape(2, -1).T
    x = np.vstack(
        [
            ref.basis(xy[j : j + 16384]) @ np.column_stack((w, joint))
            for j in range(0, len(xy), 16384)
        ]
    )
    n = keys.shape[-1]
    x = x.T.reshape(2, *sign.shape, n) / np.sqrt(n)
    amt = (x[:, None] * keys).reshape(6, *sign.shape, n)
    col = np.array([r["target"] + 3 * (r["model"] == "joint") for r in rows])
    rates = np.array([r["rate"] for r in rows])
    scales = np.exp([r["estimate"] for r in rows])
    exact, _ = ce.forward((scales[:, None] * v[col] for v in amt.transpose(2, 0, 1)), rates, n)
    raw["predictions"] = exact
    lag = np.arange(n - 1, -1, -1) / n
    for i, (r, y) in enumerate(zip(rows, exact, strict=True)):
        j = r["target"]
        r.update(mse=np.mean((y - targets[j]) ** 2), sign_mse=np.mean((y - sign) ** 2))
        if r["model"] == "joint":
            continue
        for name, (rate, g) in (("linear", (r["rate"], 1)), ("refit", params)):
            pred = np.tanh(g * scales[i] * (amt[j] @ np.exp(-rate * lag)))
            raw[name + "_" + str(i)] = pred
            r[name] = np.mean((pred - targets[j]) ** 2)
            r[name + "_sign"] = np.mean((pred - sign) ** 2)


def experiment(seed):
    shape, rate, p = law = system(seed)
    raw = dict(shape=shape, power=p, rate=rate)
    for i, name in enumerate(("base", "left", "right", "test")):
        dims = (64, 16384) if i == 3 else (M // 16, 16)
        d = np.random.default_rng([38041, seed, i]).random((4, *dims))
        d[1:3] = 2 * d[1:3] - 1
        raw[name] = d
    keys, sign, targets = ce.test_bank(raw["test"], law, raw)
    check_density(raw)
    basis = {}

    def sample(group, count, x, j, tag):
        d = raw[group][:, : count // 16]
        h = H0 * np.exp(-x)
        z = np.sqrt(h) * np.exp(ce.gains(p, x)[j]) * G * field(shape, *d[1:3])
        k, s = readings(h, rate, d[0], d[3], z)
        if tag in raw:
            np.testing.assert_array_equal(raw[tag], np.stack((k, s)))
        else:
            raw[tag] = np.stack((k, s))
        if group not in basis:
            basis[group] = ref.basis(raw[group][1:3].reshape(2, -1).T)
        return basis[group][:count], (k * s).ravel(), s

    base = sample("base", M, 0, 0, "training")
    w, _, raw["fit"] = ref.likelihood([base[:2]], 0, True)
    r = ce.rate_fit(base[2])
    amount = np.sqrt(H0) * raw["training"][0] * (base[0] @ w).reshape(base[2].shape)
    params, raw["trace"] = fit_linear(amount, base[2], r)
    plans = ce.designs(M)
    rows, cal = [], []
    for j, world in enumerate(ce.WORLDS):
        low = sample("right", M // 2, 0, j, "old_lower")
        high = sample("left", M // 2, -ce.D, j, "old_upper")
        if j == 0:
            data = tuple(np.concatenate((base[i], low[i])) for i in range(3))
            joint, pj, raw["fit_joint"] = ref.likelihood([data[:2], high[:2]], ce.D)
            rj = ce.rate_fit(data[2])
        truth = ce.gains(p, ce.L)[j]
        estimate = {"given": truth, "joint": (0.5 - pj) * ce.L}
        for name in METHODS[:3]:
            x, y, left = plans[name] if name != "two" else (0, ce.T, 0)
            gains = []
            for group, size, location in (("left", left, x), ("right", M - left, y)):
                if size == 0:
                    gains.append(0.0)
                    continue
                f, q, _ = sample(group, size, location, j, f"{name}_{j}_{group}")
                v = np.sqrt(H0 * np.exp(-location)) * (f @ w)
                b, lo, hi = ce.calibration(v, q)
                gains.append(b)
                cal.append(
                    dict(
                        seed=seed,
                        world=world,
                        model=name,
                        group=group,
                        x=location,
                        count=size,
                        gain=b,
                        truth=ce.gains(p, location)[j],
                        lo=lo,
                        hi=hi,
                    )
                )
            estimate[name] = np.dot(ce.cd.weights(ce.L, x, y), gains)
        for name in METHODS:
            b = estimate[name]
            rows.append(
                dict(
                    seed=seed,
                    world=world,
                    target=ce.TARGET[j],
                    model=name,
                    truth=truth,
                    power=p,
                    truth_rate=rate,
                    rate=rj if name == "joint" else r,
                    unclipped=b,
                    estimate=np.clip(b, -1, 1),
                    refit_rate=params[0],
                    refit_scale=params[1],
                    floor=raw["bayes"].mean(),
                )
            )
    raw.update(weights=w, joint=joint, refit=params)
    predictions(raw, rows, w, joint, params, keys, sign, targets)
    require(
        len(rows) == len(cal) == 25 and all(np.isfinite(r["mse"]) for r in rows), "Missing outcome"
    )
    return rows, cal, raw


def summarize(rows):
    index = {(r["model"], r["world"], r["seed"]): r for r in rows}
    n = len(SEEDS)
    require(len(index) == len(rows) == n * 25, "Incomplete holdout")

    def column(model, key="mse"):
        return np.array([[index[model, w, s][key] for s in SEEDS] for w in ce.WORLDS])

    floor = column("design", "floor")[0]
    output = []

    def record(model, world, control, v, primary=False):
        require(v.shape == (n,) and np.isfinite(v).all(), "Missing comparison")
        a = v.mean()
        sd = v.std(ddof=1) / np.sqrt(n)
        half = t.ppf(0.975, n - 1) * sd
        row = dict(
            model=model,
            world=world,
            control=control,
            mean=a,
            low=a - half,
            high=a + half,
            wins=int((v > 0).sum()),
        )
        if primary:
            width = t.ppf(1 - 0.025 / 15, n - 1) * sd
            row.update(sim_low=a - width, sim_high=a + width)
        output.append(row)

    record("floor", "mixture", "", floor)
    for m in METHODS:
        v = column(m)
        for w, values in zip(ce.WORLDS, v, strict=True):
            record(m, w, "", values)
            if m in METHODS[:3]:
                record(m, w, "floor", floor - values, True)
        record(m, "average", "", v.mean(0))
        if m != "joint":
            for alt in ("linear", "refit"):
                record(m, "average", alt, (column(m, alt) - v).mean(0))
            record(m, "average", "joint", (column("joint") - v).mean(0))
        if m in ("wide", "two"):
            record("design", "average", m, (v - column("design")).mean(0))
    return output


def run():
    configure()
    private = ROOT / "results/local/clock_holdout/raw"
    private.mkdir(parents=True)
    scores, calibration, files = [], [], {}
    for seed in SEEDS:
        block, cal, raw = experiment(seed)
        scores.extend(block)
        calibration.extend(cal)
        path = private / f"{seed}.npz"
        with path.open("xb") as f:
            np.savez(f, **raw)
        files["raw/" + path.name] = file_hash(path)
        print(seed, len(scores), len(calibration), flush=True)
    out = OUT / "clock_holdout"
    out.mkdir()
    for name, rows in (
        ("scores", scores),
        ("calibration", calibration),
        ("intervals", summarize(scores)),
    ):
        file = out / (name + ".csv")
        write_csv(file, rows)
        files[file.name] = file_hash(file)
    sources = (
        "scripts/clock_experiment.py",
        "scripts/clock_design.py",
        "scripts/signed_reference.py",
        "surfaces/__init__.py",
        "signed/__init__.py",
        "notes/clock_holdout.md",
        "notes/clock_experiment.md",
    )
    write_json(
        out / "manifest.json",
        dict(
            files=files,
            source=file_hash(Path(__file__)),
            sources={k: file_hash(ROOT / k) for k in sources},
        ),
    )


if __name__ == "__main__":
    run()
