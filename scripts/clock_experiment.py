"""Choose training spacings for a curved response under a fixed label budget."""

from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import t as student

from harness.storage import require
from scripts import clock_design as cd
from scripts import signed_reference as ref
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from signed import G, H0
from src.pilot import ROOT
from study.run import configure, file_hash, write_json
from surfaces import field, readings, system

SEEDS = range(37001, 37097)
BUDGETS = (16384, 65536, 262144)
L, D = np.log(1024), np.log(2)
T = L - 2 * D
VAR = 1 / (G**2 * H0)
WORLDS = ("base", "q_minus", "q_plus", "b_minus", "b_plus")
TARGET = (0, 1, 2, 1, 2)


def gains(p, x):
    q = 0.4 * (x / L) * ((x + D) / (L + D))
    b = 0.4 * max(0, 2 * x / L - 1) ** 2
    return (0.5 - p) * x + np.array([0, -q, q, -b, b])


def designs(m):
    x, y, _ = cd.design(L, T, 3.2 / L**2, m, VAR)
    frac = -cd.weights(L, x, y)[0] * np.exp(x / 2) / cd.costs(L, x, y)[1]
    left = 16 * min(m // 16 - 8, max(8, round(frac * m / 16)))
    return dict(
        original=(-D, 0, m // 2),
        flat=(0, cd.LINEAR, m // 2),
        wide=(0, T, m // 2),
        near=(T - D, T, m // 2),
        equal=(x, y, m // 2),
        design=(x, y, left),
    )


def calibration(v, y):
    def score(b):
        return v @ (y - np.tanh(np.exp(b) * v)) / len(y)

    lo, hi = score(-1), score(1)
    require(np.isfinite([lo, hi]).all() and hi < lo, "Invalid calibration range")
    value = -1 if lo <= 0 else 1 if hi >= 0 else brentq(score, -1, 1)
    return value, lo, hi


def forward(z, rate, n, likelihood=False):
    """Log density is relative to independent fair polarities. z is time by model by history."""
    decay = np.exp(-np.asarray(rate)[:, None] / n)
    state = np.zeros_like(decay)
    log_density = np.zeros_like(state)
    for amount in z:
        a = decay * state
        b = np.tanh(amount)
        prod = a * b
        if likelihood:
            log_density = log_density + np.log1p(prod)
        state = (a + b) / (1 + prod)
    require(np.isfinite(log_density).all() and np.max(abs(state)) <= 1 + 1e-12, "Invalid filter")
    return state, log_density


def test_bank(draw, law, raw):
    shape, rate, p = law
    z = G * field(shape, *draw[1:3]) / np.sqrt(draw.shape[-1])
    gain = gains(p, L)
    np.testing.assert_array_equal(gain[list(TARGET)], gain)
    scales = np.exp(gain[:3])
    n = draw.shape[-1]
    pairs = [readings(1 / n, rate, draw[0], draw[3], s * z) for s in scales]
    keys = np.stack([k for k, _ in pairs])
    signs = pairs[0][1]
    for _, s in pairs:
        np.testing.assert_array_equal(s, signs)
    # base on its own data, then both possible models on minus and on plus data
    a = (z * keys[[0, 1, 1, 2, 2]]) * scales[[0, 1, 2, 1, 2], None, None]
    v, ll = forward(a.transpose(2, 0, 1), [rate] * 5, n, True)
    prob = expit(ll[[2, 4]] - ll[[1, 3]])
    delta = v[[2, 4]] - v[[1, 3]]
    loss = prob * (1 - prob) * delta**2
    raw.update(test_keys=keys, test_sign=signs, posterior=v, density=ll, prob=prob, bayes=loss)
    return keys, signs[:, -1], v[[0, 1, 4]]


def rate_fit(signs):
    flips = np.mean(np.diff(signs, axis=1) != 0)
    return -np.log1p(-2 * np.clip(flips, 0, -np.expm1(-8 * H0) / 2)) / H0


def evaluate(raw, keys, sign, targets, weights, shape, rows):
    xy = raw["test"][1:3].reshape(2, -1).T
    # Evaluate all sensors once, then select a column and gain per method and world.
    fields = np.empty((len(xy), 1 + len(weights)))
    fields[:, 0] = G * field(shape, *xy.T)
    matrix = np.stack(weights, 1)
    for i in range(0, len(xy), 16384):
        fields[i : i + 16384, 1:] = ref.basis(xy[i : i + 16384]) @ matrix
    f = fields.T.reshape(len(weights) + 1, *keys.shape[1:]).transpose(2, 0, 1).copy()
    s = keys.transpose(2, 0, 1).copy()
    fid, kid, scale, rate = np.array(
        [[r["field"], r["target"], r["estimate"], r["rate"]] for r in rows]
    ).T
    fid, kid = fid.astype(int), kid.astype(int)
    mult = np.exp(scale[:, None]) / np.sqrt(len(f))
    stream = (mult * u[fid] * v[kid] for u, v in zip(f, s, strict=True))
    state, _ = forward(stream, rate, len(f))
    raw["predictions"] = state
    require(np.isfinite(state).all() and np.max(abs(state)) <= 1 + 1e-12, "Invalid predictions")
    for r, y in zip(rows, state, strict=True):
        r.update(
            error=(r["estimate"] - r["truth"]) ** 2,
            mse=np.mean((y - targets[r["target"]]) ** 2),
            sign_mse=np.mean((y - sign) ** 2),
        )


def experiment(seed):
    shape, rate, p = law = system(seed)

    def draws(i):
        dims = (32, 16384) if i == 3 else (max(BUDGETS) // 32, 16)
        d = np.random.default_rng([37041, seed, i]).random((4, *dims))
        d[1:3] = 2 * d[1:3] - 1
        return d

    raw = {k: draws(i) for i, k in enumerate(("base", "left", "right", "test"))}
    raw.update(shape=shape, power=p, rate=rate)
    keys, sign, targets = test_bank(raw["test"], law, raw)
    base, left, right = (raw[k] for k in ("base", "left", "right"))

    def phi(d):
        return G * field(shape, *d[1:3])

    def basis(d):
        return ref.basis(d[1:3].reshape(2, -1).T)

    raw["base_key"], raw["base_sign"] = readings(
        H0, rate, base[0], base[3], np.sqrt(H0) * phi(base)
    )
    f0, f1, f2 = map(basis, (base, left, right))
    g1, g2 = phi(left), phi(right)
    weights, rows, cal = [], [], []
    for n in BUDGETS:
        m = n // 2
        label = raw["base_sign"][: m // 16]
        data0 = (f0[:m], (label * raw["base_key"][: m // 16]).ravel())
        w, _, raw[f"base_fit_{n}"] = ref.likelihood([data0], 0, True)
        weights.append(w)
        sensor = len(weights)
        rate0 = rate_fit(label)
        for j, target in enumerate(TARGET):
            truth = gains(p, L)[j]
            tags = dict(
                seed=seed,
                budget=n,
                world=WORLDS[j],
                target=target,
                power=p,
                truth=truth,
                truth_rate=rate,
            )

            def save(name, b, idx=sensor, r=rate0):
                rows.append(
                    tags
                    | dict(
                        model=name,
                        field=idx,
                        rate=r,
                        unclipped=b,
                        estimate=np.clip(b, -1, 1),
                        clipped=abs(b) > 1,
                    )
                )

            save("half", 0.0)
            save("power", gains(p, L)[0])
            save("given", truth)
            for name, (x, y, a) in designs(m).items():
                group = ((x, a, left, g1, f1), (y, m - a, right, g2, f2))
                b = []
                orig = []
                coeff = cd.weights(L, x, y)
                variance = 0.0
                for i, (t, count, d, g, f) in enumerate(group):
                    variance += VAR * coeff[i] ** 2 * np.exp(t) / count
                    h = H0 * np.exp(-t)
                    amp = gains(p, t)[j]
                    nr = count // 16
                    k, s = readings(
                        h, rate, d[0, :nr], d[3, :nr], np.sqrt(h) * np.exp(amp) * g[:nr]
                    )
                    key = f"{n}_{name}_{j}_{i}"
                    raw[key] = np.stack((k, s))
                    labels = (k * s).ravel()
                    if name == "original":
                        np.testing.assert_array_equal(raw[key], raw[f"{n}_{name}_0_{i}"])
                        orig.append((f[:count], labels, s))
                    fits = [
                        calibration(np.sqrt(h) * v, labels) for v in (f[:count] @ w, g[:nr].ravel())
                    ]
                    b.append([z[0] for z in fits])
                    for known, (value, lo, hi) in enumerate(fits):
                        cal.append(
                            dict(
                                seed=seed,
                                budget=n,
                                world=WORLDS[j],
                                pair=name,
                                side=i,
                                x=t,
                                count=count,
                                known=known,
                                truth=amp,
                                estimate=value,
                                lower_score=lo,
                                upper_score=hi,
                            )
                        )
                pred, ideal = np.asarray(coeff) @ b
                shrink = 0.16 / (0.16 + variance)
                for suffix, alpha in (("", 1), ("_shrunk", shrink)):
                    save(name + suffix, pred * alpha)
                    save(name + "_known" + suffix, ideal * alpha, 0, rate)
                if name == "original":
                    if j == 0:
                        low = tuple(np.concatenate((data0[k], orig[1][k])) for k in (0, 1))
                        joint, pj, raw[f"joint_fit_{n}"] = ref.likelihood([low, orig[0][:2]], D)
                        weights.append(joint)
                        rj = rate_fit(np.concatenate((label, orig[1][2])))
                    save("joint", (0.5 - pj) * L, len(weights), rj)
    raw["weights"] = np.array(weights)
    evaluate(raw, keys, sign, targets, weights, shape, rows)
    require(len(rows) == 420 and len(cal) == 360, "Incomplete seed")
    for name in ("original", "original_known", "original_shrunk", "original_known_shrunk", "joint"):
        for n in BUDGETS:
            q = [r for r in rows if r["model"] == name and r["budget"] == n]
            require(
                len(q) == 5 and len({(r["estimate"], r["rate"], r["field"]) for r in q}) == 1,
                "Original diverged",
            )
    lower = dict(
        seed=seed,
        rate=rate,
        power=p,
        lower=raw["bayes"].mean(),
        minus=raw["bayes"][0].mean(),
        plus=raw["bayes"][1].mean(),
        separation=np.mean((raw["posterior"][[2, 4]] - raw["posterior"][[1, 3]]) ** 2),
        accuracy=np.mean((raw["prob"] > 0.5) == np.array([[False], [True]])),
    )
    return rows, cal, lower, raw


def interval(x):
    require(len(x) == len(SEEDS) and np.isfinite(x).all(), "Missing or invalid seed")
    mean = np.mean(x)
    half = student.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return dict(mean=mean, low=mean - half, high=mean + half)


def summarize(rows, bounds):
    scores, paired = [], []
    metrics = ("mse", "error", "clipped", "sign_mse")
    data = {}
    for row in rows:
        key = row["seed"], row["budget"], row["world"], row["model"]
        require(key not in data, "Duplicate score")
        data[key] = [row[k] for k in metrics]
    pairs = list(designs(BUDGETS[0] // 2))
    models = [name + s for name in pairs for s in ("", "_shrunk", "_known", "_known_shrunk")] + [
        "joint",
        "half",
        "power",
        "given",
    ]
    require(
        len(data) == len(SEEDS) * len(BUDGETS) * len(WORLDS) * len(models), "Unexpected score count"
    )
    for n in BUDGETS:
        by_world = np.array([[[data[s, n, w, m] for s in SEEDS] for m in models] for w in WORLDS])
        for world, values in zip((*WORLDS, "mean"), (*by_world, by_world.mean(0)), strict=True):
            for name, items in zip(models, values, strict=True):
                scores.append(
                    dict(
                        budget=n,
                        world=world,
                        model=name,
                        **interval(items[:, 0]),
                        gain_mse=items[:, 1].mean(),
                        clip=items[:, 2].mean(),
                        sign_mse=items[:, 3].mean(),
                    )
                )
            for suffix in ("", "_shrunk", "_known", "_known_shrunk"):
                candidate = "design" + suffix
                others = [p + suffix for p in pairs[:-1]]
                if not suffix:
                    others += ["design_shrunk", "half", "joint", "power", "given"]
                for other in others:
                    diff = values[models.index(other), :, 0] - values[models.index(candidate), :, 0]
                    paired.append(
                        dict(
                            budget=n, world=world, model=candidate, control=other, **interval(diff)
                        )
                    )
        for name, block in zip(models, by_world.transpose(1, 0, 2, 3), strict=True):
            worst = int(block[:, :, 0].mean(1).argmax())
            scores.append(
                dict(
                    budget=n,
                    world="worst",
                    model=name,
                    mean=block[worst, :, 0].mean(),
                    worst_world=WORLDS[worst],
                )
            )
    require([r["seed"] for r in bounds] == list(SEEDS), "Missing lower bounds")
    for k in ("lower", "accuracy", "separation"):
        scores.append(dict(budget=0, world="mixture", model=k, **interval([r[k] for r in bounds])))
    return scores, paired


def run():
    configure()
    dest = OUT / "clock_experiment"
    private = ROOT / "results/local/clock_experiment/raw"
    private.mkdir(parents=True)
    rows, cals, bounds, files = [], [], [], {}
    for seed in SEEDS:
        block, fits, lower, raw = experiment(seed)
        rows.extend(block)
        cals.extend(fits)
        bounds.append(lower)
        path = private / f"{seed}.npz"
        with path.open("xb") as f:
            np.savez(f, **raw)
        files["raw/" + path.name] = file_hash(path)
        print(seed, len(rows), len(cals), flush=True)
    scores, paired = summarize(rows, bounds)
    dest.mkdir()
    for name, values in (
        ("scores", rows),
        ("calibration", cals),
        ("bounds", bounds),
        ("summary", scores),
        ("intervals", paired),
    ):
        path = dest / (name + ".csv")
        write_csv(path, values)
        files[path.name] = file_hash(path)
    inputs = (
        "scripts/clock_design.py",
        "surfaces/__init__.py",
        "signed/__init__.py",
        "scripts/signed_reference.py",
        "notes/clock_experiment.md",
    )
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            sources={p: file_hash(ROOT / p) for p in inputs},
            files=files,
        ),
    )
    print(len(scores), len(paired))


if __name__ == "__main__":
    run()
