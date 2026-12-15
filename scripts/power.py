"""Two-duration calibration followed by full or compressed binary filtering."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

from harness.storage import require
from scripts.bridges import signals
from scripts.compare import write_csv
from scripts.observation_blocks import evaluate, schedule
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

K, G, H = 2, 2, 1 / 16
LENGTHS = (256, 1024, 4096, 16384)
POWERS = (0, 0.25, 0.375, 0.45, 0.49, 0.5, 0.51, 0.55, 0.625, 0.75, 1)
SEEDS = range(26001, 26033)
BUDGETS = (8, 32, 128)


def calibrate(z, n, p, span, count):
    require(z.ndim == 2 and z.shape[1] == 2, "Expected two endpoint noises")
    require(0 < span <= 0.35 and count >= 2 and count % 2 == 0, "Invalid design")
    length = np.log(n * H)
    offsets = np.array([-span, span])
    h = H * np.exp(offsets)
    means = G * np.exp((p - 0.5) * offsets) + np.sqrt(2 / (count * h)) * z
    low, high = np.log(np.clip(means, np.exp(-0.175), 3 * np.exp(0.175))).T
    gain = np.clip((low + high) / 2, 0, np.log(3))
    power = np.clip(0.5 + (high - low) / (2 * span), 0, 1)
    log_v = gain + length * (0.5 - power)
    variance = np.sum((1 - length * np.array([-1, 1]) / span) ** 2 / h) / (2 * count * G**2)
    return means, gain, power, log_v, variance


def full(x, v):
    """Batch gains by row. One column for each test history."""
    a = np.exp(-K / len(x))
    b = np.asarray(v) / np.sqrt(len(x))
    state = np.zeros_like(b + x[0])
    grad = np.zeros(x.shape[1])
    for obs in x:
        y = a * state[0]
        grad = (a * a - y * y) / a / (1 - y * y) * grad + b[0] * obs
        state = np.tanh(np.arctanh(a * state) + b * obs)
    return state, grad * (1 - state[0] ** 2)


def measured(x, v, d, rule, storage, tag):
    """Retain d padded sums and the start and end of each block for each calibration."""
    n, batch = x.shape
    require(v.ndim == 1 and batch % len(v) == 0, "Mismatched calibrations")
    width = batch // len(v)
    sums = np.zeros((d // 2, 2, batch))
    cuts = np.full((len(v), d // 2 + 1), -1, dtype=int)
    result = np.empty(batch)
    rate = np.full(n, K / n)
    for j, gain in enumerate(v):
        slot = slice(j * width, (j + 1) * width)
        plan = schedule(np.full(n, gain / np.sqrt(n)), rate, d, rule)
        value = evaluate(x[:, slot], plan)
        result[slot] = value["out"]
        count = len(plan["cuts"])
        cuts[j, :count] = plan["cuts"]
        sums[: count - 1, 0, slot] = value["z_left"]
        sums[: count - 1, 1, slot] = value["z_right"]
    storage[tag + "_sums"] = sums
    storage[tag + "_cuts"] = cuts
    return result


def experiment(n, p, seed, train, noise, u):
    truth = G * (n * H) ** (0.5 - p)
    sign = signals(u, K)
    x = noise + (truth / np.sqrt(n)) * sign
    bank = dict(sign=sign, x=x)
    batch = x.shape[1]
    size = len(train)
    designs = [("known", 0, 0)]
    gains = [np.full(batch, truth)]
    detail = [{}]
    for span in (0.035, 0.35) if p == 0.5 else (0.35,):
        for j in range(8, 37 if p == 0.5 else 33, 4 if p == 0.5 else 8):
            count = 2**j
            avg, logg, phat, logv, variance = calibrate(train, n, p, span, count)
            tag = "c" + str(len(designs))
            bank[tag] = np.column_stack((avg, logg, phat, logv))
            designs.append(("fit", span, j))
            gains.append(np.repeat(np.exp(logv), batch // size))
            detail.append(
                dict(
                    log_mse=np.mean((logv - np.log(truth)) ** 2),
                    power_mse=np.mean((phat - p) ** 2),
                    variance=variance if p == 0.5 else None,
                )
            )
    if p == 0.5:
        for w in POWERS:
            designs.append(("fixed", 0, w))
            gains.append(np.full(batch, G * (n * H) ** (0.5 - w)))
            detail.append({})
    bank["gains"] = np.array(gains)
    forecasts, grad = full(x, bank["gains"])
    bank["grad"] = grad
    reference = forecasts[0]
    sensitivity = np.mean(grad**2)
    rows = []
    for i, (kind, span, j) in enumerate(designs):
        tag = "c" + str(i)
        row = dict(
            seed=seed,
            n=n,
            p=p,
            kind=kind,
            span=span,
            exponent=j if kind == "fit" else None,
            deploy=j if kind == "fixed" else None,
            tag=tag,
            derivative=sensitivity,
            **detail[i],
        )

        def score(out, d, rule):
            name = f"{tag}_{rule}_{d}"
            bank[name] = out
            risk = np.mean((out - reference) ** 2)
            ratio = None
            if rule == "full" and p == 0.5:
                if kind == "fit":
                    ratio = risk / (row["variance"] * sensitivity)
                if kind == "fixed" and j != 0.5:
                    ratio = risk / (((0.5 - j) * np.log(n * H)) ** 2 * sensitivity)
            rows.append(
                dict(
                    **row,
                    d=d,
                    rule=rule,
                    excess=risk,
                    ratio=ratio,
                    sign_mse=np.mean((out - sign[-1]) ** 2),
                    power=np.mean(out**2),
                    signal=np.mean(out * sign[-1]),
                )
            )

        score(forecasts[i], n, "full")
        if kind == "fixed":
            continue
        for d in BUDGETS:
            for rule in ("equal", "recent"):
                v = gains[i][:: batch // size] if kind == "fit" else gains[i][:1]
                score(measured(x, v, d, rule, bank, f"{tag}_{rule}_{d}"), d, rule)
    return rows, bank


def intervals(rows):
    paired = defaultdict(list)
    for r in rows:
        key = tuple(r[k] for k in ("n", "p", "kind", "span", "exponent", "deploy", "d", "rule"))
        paired[key].append(r)
    for key, group in paired.items():
        n, p, kind, span, j, w, d, rule = key
        require([r["seed"] for r in group] == list(SEEDS), "Unpaired seeds")

        def values(k, field="excess"):
            return np.array([r[field] for r in paired[k]])

        comparisons = {}
        if kind == "fit" and p == 0.5 and span == 0.035:
            comparisons["narrow_minus_wide"] = values(key) - values(
                (n, p, kind, 0.35, j, w, d, rule)
            )
        if rule == "recent":
            comparisons["recent_minus_equal"] = values(key) - values((*key[:-1], "equal"))
        if rule == "full" and p == 0.5 and (j == 36 or w in (0.49, 0.51)):
            comparisons["risk_over_prediction"] = values(key, "ratio")
            if j == 36:
                comparisons["log_over_variance"] = values(key, "log_mse") / values(key, "variance")
        for label, a in comparisons.items():
            radius = t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
            yield dict(
                n=n,
                p=p,
                kind=kind,
                span=span,
                exponent=j,
                deploy=w,
                d=d,
                rule=rule,
                measure=label,
                mean=a.mean(),
                low=a.mean() - radius,
                high=a.mean() + radius,
            )


def run():
    raw = ROOT / "results/local/power/raw"
    raw.mkdir(parents=True)
    rows, files = [], {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        train = rng.normal(size=(8, 2))
        for n in LENGTHS:
            noise = rng.normal(size=(n, 64))
            u = rng.random(noise.shape)
            data = dict(z=noise, u=u, calibration=train)
            for p in (0.5, 0, 0.25, 0.75, 1) if n == 16384 else (0.5,):
                records, bank = experiment(n, p, seed, train, noise, u)
                rows.extend(records)
                data.update({f"p{int(100 * p)}_{k}": v for k, v in bank.items()})
            require(all(np.isfinite(v).all() for v in data.values()), "Nonfinite simulated data")
            path = raw / f"{seed}_{n}.npz"
            with path.open("xb") as f:
                np.savez(f, **data)
            files["raw/" + path.name] = file_hash(path)
        print(seed, len(rows), flush=True)
    estimates = list(intervals(rows))
    require(
        len(rows) == 21120 and len(estimates) == 512 and len(files) == 128, "Incomplete calibration"
    )
    dest = OUT / "power"
    dest.mkdir()
    for name, values in (("scores", rows), ("intervals", estimates)):
        path = dest / (name + ".csv")
        write_csv(path, values)
        files[path.name] = file_hash(path)
    inputs = ("scripts/bridges.py", "scripts/observation_blocks.py", "notes/power_test.md")
    write_json(
        dest / "manifest.json",
        dict(
            files=files,
            source=file_hash(Path(__file__)),
            sources={k: file_hash(ROOT / k) for k in inputs},
        ),
    )


if __name__ == "__main__":
    run()
