"""Check the nonuniform two-sum approximation when sensors, duration and total signal vary."""

from pathlib import Path

import numpy as np
from scipy.stats import t

from harness.storage import require
from scripts.compare import write_csv
from scripts.observation_blocks import edges, evaluate, schedule, transition
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

N = 4096
METHODS = ("equal", "duration", "end", "recent", "omit")
DESIGNS = ("even", "irregular", "weak_tail")
SIGNAL = (1, 8, 64, 512)
BUDGETS = (8, 16, 32, 64, 128, 256)


def sensors(design, q):
    i = np.arange(N)
    dt, gain = np.ones(N), np.ones(N)
    if design != "even":
        dt = np.exp(1.4 * np.sin(18 * np.pi * (i + 0.5) / N))
        gain = np.array([2.4, -1.2, 1.5, -1.8])[(i // 11) % 4]
    if design == "weak_tail":
        gain[-N // 4 :] *= 0.04
    dt /= dt.sum()
    b = np.sqrt(dt) * gain
    b *= np.sqrt(q / (b @ b))
    return b, 3 * dt


def exact(amount, rate, check=False):
    """Filtering in half log odds. The first axis indexes time."""
    y = np.zeros(amount.shape[1:])
    boundary = edges(rate)
    if check:
        require(len(amount) % 4 == 0, "Expected four quarters")
        path = np.empty_like(amount)
        log_slope = np.empty_like(amount)
    for i, value in enumerate(amount):
        prior = transition(y, boundary[i])
        if check:
            log_slope[i] = -rate[i] + 2 * (np.logaddexp(prior, -prior) - np.logaddexp(y, -y))
            path[i] = prior + value
        y = prior + value
    answer = np.tanh(y)
    if not check:
        return answer
    diagnostics = {}
    for j in (1, 2, 3):
        k = j * len(rate) // 4
        diagnostics[f"prefix{j}"] = path[k - 1]
        diagnostics[f"observed{j}"] = np.exp(log_slope[k:].sum(0) / 2) / np.cosh(y)
    return answer, diagnostics


def compare(x, b, rate, q, store):
    amount = x * b[:, None]
    if q > 8:
        return exact(amount, rate), []
    f, extra = exact(amount, rate, True)
    rows = []
    for j in (1, 2, 3):
        k = j * len(b) // 4
        e = -0.5 * (rate[k:].sum() + b[k:] @ b[k:])
        expected = np.exp(e) / np.cosh(extra[f"prefix{j}"])
        observed = extra[f"observed{j}"]
        extra[f"expected{j}"] = expected
        rows.append(
            dict(
                through=k,
                observed=observed.mean(),
                expected=expected.mean(),
                error=(observed - expected).mean(),
            )
        )
    store.update(extra)
    return f, rows


def summarize(rows, check):
    for design in DESIGNS:
        for q in (1, 8) if check else SIGNAL:
            block = [
                r for r in rows if r["design"] == design and r["q"] == q and (check or r["d"] == 64)
            ]
            for name in (N // 4, N // 2, 3 * N // 4) if check else METHODS[1:]:
                field = "through" if check else "rule"
                lhs = [r for r in block if r[field] == name]
                rhs = lhs if check else [r for r in block if r["rule"] == "equal"]
                require(
                    [r["seed"] for r in lhs]
                    == [r["seed"] for r in rhs]
                    == list(range(25001, 25017)),
                    "Unpaired check",
                )
                a = np.array([r["observed" if check else "excess"] for r in lhs])
                b = np.array([r["expected" if check else "excess"] for r in rhs])
                diff = a - b
                margin = t.ppf(0.975, 15) * diff.std(ddof=1) / 4
                yield dict(
                    design=design,
                    q=q,
                    **{field: name},
                    mean=a.mean(),
                    reference=b.mean(),
                    difference=diff.mean(),
                    low=diff.mean() - margin,
                    high=diff.mean() + margin,
                )


def run():
    raw = ROOT / "results/local/irregular_filter/raw"
    raw.mkdir(parents=True)
    rows, checks, files = [], [], {}

    def save(tag, data):
        path = raw / (tag + ".npz")
        require(all(np.isfinite(v).all() for v in data.values()), "Nonfinite observation")
        with path.open("xb") as f:
            np.savez(f, **data)
        files["raw/" + path.name] = file_hash(path)

    plans = {}
    for design in DESIGNS:
        for q in SIGNAL:
            b, rate = sensors(design, q)
            config = dict(b=b, rate=rate)
            for d in BUDGETS:
                for rule in METHODS:
                    p = plans[design, q, d, rule] = schedule(b, rate, d, rule)
                    config.update({f"{d}_{rule}_{k}": v for k, v in p.items()})
            save(f"{design}_{q}", config)

    for seed in range(25001, 25017):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((N, 64))
        u = rng.random(z.shape)
        save(f"draws_{seed}", dict(z=z, u=u))
        for design in DESIGNS:
            for q in SIGNAL:
                b, rate = sensors(design, q)
                flip = u < (-0.5 * np.expm1(-rate[:, None]))
                flip[0] = u[0] < 0.5
                sign = np.cumprod(1 - 2 * flip, axis=0, dtype=np.int8)
                x = z + sign * b[:, None]
                bank = dict(sign=sign, readings=x)
                f, extra = compare(x, b, rate, q, bank)
                bank["posterior"] = f
                meta = dict(seed=seed, design=design, q=q)
                checks.extend(meta | r for r in extra)
                for d in BUDGETS:
                    for rule in METHODS:
                        p = plans[design, q, d, rule]
                        key = f"{d}_{rule}_"
                        if rule == "omit":
                            for name in ("left", "right", "cuts"):
                                np.testing.assert_array_equal(
                                    p[name], plans[design, q, d, "recent"][name]
                                )
                        values = evaluate(x, p)
                        bank.update({key + k: v for k, v in values.items()})
                        y = values["out"]
                        start = p["cuts"][0]
                        cost = (len(p["cuts"]) - 1) * (1 if rule == "end" else 2)
                        require(cost <= d, "Budget exceeded")
                        rows.append(
                            meta
                            | dict(
                                d=d,
                                rule=rule,
                                measurements=cost,
                                first=start,
                                signal=b[start:] @ b[start:],
                                duration=rate[start:].sum() / 3,
                                excess=np.mean((y - f) ** 2),
                                sign_mse=np.mean((y - sign[-1]) ** 2),
                                bayes_mse=np.mean((f - sign[-1]) ** 2),
                                power=np.mean(y**2),
                                zero=np.mean(f**2),
                            )
                        )
                save(f"{design}_{q}_{seed}", bank)
        print(seed, len(rows), flush=True)
    require(
        len(rows) == 5760 and len(checks) == 288 and len(files) == 220,
        "Incomplete allocation study",
    )
    dest = OUT / "irregular_filter"
    dest.mkdir()
    for label, table in (
        ("scores", rows),
        ("derivatives", checks),
        ("differences", list(summarize(rows, False))),
        ("identity", list(summarize(checks, True))),
    ):
        path = dest / (label + ".csv")
        write_csv(path, table)
        files[path.name] = file_hash(path)
    sources = ("scripts/observation_blocks.py", "notes/irregular_filter_test.md")
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            sources={k: file_hash(ROOT / k) for k in sources},
            files=files,
        ),
    )


if __name__ == "__main__":
    run()
