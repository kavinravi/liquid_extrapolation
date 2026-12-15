"""Independent probability-space check of all derivative identities, plus fresh draws."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from harness.storage import require
from scripts.compare import write_csv
from scripts.irregular_filter import BUDGETS, DESIGNS, METHODS, N, SIGNAL, sensors
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def probabilities(x, b, rate):
    n, count = x.shape
    require(n % 4 == 0 and len(b) == len(rate) == n, "Expected four quarters")
    p = m = np.full(count, 0.5)
    flip = -0.5 * np.expm1(-rate)
    a = np.exp(-rate)
    # Derivative of the fractional update in posterior-mean coordinates.
    value = x * b[:, None]
    u = np.tanh(value)
    slope = np.ones(count)
    likelihood = np.ones(count)
    quarters = []
    for i, z in enumerate(value):
        slope *= a[i] * (1 - u[i] ** 2) / (1 + a[i] * (p - m) * u[i]) ** 2
        pos = ((1 - flip[i]) * p + flip[i] * m) * np.exp(z)
        neg = (flip[i] * p + (1 - flip[i]) * m) * np.exp(-z)
        total = pos + neg
        likelihood *= total * np.exp(-0.5 * b[i] ** 2)
        p, m = pos / total, neg / total
        if (i + 1) % (n // 4) == 0:
            quarters.append((p, m, slope.copy(), likelihood.copy()))
    bank = dict(posterior=p - m)
    for j, (left, right, density_grad, density) in enumerate(quarters[:-1], 1):
        k = j * n // 4
        prior = 2 * np.sqrt(left * right)
        bank[f"observed{j}"] = prior * np.sqrt(slope / density_grad)
        bank[f"expected{j}"] = prior * np.exp(-0.5 * np.sum(rate[k:] + b[k:] ** 2))
        bank[f"ratio{j}"] = likelihood / density
    return bank


def plans(data, name, d):
    prefix = f"{d}_{name}_"
    left, right, cuts = (data[prefix + k] for k in ("left", "right", "cuts"))
    rank = 0
    for i, j in zip(cuts, cuts[1:]):
        require(left[j - 1] == 0 and right[j - 1] != 0, "Bad endpoint")
        rank += 1 + int(np.any(left[i:j]))
    charged = (len(cuts) - 1) * (1 if name == "end" else 2)
    require(rank <= charged <= d, "Budget exceeded")
    return dict(d=d, rule=name, rank=rank, requested=charged)


def run():
    upstream = OUT / "irregular_filter/manifest.json"
    meta = json.loads(upstream.read_text())
    old = ROOT / "results/local/irregular_filter/raw"
    raw = ROOT / "results/local/irregular_check/raw"
    raw.mkdir(parents=True)
    files, rows, counts = {}, [], []

    def read(name):
        path = old / (name + ".npz")
        require(file_hash(path) == meta["files"]["raw/" + path.name], "Different simulation data")
        return np.load(path, allow_pickle=False)

    def save(name, bank):
        path = raw / (name + ".npz")
        require(all(np.isfinite(v).all() for v in bank.values()), "Nonfinite verification data")
        with path.open("xb") as f:
            np.savez(f, **bank)
        files["raw/" + path.name] = file_hash(path)

    for design in DESIGNS:
        for q in SIGNAL:
            with read(f"{design}_{q}") as data:
                b, rate = sensors(design, q)
                np.testing.assert_array_equal(data["b"], b)
                np.testing.assert_array_equal(data["rate"], rate)
                counts.extend(
                    dict(design=design, q=q) | plans(data, r, d) for d in BUDGETS for r in METHODS
                )

    for seed in [*range(25001, 25017), *range(25201, 25265)]:
        fresh = seed >= 25201
        if fresh:
            rng = np.random.default_rng(seed)
            z = rng.normal(size=(N, 256))
            u = rng.uniform(size=z.shape)
            save(str(seed), dict(z=z, u=u))
        else:
            with read(f"draws_{seed}") as f:
                z, u = f["z"], f["u"]
        for design in DESIGNS:
            for q in (8,) if fresh else (1, 8):
                b, rate = sensors(design, q)
                flip = u < (-0.5 * np.expm1(-rate[:, None]))
                flip[0] = u[0] < 0.5
                sign = np.cumprod(1 - 2 * flip, axis=0, dtype=np.int8)
                x = z + sign * b[:, None]
                bank = probabilities(x, b, rate)
                tag = f"{design}_{q}_{seed}"
                extra = {}
                if fresh:
                    bank.update(sign=sign, readings=x)
                else:
                    with read(tag) as ref:
                        np.testing.assert_array_equal(ref["sign"], sign)
                        np.testing.assert_array_equal(ref["readings"], x)
                        for key in bank:
                            if key.startswith("ratio"):
                                continue
                            gap = np.max(np.abs(bank[key] - ref[key]))
                            require(gap < 1e-10, f"Different {key} for {tag}, {gap}")
                            extra["max_" + key] = gap
                for j in (1, 2, 3):
                    a, c = bank[f"observed{j}"], bank[f"expected{j}"]
                    pointwise = np.max(abs(a * bank[f"ratio{j}"] - c))
                    require(
                        pointwise < 1e-10, f"Identity at {tag} quarter {j} failed by {pointwise}"
                    )
                    rows.append(
                        dict(
                            design=design,
                            seed=seed,
                            fresh=fresh,
                            q=q,
                            quarter=j,
                            observed=a.mean(),
                            expected=c.mean(),
                            error=(a - c).mean(),
                            discrepancy=pointwise,
                            **extra,
                        )
                    )
                save(tag, bank)
        print(seed, len(rows), flush=True)
    summary = []
    for design in DESIGNS:
        for j in (1, 2, 3):
            sample = [r for r in rows if r["fresh"] and r["design"] == design and r["quarter"] == j]
            require(len(sample) == 64, "Different draw count")
            delta = np.array([r["error"] for r in sample])
            margin = t.ppf(0.975, 63) * delta.std(ddof=1) / 8
            summary.append(
                dict(
                    design=design,
                    quarter=j,
                    observed=np.mean([r["observed"] for r in sample]),
                    expected=np.mean([r["expected"] for r in sample]),
                    difference=delta.mean(),
                    low=delta.mean() - margin,
                    high=delta.mean() + margin,
                )
            )
    require(
        len(rows) == 864 and len(counts) == 360 and len(files) == 352, "Verification incomplete"
    )
    dest = OUT / "irregular_check"
    dest.mkdir()
    for tag, table in (("scores", rows), ("ranks", counts), ("differences", summary)):
        path = dest / (tag + ".csv")
        write_csv(path, table)
        files[path.name] = file_hash(path)
    sources = (
        "scripts/irregular_filter.py",
        "notes/irregular_check.md",
        str(upstream.relative_to(ROOT)),
    )
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            files=files,
            sources={k: file_hash(ROOT / k) for k in sources},
        ),
    )


if __name__ == "__main__":
    run()
