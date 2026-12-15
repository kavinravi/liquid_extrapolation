"""Evaluate full and measured one-change mixtures at fixed linear measurement budgets."""

from pathlib import Path

import numpy as np
from scipy.stats import t

from harness.storage import require
from scripts import path_likelihood as paths
from scripts.bridge_constant import CASES, decode, design, risk
from scripts.bridges import exact, signals
from scripts.compare import write_csv
from scripts.signed_modes import coordinates, quadratic
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

N = 12288
SEEDS = range(26301, 26317)
BUDGETS = (512, 1024, 2048)
DESIGNS = {d: (d // 8, d // 4, 3 * d // 8) for d in BUDGETS}
GRIDS = sorted(set(m for v in DESIGNS.values() for m in v) | {d // 2 for d in BUDGETS})
FINE = (32, 64, 128, 256)


def score(x, f, sign, k, q, m, plan, budgets, reference=None):
    y, z = coordinates(x, m, plan)
    orig, eta, base, mu, linear = quadratic(y, k, q, plan)
    full = base + np.sum(linear * z + mu * (z * z - 1), axis=1)
    transfers = paths.weights(y, k, plan)
    terms = paths.coefficients(*transfers)
    product, expansion = paths.unrestricted(z, plan["R"], transfers, terms)
    del transfers
    conditional, direction = paths.last_direction(plan["R"], terms)
    last = paths.read(direction, z)
    saved = dict(y=y, eta=eta, last=last)
    scores = {}

    def add(name, answer):
        require(answer.shape == f.shape and name not in scores, "Invalid estimator")
        saved[name] = answer
        scores[name] = risk(answer, f)
        scores[name + "_sign"] = risk(answer, sign)

    add("original", orig)
    add("projected", base)
    add("complete", full)
    add("product", product)
    add("expansion", expansion)
    add("conditional", conditional)
    add("one", conditional + last)
    add("one_quad", base + np.einsum("bi,bi->b", linear, z))
    if reference is not None:
        fixed = decode(x, k, q, m, reference)
        np.testing.assert_allclose(orig, fixed["original"], atol=3e-14)
        add("bridge", fixed["adjusted"])
    active = []
    for d in budgets:
        count = d - 2 * m - 1
        values = paths.adaptive(z, plan, terms, mu, linear, base, count)
        row = dict(d=d)
        for name, val in values.items():
            saved[f"d{d}_{name}"] = val
            if name in ("quadratic", "signed", "magnitude") or name.endswith("_pre"):
                row[name] = risk(val, f)
                row[name + "_sign"] = risk(val, sign)
        active.append(row)
    return scores, active, saved


def compare(panel, k, q, seed, fixed, active):
    rows = []
    for m, arm in active:
        d = arm["d"]
        ref = fixed[d // 2]
        row = dict(seed=seed, k=k, q=q, d=d, m=m, **{a: v for a, v in arm.items() if a != "d"})
        for tag, group, name in (
            ("bridge", ref, "bridge"),
            ("conditional", ref, "conditional"),
            ("projected", ref, "projected"),
            ("extra", ref, "one"),
            ("one", fixed[m], "one"),
            ("one_quad", fixed[m], "one_quad"),
        ):
            row[tag] = group[name]
            row[tag + "_sign"] = group[name + "_sign"]
        rows.append(row)
    require(
        {(r["d"], r["m"]) for r in rows} == {(d, m) for d, ms in panel.items() for m in ms},
        "Changed comparison panel",
    )
    return rows


def intervals(rows, checks):
    def emit(k, q, d, m, label, a):
        require(len(a) == len(SEEDS) and np.isfinite(a).all(), "Bad paired errors")
        radius = t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
        return dict(
            k=k,
            q=q,
            d=d,
            m=m,
            measure=label,
            mean=a.mean(),
            low=a.mean() - radius,
            high=a.mean() + radius,
        )

    for k, q in CASES:
        for d, groups in DESIGNS.items():
            for m in groups:
                group = [r for r in rows if (r["k"], r["d"], r["m"]) == (k, d, m)]
                require([r["seed"] for r in group] == list(SEEDS), "Missing training-free pair")
                for arm in (
                    "quadratic",
                    "magnitude",
                    "signed_pre",
                    "bridge",
                    "conditional",
                    "extra",
                    "one",
                    "one_quad",
                    "projected",
                ):
                    delta = np.array([r["signed"] - r[arm] for r in group])
                    yield emit(k, q, d, m, "signed_minus_" + arm, delta)
                for arm in ("quadratic", "magnitude"):
                    delta = np.array([r[arm] - r[arm + "_pre"] for r in group])
                    yield emit(k, q, d, m, arm + "_minus_pre", delta)
        for grid, start in (("long", 128), ("fine", 64)):
            group = [r for r in checks if r["k"] == k and r["grid"] == grid]
            for arm in ("product", "expansion", "complete", "conditional", "one"):

                def val(m):
                    g = [r for r in group if r["m"] == m]
                    require([r["seed"] for r in g] == list(SEEDS), "Missing rate pair")
                    return np.array([r[arm] for r in g])

                rate = np.log2(val(start) / val(4 * start)) / 2
                yield emit(k, q, 0, start, grid + "_exponent_" + arm, rate)


def run():
    root = ROOT / "results/local/one_change/raw"
    root.mkdir(parents=True)
    files, plans, fixed, rows, checks = {}, {}, {}, [], []

    def save(tag, data):
        require(all(np.isfinite(v).all() for v in data.values()), "Nonfinite likelihood test")
        path = root / (tag + ".npz")
        with path.open("xb") as f:
            np.savez(f, **data)
        files["raw/" + path.name] = file_hash(path)

    grids = {N: GRIDS} | {8 * m: [m] for m in FINE}
    for k, q in CASES:
        for n, ms in grids.items():
            for m in ms:
                plan = paths.design(n, k, q, m)
                plans[n, k, m] = plan
                if n == N and 2 * m in BUDGETS:
                    fixed[k, m] = design(n, k, q, m)
                save(f"basis_{n}_{k}_{m}", plan)
    for seed in SEEDS:
        for n, ms in grids.items():
            rng = np.random.default_rng([seed, n])
            z = rng.standard_normal((n, 128))
            u = rng.random(z.shape)
            save(f"draws_{seed}_{n}", dict(z=z, u=u))
            for k, q in CASES:
                sign = signals(u, k)
                x = z + np.sqrt(q / n) * sign
                f, _ = exact(x, k, q)
                save(f"inputs_{seed}_{n}_{k}", dict(sign=sign, x=x, full=f))
                ref, active = {}, []
                for m in ms:
                    budgets = [d for d in BUDGETS if n == N and m in DESIGNS[d]]
                    scores, active_rows, data = score(
                        x,
                        f,
                        sign[-1],
                        k,
                        q,
                        m,
                        plans[n, k, m],
                        budgets,
                        fixed.get((k, m)) if n == N else None,
                    )
                    save(f"trial_{seed}_{n}_{k}_{m}", data)
                    checks.append(
                        dict(
                            seed=seed,
                            k=k,
                            q=q,
                            n=n,
                            m=m,
                            grid="long" if n == N else "fine",
                            full_sign=risk(f, sign[-1]),
                            **scores,
                        )
                    )
                    ref[m] = scores
                    active.extend((m, r) for r in active_rows)
                if n == N:
                    rows.extend(compare(DESIGNS, k, q, seed, ref, active))
        print(seed, len(rows), len(checks), len(files), flush=True)
    summary = list(intervals(rows, checks))
    require(
        len(rows) == 576 and len(checks) == 768 and len(summary) == 436 and len(files) == 1216,
        "Incomplete likelihood experiment",
    )
    dest = OUT / "one_change"
    dest.mkdir()
    for key, values in (("scores", rows), ("checks", checks), ("intervals", summary)):
        path = dest / (key + ".csv")
        write_csv(path, values)
        files[path.name] = file_hash(path)
    sources = (
        "scripts/path_likelihood.py",
        "scripts/signed_modes.py",
        "scripts/bridge_constant.py",
        "scripts/bridges.py",
        "scripts/observation_blocks.py",
        "notes/one_change_test.md",
    )
    write_json(
        dest / "manifest.json",
        dict(
            files=files,
            source=file_hash(Path(__file__)),
            sources={p: file_hash(ROOT / p) for p in sources},
        ),
    )


if __name__ == "__main__":
    run()
