"""Finite-budget validation of signed pairing against magnitude and fixed observations."""

from pathlib import Path

import numpy as np
from scipy.stats import t

from harness.storage import require
from scripts.bridge_constant import CASES, decode, design, sensitivity
from scripts.bridges import signals
from scripts.compare import write_csv
from scripts.signed_modes import basis, compare, coordinates, prior, quadratic
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

N = 16384
DESIGNS = {64: (512, 1024), 256: (1024, 2048)}
SEEDS = range(26101, 26117)
ARMS = ("fixed", "fixed_linear", "magnitude", "signed", "omit")


def constants(effect):
    p = np.mean(np.sqrt(np.maximum(effect, 0)), axis=0)
    r = np.mean(np.sqrt(np.maximum(-effect, 0)), axis=0)
    return dict(mag=(p + r) ** 4, sign=p**4 + r**4, second=np.mean(effect**2, axis=1))


def risk(a, b):
    return np.mean((a - b) ** 2)


def score(noise, u, seed, k, q, m, budgets, plan, rms, ref):
    n, batch = noise.shape
    sign = signals(u, k)
    x = noise + np.sqrt(q / n) * sign
    full, jump = sensitivity(x, k, q)
    y, z = coordinates(x, m, plan)
    _, residual = coordinates(noise, m, plan)
    orig, eta, base, mu, linear = quadratic(y, k, q, plan)
    complete = base + np.sum(linear * z + mu * (z * z - 1), axis=1)
    proposed = (rms[:, None] * plan["lam"]).ravel()
    linear_sums = z.reshape(batch, m, -1) @ plan["cross"]
    np.testing.assert_allclose(
        np.einsum("bi,bi->b", linear, z),
        k * q / (2 * m * m) * np.einsum("mbr,mbr,mb->b", linear_sums.transpose(1, 0, 2), y, eta),
        atol=1e-13,
    )
    saved = dict(y=y, eta=eta, linear_sums=linear_sums, base=base, orig=orig, complete=complete)
    if m == min(DESIGNS):
        saved.update(sign=sign, x=x, full=full, jump=jump)
    full_const = constants(jump)
    approx_const = constants(eta)
    for prefix, data in (("full", full_const), ("coarse", approx_const)):
        saved.update({prefix + "_" + name: v for name, v in data.items()})
    noise_full = np.sum(linear * residual + mu * (residual**2 - 1), axis=1)
    saved["noise_full"] = noise_full
    header = dict(
        seed=seed,
        n=n,
        k=k,
        q=q,
        m=m,
        scale=2 * (k * q) ** 2 / (3 * np.pi**4),
        c_fixed=np.mean(np.sqrt(rms)) ** 4,
        c_mag=full_const["mag"].mean(),
        c_sign=full_const["sign"].mean(),
        e_mag=approx_const["mag"].mean(),
        e_sign=approx_const["sign"].mean(),
        full_sign=risk(full, sign[-1]),
        coarse=risk(orig, full),
        projected=risk(base, full),
        remainder=risk(complete, full),
        complete_sign=risk(complete, sign[-1]),
    )
    rows = []
    for d in budgets:
        row = dict(**header, d=d)
        tag = f"d{d}_"
        answers, variances, measure = compare(mu, linear, z, proposed, d - 2 * m, m)
        check = compare(mu, linear, residual, proposed, d - 2 * m, m)[0]
        derived = decode(x, k, q, d // 2, ref[d])
        pred = derived["adjusted"]
        for key in ("left", "right", "adjusted"):
            saved[tag + key] = derived[key]
        saved.update({tag + key: v for key, v in measure.items()})
        row.update(
            bridge=risk(pred, full), bridge_sign=risk(pred, sign[-1]), lower=measure["lower"].mean()
        )
        require(tuple(answers) == ARMS, "Unexpected estimators")
        for key, inc in answers.items():
            out = base + inc
            saved.update(
                {
                    tag + key: out,
                    tag + key + "_check": check[key],
                    tag + key + "_variance": variances[key],
                }
            )
            row[key] = risk(out, full)
            row[key + "_sign"] = risk(out, sign[-1])
            row[key + "_quad"] = risk(out, complete)
            row[key + "_check"] = risk(check[key], noise_full)
            row[key + "_variance"] = variances[key].mean()
        require(
            row["lower"] <= row["signed_variance"] + 1e-16
            and row["signed_variance"] <= row["magnitude_variance"] + 1e-16,
            "Inconsistent tails",
        )
        rows.append(row)
    return saved, rows


def intervals(rows):
    for k, q in CASES:
        for m, budgets in DESIGNS.items():
            for d in budgets:
                group = [r for r in rows if (r["k"], r["m"], r["d"]) == (k, m, d)]
                require([r["seed"] for r in group] == list(SEEDS), "Missing pair")

                def val(name):
                    return np.array([r[name] for r in group])

                values = {}
                for arm in (*ARMS, "bridge"):
                    if arm != "signed":
                        values["signed_minus_" + arm] = val("signed") - val(arm)
                        if arm != "bridge":
                            values["quad_minus_" + arm] = val("signed_quad") - val(arm + "_quad")
                    if arm != "bridge":
                        values["check_" + arm] = val(arm + "_check") / val(arm + "_variance")
                for name, a in values.items():
                    radius = t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
                    yield dict(
                        k=k,
                        q=q,
                        m=m,
                        d=d,
                        measure=name,
                        mean=a.mean(),
                        low=a.mean() - radius,
                        high=a.mean() + radius,
                    )


def run():
    raw = ROOT / "results/local/adaptive/raw"
    raw.mkdir(parents=True)
    files, plans, ref = {}, {}, {}
    rows = []

    def save(tag, bank):
        require(all(np.isfinite(v).all() for v in bank.values()), "Nonfinite record")
        path = raw / (tag + ".npz")
        with path.open("xb") as f:
            np.savez(f, **bank)
        files["raw/" + path.name] = file_hash(path)

    rng = np.random.default_rng(26099)
    for k, q in CASES:
        ref[k] = {d: design(N, k, q, d // 2) for d in (512, 1024, 2048)}
        for m in DESIGNS:
            plan = basis(N, k, q, m)
            fixed = prior(rng, 4096, k, m, plan)
            plans[k, m] = (plan, fixed["rms"])
            save(f"design_{k}_{m}", dict(**plan, **fixed))
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((N, 128))
        u = rng.random(noise.shape)
        save(f"draws_{seed}", dict(noise=noise, u=u))
        for k, q in CASES:
            for m, budgets in DESIGNS.items():
                bank, group = score(noise, u, seed, k, q, m, budgets, *plans[k, m], ref[k])
                save(f"trial_{seed}_{k}_{m}", bank)
                rows.extend(group)
        print(seed, len(rows), flush=True)
    stats = list(intervals(rows))
    require(
        len(rows) == 256 and len(stats) == 224 and len(files) == 152, "Incomplete signed comparison"
    )
    dest = OUT / "adaptive"
    dest.mkdir()
    for key, data in (("scores", rows), ("intervals", stats)):
        path = dest / (key + ".csv")
        write_csv(path, data)
        files[path.name] = file_hash(path)
    sources = (
        "scripts/signed_modes.py",
        "scripts/bridges.py",
        "scripts/bridge_constant.py",
        "scripts/observation_blocks.py",
        "notes/adaptive_test.md",
    )
    write_json(
        dest / "manifest.json",
        dict(
            files=files,
            source=file_hash(Path(__file__)),
            sources={k: file_hash(ROOT / k) for k in sources},
        ),
    )


if __name__ == "__main__":
    run()
