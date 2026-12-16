"""Correct the first-order prediction using only quantities linear in the keys."""

import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from harness.storage import require
from scripts import order_check as oc
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def corrected(amount, rate):
    """Time on the first axis. Return the linear filter, two corrections and a cubic."""
    lam = np.exp(-rate / len(amount))
    u = v = w = cubic = lin = 0.0
    for x in amount:
        proj = 3 * v * u - 2 * w
        lin = lam * (lin - (1 - lam**2) * proj / 3)
        cubic = lam * (cubic - (1 - lam**2) * u**3 / 3)
        u = lam * u + x
        v = lam**2 * v + x**2
        w = lam**3 * w + x**3
    return u, lin, lin - v * u + 2 * w / 3, cubic


def weight(t, k, logit):
    if not logit:
        return 1.0
    return -np.expm1(-2 * k * (1 - t)) / k if k else 2 * (1 - t)


def discrete(n, k, logit):
    # For last index m, take twice the sum of products over unordered earlier indices.
    m = np.arange(3, n + 1)
    t = m / n

    def moment(c):
        return np.expm1(-c * k * (m - 1) / n) / np.expm1(c * k / n) * -1 if k else m - 1

    return (
        2
        * np.sum(np.exp(-2 * k * (1 - t)) * weight(t, k, logit) ** 2 * (moment(2) ** 2 - moment(4)))
        / n**3
    )


def integral(k, logit):
    def term(t):
        s = -np.expm1(-2 * k * t) / (2 * k) if k else t
        return 2 * np.exp(-2 * k * (1 - t)) * (weight(t, k, logit) * s) ** 2

    result, error = quad(term, 0, 1, epsabs=1e-14, epsrel=1e-12)
    require(error < 1e-12, "Inaccurate integral")
    return result


def verify(n, k, keys):
    u, lin, direct, cubic = corrected(keys / np.sqrt(n), k)
    order = np.bitwise_count(np.arange(2**n))
    tri = np.array(list(combinations(range(1, n + 1), 3)))
    i, j, m = tri.T
    indices = np.sum(1 << (tri - 1), axis=1)
    for logit, target, proj in ((True, cubic, lin), (False, cubic - u**3 / 3, direct)):
        coef = oc.walsh(target) / 2**n
        expected = -2 * np.exp(-k * (n + m - i - j) / n) / n**1.5
        if logit:
            expected *= -np.expm1(-2 * k * (1 - m / n))
        np.testing.assert_allclose(coef[indices], expected, atol=2e-14, rtol=1e-12)
        np.testing.assert_allclose(
            oc.walsh(np.where(order == 1, coef, 0)), proj, atol=3e-14, rtol=1e-12
        )
        np.testing.assert_allclose(
            discrete(n, k, logit) * (k**2 if logit else 1),
            coef[indices] @ coef[indices],
            atol=2e-15,
            rtol=1e-12,
        )
    return u, lin, direct


def run():
    base = OUT / "order_check"
    raw = ROOT / "results/local/order_correction/raw"
    raw.mkdir(parents=True)
    prec = OUT / "order_precision/scores.csv"

    def table(p):
        with p.open() as f:
            return {
                (r["n"], r["a"], r["rate"], r["kind"], r["degree"]): r for r in csv.DictReader(f)
            }

    old, high = table(base / "scores.csv"), table(prec)
    require(len(high) == len(old) == 648 and old.keys() == high.keys(), "Missing inputs")
    hashes = json.loads((base / "manifest.json").read_text())["files"]
    scores, coeffs, files = [], [], {}
    for k in (0, 1 / 1024, 1 / 32, 1 / 8, 0.5, 2, 4):
        for logit in (False, True):
            c = integral(k, logit)
            if k == 0:
                np.testing.assert_allclose(c, 4 / 15 if logit else 2 / 3, atol=1e-14)
            for n in (8, 16, 256, 4096, 65536):
                coeffs.append(
                    dict(
                        n=n,
                        rate=k,
                        kind="logit" if logit else "direct",
                        discrete=discrete(n, k, logit),
                        limit=c,
                    )
                )
    for n in (8, 12, 16):
        keys = oc.cube(n)
        for rate in (0, 1 / 32, 1 / 8, 0.5, 2, 4):
            u, lin, direct = verify(n, rate, keys)
            for a in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 1.5):
                name = f"{n}_{a}_{rate}.npz"
                p = ROOT / "results/local/order_check/raw" / name
                require(file_hash(p) == hashes["raw/" + name], "Bad archive")
                with np.load(p, allow_pickle=False) as data:
                    y, h = data["y"], data["density"]
                    np.testing.assert_allclose(u, data["linear"], atol=1e-13)
                pred = dict(logit=np.tanh(a * u + a**3 * lin), direct=a * u + a**3 * direct)
                for kind, value in pred.items():
                    key = (str(n), str(a), str(rate), kind, "1")
                    r = high[key]
                    lower = max(float(r["global_lower"]), float(r["block_lower"]))
                    result = np.mean(h * (y - value) ** 2)
                    require(
                        np.isfinite(result) and result + 1e-25 >= lower * (1 - 1e-7),
                        "Below theoretical floor",
                    )
                    if kind == "logit" and not rate:
                        require(result < 1e-20, "Bad static correction")
                        result = 0.0
                    scores.append(
                        dict(
                            n=n,
                            a=a,
                            rate=rate,
                            kind=kind,
                            lower=lower,
                            projected=float(r["projected"]),
                            linear=float(old[key]["taylor"]),
                            corrected=result,
                            cubic=float(old[key[:-1] + ("3",)]["taylor"]),
                        )
                    )
                with (raw / name).open("xb") as f:
                    np.savez(f, **pred)
                files["raw/" + name] = file_hash(raw / name)
    require(len(scores) == 216 and len(coeffs) == 70 and len(files) == 108, "Incomplete run")
    out = OUT / "order_correction"
    out.mkdir()
    for fn, rows in (("scores.csv", scores), ("limits.csv", coeffs)):
        write_csv(out / fn, rows)
        files[fn] = file_hash(out / fn)
    refs = (
        base / "scores.csv",
        base / "manifest.json",
        prec,
        ROOT / "notes/order_correction.md",
        ROOT / "scripts/order_check.py",
    )
    write_json(
        out / "manifest.json",
        dict(
            files=files,
            source=file_hash(Path(__file__)),
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in refs},
        ),
    )
    print(len(scores), len(coeffs))


if __name__ == "__main__":
    run()
