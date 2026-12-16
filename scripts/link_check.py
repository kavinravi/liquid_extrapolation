"""Reconstruct the detector experiment, with a second likelihood and posterior calculation."""

import csv
import json

import numpy as np

from harness.storage import require
from scripts import link_replication as rep
from scripts import link_test as lt
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash


def likelihood(keys, mu):
    """Track the two sign masses explicitly and normalize after each observation."""
    n = keys.shape[-1]
    flip = -0.5 * np.expm1(-lt.RATE / n)
    plus = minus = 0.5
    log_p = 0.0
    for y in (keys[[0, 0, 1, 1, 2]] * mu[[0, 1, 0, 1, 2]]).transpose(2, 0, 1):
        pos = (plus + flip * (minus - plus)) * (1 + y)
        neg = (minus + flip * (plus - minus)) * (1 - y)
        total = pos + neg
        log_p += np.log(total)
        plus, minus = pos / total, neg / total
    return plus - minus, log_p


def check():
    configure()
    folder = OUT / "link_replication"
    files = json.loads((folder / "manifest.json").read_text())["files"]

    def read(stem):
        path = folder / (stem + ".csv")
        require(file_hash(path) == files[path.name], "Different compact export")
        with path.open() as f:
            return list(csv.DictReader(f))

    scores, bounds = [], []
    for key in rep.SEEDS:
        path = ROOT / f"results/local/link_replication/raw/{key}.npz"
        require(file_hash(path) == files["raw/" + path.name], "Different raw export")
        rows, prior, raw = lt.experiment(key)
        scores.extend(rows)
        bounds.extend(prior)
        with np.load(path, allow_pickle=False) as stored:
            require(set(stored.files) == set(raw), "Changed array inventory")
            for name, v in raw.items():
                np.testing.assert_array_equal(v, stored[name], strict=True)
        for n in lt.LENGTHS:
            post, ll = likelihood(raw[f"key_{n}"], raw[f"mu_{n}"])
            np.testing.assert_allclose(post, raw[f"post_{n}"], atol=1e-11, rtol=0)
            np.testing.assert_allclose(ll, raw[f"ll_{n}"], atol=1e-11, rtol=0)
            for m in ("none", *lt.DESIGNS):
                odds = ll[[1, 3]] - ll[[0, 2]]
                if m != "none":
                    odds += raw[f"{m}_llr"][:, None]
                _, mean, var = raw[f"{m}_prior_{n}"]
                p = np.exp(-np.logaddexp(0, -odds))
                q = np.exp(-np.logaddexp(0, odds))
                x, y = post[[0, 2]], post[[1, 3]]
                np.testing.assert_allclose(q * x + p * y, mean, atol=1e-11, rtol=0)
                np.testing.assert_allclose(
                    q * (x - mean) ** 2 + p * (y - mean) ** 2, var, atol=1e-12, rtol=0
                )
        print(key, len(raw), flush=True)
    for name, data in (
        ("scores", scores),
        ("bounds", bounds),
        ("intervals", rep.summarize(scores, bounds)),
        ("affinities", rep.affinities()),
    ):
        for actual, r in zip(read(name), data, strict=True):
            require(
                {k: v for k, v in actual.items() if v} == {k: str(v) for k, v in r.items()},
                "Different summary",
            )
    print(len(scores), len(bounds), "reproduced")


if __name__ == "__main__":
    check()
