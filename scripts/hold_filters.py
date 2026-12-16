"""How much does fixing unit equilibrium help the ordinary dictionary of filters?"""

import argparse
import csv
import hashlib
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.special import softmax

import plants
from contexts import KINDS, META, COUNT, NOISE, score
from harness import TASKS
from harness.plan import load_config
from harness.storage import require
from retrofits import installed
from scripts.blend_controls import weights
from scripts.compare import write_csv
from scripts.context_controls import candidates
from scripts.sweep_summary import OUT
from src.pilot import ROOT

GRIDS = ("id", "mild", "longer", "four", "eight", "rates")
REPEATS = {
    "longer": ("equal", 2),
    "four": ("repeat_four", 4),
    "eight": ("repeat_eight", 8),
}


def ridge(table, y, penalty, unit):
    size = table.shape[1]
    if unit:
        center = table.mean(1, keepdims=True)
        table = table - center
        y = y - center[:, 0]
    gram = table.transpose(0, 2, 1) @ table / size
    alpha = np.linalg.solve(gram + penalty * np.eye(table.shape[-1]), y[..., None])
    w = (table @ alpha)[..., 0] / size
    if unit:
        w = w - w.mean(1, keepdims=True) + 1 / size
        np.testing.assert_allclose(w.sum(1), 1, atol=1e-11, rtol=0)
    return w


def fit(kind, history):
    c = history[..., [0, 1, 3]]
    y = history[..., 2]
    generic = candidates("dictionary", c)
    actual = candidates(kind, c)
    bank = {"dictionary": weights(generic, y, "dictionary")}
    for unit, label in ((False, "filters"), (True, "unit_gain")):
        for penalty, tag in ((0.001, ""), (NOISE**2, "_noise")):
            bank[label + tag] = ridge(generic, y, penalty, unit)
    np.testing.assert_allclose(
        bank["filters"], weights(generic, y, "filters"), atol=1e-12, rtol=0
    )
    likelihood = -((actual - y[:, None, :]) ** 2).sum(2) / (2 * NOISE**2)
    privileged = {
        "moments": weights(actual, y, "moments"),
        "posterior": softmax(likelihood, axis=1),
    }
    return bank, privileged


def calculations(kind, batches):
    results = {}
    for g, (x, y) in batches.items():
        results["x_" + g], results["y_" + g] = x.numpy(), y.numpy()
    fits = {}
    stats = {}
    for g in GRIDS:
        x = results["x_" + g]
        k = "rates" if g == "rates" else "id"
        if k not in fits:
            fits[k] = fit(kind, x[:, 0, :META].reshape(-1, COUNT, 4).astype(float))
            for group in fits[k]:
                for m, w in group.items():
                    results[f"weights_{k}_{m}"] = w
        else:
            require(
                np.array_equal(x[:, 0, :META], results["x_id"][:, 0, :META]),
                "Mismatched calibration",
            )
        pred = {"equilibrium": x[..., META : META + 1].copy()}
        for family, group in zip(("dictionary", kind), fits[k], strict=True):
            table = candidates(family, x[..., META:])
            if g in REPEATS:
                name, n = REPEATS[g]
                repeated = candidates(family, results["x_" + name][..., META:])
                np.testing.assert_allclose(
                    repeated[..., n - 1 :: n], table, atol=1e-10, rtol=1e-10
                )
            for m, w in group.items():
                pred[m] = np.einsum("nk,nkt->nt", w, table)[..., None]
        for m, p in pred.items():
            results[g + "_" + m] = p
            scores = score(p, results["y_" + g])
            require(all(np.isfinite(v) for v in scores.values()), "Invalid prediction")
            if m == "equilibrium":
                np.testing.assert_allclose(
                    scores["difference"], scores["floor"], atol=1e-12, rtol=0
                )
            stats.setdefault(m, dict(task="blend_" + kind, model=m)).update(
                {g + "_" + k: v for k, v in scores.items()}
            )
    return results, list(stats.values())


def run(panel, record):
    study = {"pilot": "retro_pilot", "confirm": "retro_a"}[panel]
    cfg = load_config(ROOT / "configs" / (study + ".json"))
    key = "hold_filters_" + panel
    dest = ROOT / "results/local" / key
    path = OUT / (key + ".csv")
    if record:
        require(not path.exists(), "Keep original controls")
        dest.mkdir()
    out = []
    for kind in KINDS:
        t = TASKS["blend_" + kind]
        data = t.batches(cfg["seeds"][0], cfg["eval_size"], case_seed=cfg["case_seed"])
        a, b = np.polynomial.legendre.leggauss(64)
        start = perf_counter()
        with patch.multiple(plants, NODES=a, WEIGHTS=b):
            arrays, rows = calculations(kind, data)
        elapsed = perf_counter() - start
        sha = hashlib.sha256()
        for k, v in sorted(arrays.items()):
            sha.update(k.encode())
            sha.update(v.tobytes())
        archive = dest / (kind + ".npz")
        if record:
            with archive.open("xb") as f:
                np.savez(f, seconds=elapsed, **arrays)
        elif dest.exists():
            with np.load(archive, allow_pickle=False) as f:
                require(
                    set(f) == set(arrays) | {"seconds"} and float(f["seconds"]) > 0,
                    "Invalid archive",
                )
                for k, v in arrays.items():
                    np.testing.assert_array_equal(f[k], v)
        out.extend(
            dict(**row, pairs=cfg["eval_size"] // 2, arrays=sha.hexdigest())
            for row in rows
        )
        print(kind, len(rows), sha.hexdigest(), round(elapsed, 2), flush=True)
    require(len(out) == 32, "Missing control")
    if record:
        write_csv(path, out)
    else:
        with path.open() as f:
            require(
                list(csv.DictReader(f))
                == [{k: str(v) for k, v in r.items()} for r in out],
                "Changed controls",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=("pilot", "confirm"))
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    with installed():
        run(args.panel, args.record)
