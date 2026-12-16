"""Check matched deadlines with fitted filters on the actual training bank."""

import argparse
import csv
import hashlib
import time

import numpy as np

from chains import installed
from harness import TASKS as registry
from harness.plan import load_config
from harness.storage import require
from scripts.compare import write_csv
from scripts.deadlines import TASKS, cases, report
from scripts.deadlines_transfer import BLOCKS
from scripts.response_filters import fit, predict, ARMS
from scripts.sweep_audit import ROOT, LOCAL, OUT


def bank_id(x, y):
    key = hashlib.sha256()
    for a in (x, y):
        key.update(str((a.shape, a.dtype)).encode())
        key.update(a.contiguous().numpy())
    return key.hexdigest()


def controls(coef, case):
    x = case["x"]
    query = x.reshape(-1, 9, 3)
    p = predict(coef, query, 1)[:, -1].reshape(*x.shape[:-2], 2)
    split = np.concatenate((x[1], x[1, ..., -1:, :]), axis=-2)
    split[..., -2:, -1] /= 2
    # Both controls use the commands and times alone.
    v = predict(coef, split.reshape(-1, 10, 3), 1)[:, -1].reshape(p[1].shape)
    np.testing.assert_allclose(v, p[1], rtol=0, atol=1e-10)
    return np.concatenate((p, v[None]))


def run(record):
    folder = LOCAL / "deadlines_controls"
    if record:
        folder.mkdir()
    rows = []
    for study, seeds in BLOCKS.items():
        cfg = load_config(ROOT / f"configs/{study}.json")
        n = cfg["training"]["steps"] * cfg["training"]["batch_size"]
        require(tuple(cfg["seeds"]) == seeds and n == 24576, "Mismatched settings")
        for task in TASKS:
            for s in seeds:
                start = time.perf_counter()
                train = registry[task].batches(s, 4, n)["train"]
                key = bank_id(*train)
                coef = fit(*(x.numpy() for x in train))
                arrays = {"coef": coef}
                for t in (0, 1):
                    a = cases(task.split("_")[-1], s, t)
                    p = arrays[f"pred_{t}"] = controls(coef, a)
                    arrays[f"truth_{t}"] = a["truth"]
                    arrays[f"x_{t}"] = a["x"]
                    for j, m in enumerate(ARMS):
                        info = dict(
                            task=task, model=m, seed=s, tail=t, bank=key, passed=1
                        )
                        rows.extend(info | r for r in report(a["truth"], p[..., j]))
                path = folder / f"{task}_{s}.npz"
                if record:
                    with path.open("xb") as f:
                        np.savez(f, **arrays, seconds=time.perf_counter() - start)
                else:
                    with np.load(path, allow_pickle=False) as f:
                        require(
                            set(f) == set(arrays) | {"seconds"} and f["seconds"] > 0,
                            "Changed files",
                        )
                        for k, v in arrays.items():
                            np.testing.assert_array_equal(f[k], v, strict=True)
            print(task, study, len(rows), flush=True)
    path = OUT / "deadlines_controls.csv"
    require(len(rows) == 1152, "Missing control scores")
    if record:
        require(not path.exists(), "Control scores already exist")
        write_csv(path, rows)
    with path.open() as f:
        require(
            list(csv.DictReader(f))
            == [{k: str(v) for k, v in r.items()} for r in rows],
            "Changed scores",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    with installed():
        run(parser.parse_args().record)
