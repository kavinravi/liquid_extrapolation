"""Count all earliest real-arithmetic failures and measure their sampling probabilities."""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

from harness import TASKS
from harness.plan import digest
from research.evaluate import install
from scripts.action_shortest import linear_search, models, read
from scripts.compare import write_csv
from scripts.projective_search import nonlinear_search
from scripts.sweep_audit import check, sources
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

# Audited 960 training records on ML2. The digest covers all 96 groups.
BANKS = "94cfa20d5a809f6c04a4f39f23ac50c8ca1032895a80927005c38daaecffbd4c"


def data_key(pair):
    h = hashlib.sha256()
    for a in pair:
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.contiguous().numpy())
    return h.hexdigest()


def histories(task, seed, cfg):
    count = cfg["training"]["steps"] * cfg["training"]["batch_size"]
    with patch.dict(TASKS):
        install()
        bank = TASKS[task].batches(int(seed), cfg["eval_size"], count, case_seed=cfg["case_seed"])
    keys = {k: data_key(bank[k]) for k in ("train", "id", "act192")}

    def encode(x):
        a = x.numpy()[:, :, :-1].argmax(-1).astype(np.uint8)
        a[:, 1:] -= x.shape[-1] - 4
        return a

    a, labels = bank["train"]
    b = bank["act192"][0]
    assert np.array_equal(b[:, :24].numpy(), bank["id"][0].numpy())
    return keys, (encode(a), labels.numpy(), encode(b))


def classify(args, power, length, grid):
    failures = []
    retries = []
    if power == 1:
        _, cost = linear_search(*args, length, census=failures)
    else:
        for grid in (grid, 2 * grid, 4 * grid, 8 * grid, 16 * grid):
            failures = []
            try:
                _, cost = nonlinear_search(*args, power, length, grid, census=failures)
                break
            except ArithmeticError as e:
                retries.append((grid, str(e)))
        else:
            raise ArithmeticError(retries)
    assert failures and all(len(v) == length and g > 0 for v, g in failures)
    assert len({tuple(v) for v, g in failures}) == len(failures)
    return sorted(failures), dict(grid=grid, retries=json.dumps(retries), work=sum(cost))


def risk(words, states, histories):
    m = len(words[0])
    waits = [w[1:].count(0) for w in words]
    prob = Fraction(sum(2 ** (m - 1 - w) for w in waits), states * 5 ** (m - 1))
    rare = Fraction(sum(98**w for w in waits), states * 100 ** (m - 1))
    assert 0 < prob <= 1 and 0 < rare <= 1

    def keys(values):
        return np.ascontiguousarray(values[:, :m]).view(np.dtype((np.void, m))).ravel()

    train, labels, test = histories
    bad = keys(np.array(words, np.uint8))
    row = dict(
        failures=len(words),
        possible=states * 3 ** (m - 1),
        probability=str(prob),
        rare_probability=str(rare),
        random_p=float(prob),
        rare_p=float(rare),
        detect128=-math.expm1(128 * math.log1p(-float(prob))) if prob < 1 else 1.0,
        test_hits=int(np.isin(keys(test), bad).sum()),
    )
    if m <= train.shape[1]:
        hit = np.isin(keys(train), bad)
        row.update(
            train_hits=int(hit.sum()), labeled_hits=int((hit & (labels[:, m - 1] != -100)).sum())
        )
    return row


def run(folder):
    if not __debug__:
        raise RuntimeError("Proof checks require Python assertions")
    configure()
    root = OUT / "action_shortest"
    original = json.loads((root / "manifest.json").read_text())
    sources(original["sources"])
    check(root / "scores.csv", original["files"]["scores.csv"])
    cfg = json.loads((OUT / "action_sweep/report/study.json").read_text())["config"]
    shortest = read(root / "scores.csv")
    folder.mkdir(parents=True, exist_ok=False)
    results, witnesses, banks = [], [], {}
    previous = None
    for key, trial, args, power in models():
        if key not in shortest:
            continue
        row = shortest.pop(key)
        assert row["trial"] == trial
        group = key.rsplit("/", 1)[0]
        if group != previous:
            previous = group
            print(group, flush=True)
            banks[group], data = histories(*group.split("/"), cfg)
        size = int(row["length"])
        errors, stats = classify(args, power, size, int(row["resolution"]))
        words = [v for v, g in errors]
        assert json.loads(row["word"]) in words
        outcome = risk(words, len(args[3]), data)
        results.append(dict(key=key, trial=trial, length=size, **outcome, **stats))
        witnesses.extend(dict(key=key, word=json.dumps(v), margin=str(g)) for v, g in errors)
    assert not shortest and len(results) == 381 and len(banks) == 96 and digest(banks) == BANKS
    write_csv(folder / "scores.csv", results)
    write_csv(folder / "errors.csv", witnesses)
    write_json(folder / "banks.json", banks)
    files = [
        "scripts/action_census.py",
        "scripts/action_shortest.py",
        "scripts/projective_search.py",
        "results/sweeps/action_shortest/scores.csv",
        "results/sweeps/action_shortest/manifest.json",
        "supplement/transfer.py",
    ]
    write_json(
        folder / "manifest.json",
        dict(
            study=original["study"],
            keys=BANKS,
            sources=original["sources"] | {s: file_hash(ROOT / s) for s in files},
            files={f: file_hash(folder / f) for f in ("scores.csv", "errors.csv", "banks.json")},
        ),
    )
    print(len(witnesses), "minimum length errors,", len(banks), "verified bank groups")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
