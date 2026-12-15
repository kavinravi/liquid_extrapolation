import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from challenge import CONDITIONS, installed, stress
from harness import TASKS, evaluate
from harness.evaluation import predict
from research.evaluate import WORLDS, examples
from research.policies import Simplex
from scripts.action_analysis import symbols
from scripts.action_transfer import score

ROOT = Path(__file__).resolve().parents[1]


def test_all_source_folds():
    with (ROOT / "results/sweeps/action_census/errors.csv").open() as f:
        source = defaultdict(lambda: defaultdict(set))
        for r in csv.DictReader(f):
            task, s, _ = r["key"].split("/")
            source[task.split("_")[-1]][s].add(tuple(json.loads(r["word"])))
    stored = json.loads((ROOT / "challenge/minima.json").read_text())
    assert stored == {
        w: {s: [list(v) for v in sorted(words)] for s, words in d.items()}
        for w, d in source.items()
    }
    for world, seeds in source.items():
        assert len(seeds) == 12
        for s in seeds:
            target = set()
            for x, y in stress(world, int(s)).values():
                start, ops = symbols(x.numpy())
                for i, (a, b, c, d) in enumerate(ops.reshape(-1, 4, ops.shape[1])):
                    j = i * 4
                    assert np.all(start[j : j + 4] == start[j])
                    assert np.array_equal(np.sort(a), np.sort(c))
                    assert np.array_equal(a[a != 0], d[d != 0])
                    assert y[j, -1] == y[j + 3, -1]
                    word = (start[j], *a)
                    assert word not in target
                    target.add(word)
            assert target == set().union(*(v for other, v in seeds.items() if s != other))


def test_evaluate_and_export_agree():
    previous = TASKS.copy()
    with installed(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(74)
        assert len(TASKS) == 2 * len(WORLDS)
        task = TASKS["single_challenge_mixed_probe_erase12"]
        bank = task.batches(2791, 8, 12, case_seed=42)
        expected = examples("erase12", "mixed", 12, 2791)
        assert all(torch.equal(a, b) for a, b in zip(bank["train"], expected, strict=True))
        model = Simplex(task, 32, power=2)
        result = evaluate(model, task, bank=bank)
        cases = {k: v for k, v in bank.items() if k.startswith("stress") or k == "id"}
        raw = predict(model, task, cases, "cpu", 128)
        rows, data = score(cases, raw, model, result.predictions["id"])
        assert len(rows) == len(CONDITIONS) * 2
        assert "id_double" in data
        for r in rows:
            assert r["id_flips"] == 0 and r["words"] == 347
            for k, name in (("terminal_bits", "mistakes"), ("path_bits", "failed_paths")):
                assert int(r[k], 16).bit_count() == r[name]
            if r["precision"] == 32:
                hits = sum(
                    result.metrics[k][r["condition"]] * len(y) / 4
                    for k, (_, y) in cases.items()
                    if k != "id"
                )
                assert round(hits) == r["words"] - r["mistakes"]
    assert TASKS == previous
