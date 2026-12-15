"""Score all six task-supervision cells, including the dense lookup control and 24 frozen tests."""

import hashlib
import json
from collections import defaultdict

import numpy as np
import torch

from scripts.compare import OUT, effect, holm, load, write_csv
from scripts.extension_results import uniform
from src.pilot import ROOT
from study.run import configure, file_hash
from supplement.transfer import datasets

PAIRS = (
    ("point_cfc", "point_gru"),
    ("point_cfc", "point_direct"),
    ("win2_cfc", "token_cfc"),
    ("win2_cfc", "win2_direct"),
)


def digest(pair):
    h = hashlib.sha256()
    for a in pair:
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.contiguous().numpy())
    return h.hexdigest()


def counts(train):
    x, y = train
    n = x.shape[-1] - 4
    if (y < 0).any():
        raise ValueError("Consecutive state labels are needed to estimate the table")
    actions = x[:, 1:, :-1].argmax(-1) - n
    keys = (actions * n + y[:, :-1]) * n + y[:, 1:]
    freq = torch.bincount(keys.flatten(), minlength=3 * n * n).reshape(3, n, n)
    if (freq.sum(2) == 0).any() or ((freq > 0).sum(2) != 1).any():
        raise ValueError("Missing or conflicting transitions in training")
    return freq


def lookup(freq, x):
    table = freq.argmax(-1)
    ids = x[..., :-1].argmax(-1)
    y = [ids[:, 0]]
    for a in ids[:, 1:].unbind(1):
        y.append(table[a - table.shape[1], y[-1]])
    return torch.stack(y, 1)


def baseline(plan, raw):
    """Regenerate from the locked sampler and verify against the actual input and target bytes."""
    control = []
    arrays = {}
    train = plan["training"]
    for t in plan["tasks"]:
        if not t.startswith("dense_"):
            continue
        for seed in plan["seeds"]:
            bank = datasets(t, seed, train["steps"] * train["batch_size"], train["eval_size"])
            ids = {k: digest(v) for k, v in bank.items()}
            assert ids == raw[t, seed]
            other = raw["single_" + t[6:], seed]
            assert all(other[k] == ids[k] for k in ids if k != "train")
            x, y = bank.pop("train")
            single = datasets("single_" + t[6:], seed, len(x), train["eval_size"])["train"]
            assert digest(single) == other["train"] and torch.equal(single[0], x)
            keep = single[1] != -100
            assert (keep.sum(1) == 1).all() and torch.equal(single[1][keep], y[keep])
            freq = counts((x, y))
            key = f"{t}_{seed}"
            arrays[key + "_counts"] = freq.numpy()
            result = dict(
                task=t,
                seed=seed,
                min_count=int(freq.sum(2).min()),
                cells=freq.shape[0] * freq.shape[1],
            )
            for name, (a, b) in bank.items():
                pred = lookup(freq, a)
                arrays[key + "_" + name] = pred.byte().numpy()
                result[name] = float((pred == b).all(1).double().mean())
            control.append(result)
    path = OUT / "private" / "count_baseline.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **arrays)
    assert len(control) == 36
    print("Count baseline", len(control), "fits and", len(arrays), "arrays", file_hash(path))
    return control


def comparisons(table):
    tests = []
    for task in sorted({t for t, _ in table}):
        for a, b in PAIRS:
            u, v = table[task, a], table[task, b]
            assert u.keys() == v.keys() and len(u) == 12
            delta = [int(u[i]["perfect"]) - int(v[i]["perfect"]) for i in sorted(u)]
            stats = effect(delta)
            ok = all(u[i]["id_ok"] and v[i]["id_ok"] for i in u)
            tests.append(
                dict(
                    task=task,
                    arm=a,
                    control=b,
                    all_id=ok,
                    losses=delta.count(-1),
                    net=sum(delta),
                    **stats,
                )
            )
    assert len(tests) == 24
    holm(tests)
    for r in tests:
        r["pass"] = r["net"] >= 3 and r["all_id"] and r["p_holm"] < 0.05
    return tests


def analyze():
    plan = json.loads((ROOT / "configs/transfer.json").read_text())
    raw, table, rows = {}, defaultdict(dict), []
    for r in load("transfer"):
        task, seed, arm = r["config"]["task"], r["config"]["seed"], r["arm"]
        assert raw.setdefault((task, seed), r["data"]) == r["data"]
        m = r["metrics"]
        ok = m["id"]["final"] >= 0.95
        row = dict(
            task=task,
            arm=arm,
            seed=seed,
            id_ok=ok,
            act_ok=ok and m["act192"]["final"] >= 0.9,
            perfect=all(view["exact"] == 1.0 for view in m.values()),
            params=r["params"],
            train_s=r["train_s"],
            ms=r["ms"],
            tokens=r["tokens"],
            tok_s=r["tok_s"],
            clips=r["clips"],
            peak_mib=r["peak_bytes"] / 2**20,
            last_loss=r["last_loss"],
            record=r["record_sha256"],
            **{
                f"{k}_{s}": v
                for k, split in m.items()
                for s, v in split.items()
                if s not in ("prefix_count", "correct_given_prefix")
            },
        )
        rows.append(row)
        table[task, arm][seed] = row
    assert len(rows) == 936 and len(table) == 78
    means = []
    for (task, arm), group in sorted(table.items()):
        g = list(group.values())
        assert sorted(group) == plan["seeds"]
        keys = [
            k
            for k in g[0]
            if k not in ("task", "arm", "record", "seed", "id_ok", "act_ok", "perfect")
        ]
        means.append(
            dict(
                task=task,
                arm=arm,
                n=len(g),
                n_id=sum(r["id_ok"] for r in g),
                n_act=sum(r["act_ok"] for r in g),
                n_perfect=sum(r["perfect"] for r in g),
                **uniform(g, keys),
            )
        )
    write_csv(OUT / "transfer.csv", rows)
    write_csv(OUT / "transfer_means.csv", means)
    write_csv(OUT / "transfer_contrasts.csv", comparisons(table))
    write_csv(OUT / "transfer_lookup.csv", baseline(plan, raw))


if __name__ == "__main__":
    configure()
    analyze()
