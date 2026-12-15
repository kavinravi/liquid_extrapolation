"""Predeclared one-step vs subdivision contrasts, including failed fits and paired holds."""

from collections import defaultdict

import numpy as np

from scripts.compare import OUT, effect, holm, load, write_csv
from scripts.extension_results import uniform

PAIRS = (
    ("norm_spiral", "event_spiral"),
    ("linear_spiral", "norm_spiral"),
    ("linear_polar", "linear_spiral"),
    ("linear_damped", "linear_spiral"),
    ("linear_damped", "token_gru"),
)


def paired(x, y, refined=False):
    """Positive is lower error for x. Only pair seeds observed on both sides."""
    assert x.keys() == y.keys()
    seeds = sorted(i for i in x if x[i]["fit"] and y[i]["fit"])
    full = len(seeds) == len(x)
    out = dict(n=len(seeds), all_fits=full, lead=False)
    if len(seeds) < 2:
        return out
    ok = full and all(x[i]["qualified"] and y[i]["qualified"] for i in seeds)
    comparison = "fine_rmse" if refined else "rmse"
    a = np.array([x[i]["x8_rmse"] for i in seeds])
    b = np.array([y[i][f"x8_{comparison}"] for i in seeds])
    mild = np.mean([x[i]["x3_rmse"] - y[i][f"x3_{comparison}"] for i in seeds]) <= 0
    estimate = effect(b - a)
    gain = 1 - a.mean() / b.mean()
    return (
        out
        | estimate
        | dict(
            mean=a.mean(),
            control_mean=b.mean(),
            all_id=ok,
            mild_guard=mild,
            rel_gain=gain,
            lead=ok and mild and gain >= 0.1 and estimate["low"] > 0,
        )
    )


def analyze():
    table = defaultdict(dict)
    rows = []
    common = {}
    for record in load("structured"):
        cfg = record["config"]
        task, arm, seed = cfg["task"], record["arm"], cfg["seed"]
        key = (task.removeprefix("hold_"), seed)
        data = {k: v for k, v in record["data"].items() if k != "train"}
        assert common.setdefault(key, data) == data
        success = "error" not in record
        row = dict(task=task, arm=arm, seed=seed, fit=success, record=record["record_sha256"])
        if success:
            metrics = record["metrics"]
            row.update(
                qualified=metrics["id"]["rmse"] < 0.5 * metrics["id"]["zero"],
                peak_mib=record["peak_bytes"] / 2**20,
                **{
                    k: record[k]
                    for k in ("params", "train_s", "ms", "tok_s", "tokens", "clips", "last_loss")
                },
                **{s + "_" + k: v for s, d in metrics.items() for k, v in d.items()},
            )
        else:
            row["failure"] = record["error"].splitlines()[-1]
        table[task, arm][seed] = row
        rows.append(row)
    assert len(rows) == 1152 and len(table) == 144
    means, tests, holds, vs_refined = [], [], [], []
    for (task, arm), group in sorted(table.items()):
        assert len(group) == 8
        valid = [r for r in group.values() if r["fit"]]
        mean = dict(
            task=task,
            arm=arm,
            n=len(group),
            completed=len(valid),
            qualified=sum(r["qualified"] for r in valid),
            failed=len(group) - len(valid),
        )
        if valid:
            mean.update(
                uniform(
                    valid,
                    [
                        k
                        for k in valid[0]
                        if k not in ("task", "arm", "record", "seed", "qualified", "fit")
                    ],
                )
            )
            if len(valid) >= 2:
                mean["x8_sd"] = np.std([r["x8_rmse"] for r in valid], ddof=1)
        means.append(mean)
        vs_refined.append(
            dict(
                task=task,
                arm=arm,
                control="token_gru_fine",
                **paired(group, table[task, "token_gru"], True),
            )
        )
        if task.startswith("hold_"):
            holds.append(dict(task=task[5:], arm=arm, **paired(group, table[task[5:], arm])))
    for task in sorted({t for t, _ in table}):
        family = []
        for a, b in PAIRS:
            estimate = paired(table[task, a], table[task, b], b == "token_gru")
            assert "p" in estimate
            family.append(
                dict(
                    task=task,
                    exploratory=task.startswith("hold_"),
                    arm=a,
                    control=b + "_fine" if b == "token_gru" else b,
                    **estimate,
                )
            )
        holm(family)
        tests.extend(family)
    for suffix, data in (
        ("", rows),
        ("_means", means),
        ("_contrasts", tests),
        ("_holds", holds),
        ("_vs_refined", vs_refined),
    ):
        write_csv(OUT / f"structured{suffix}.csv", data)


if __name__ == "__main__":
    analyze()
