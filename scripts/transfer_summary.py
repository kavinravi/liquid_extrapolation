"""Verify the transfer panel and summarize detection, giving each fit equal weight."""

import csv
import json
from collections import defaultdict

import numpy as np

from challenge import CONDITIONS, stress
from scripts.action_analysis import roll, symbols
from scripts.compare import write_csv
from scripts.sweep_summary import OUT


def read(path):
    with (OUT / path).open() as f:
        return list(csv.DictReader(f))


def verify():
    rows = read("action_transfer/scores.csv")
    weights = {r["trial"]: r for r in read("action_weights/scores.csv")}
    hard = {r["key"]: r["equivalent"] == "True" for r in read("action_execution/fits.csv")}
    trials = read("action_sweep/report/trials.csv")
    pending = {(r["trial"], r["precision"], r["horizon"], r["condition"]): r for r in rows}
    assert len(pending) == len(rows) and len(trials) == 960 and len(hard) == len(weights) == 384
    groups = defaultdict(list)
    previous = None
    for t in trials:
        key = "/".join(t[k] for k in ("task", "seed", "model"))
        world = t["task"].split("_")[-1]
        trial = t["trial"]
        if previous != (world, t["seed"]):
            previous = world, t["seed"]
            bank = stress(world, int(t["seed"]))
        w = weights.get(trial)
        tags = [t["model"], "structured" if w else "general"]
        if t["id_ok"] == "True":
            tags += [s + "_id" for s in tags]
            if hard.get(key):
                tags += ["correct_id", world + "_correct_id"]
        assert (w is not None) == (key in hard)
        if w:
            a = 6 * np.array(json.loads(w["transitions"]))
            b = 8 * np.array(json.loads(w["decoder"]))
            power = {"linear": 1, "square": 2, "fourth": 4, "logit": 1}[t["model"]]
            checks = {}
            for k, (x, y) in bank.items():
                z = roll(a, b, *symbols(x.numpy()), power=power, logit=t["model"] == "logit")
                checks[k] = z.argmax(-1) != y.numpy()
        for horizon in ("short", "long"):
            parts = [k for k, (x, _) in bank.items() if (x.shape[1] <= 24) == (horizon == "short")]
            if not parts:
                continue
            for precision in ["32", "64"] if w else ["32"]:
                for i, cond in enumerate(CONDITIONS):
                    r = pending.pop((trial, precision, horizon, cond))
                    n = int(r["words"])
                    mistakes = int(r["mistakes"])
                    failed = int(r["failed_paths"])
                    assert key == r["key"] and r["id_ok"] == t["id_ok"]
                    assert n == sum(len(bank[k][0]) // 4 for k in parts)
                    assert int(r["tokens"]) == sum(bank[k][1].numel() // 4 for k in parts)
                    assert 0 <= mistakes <= failed <= n and failed <= int(r["errors"])
                    for label, count in (("terminal_bits", mistakes), ("path_bits", failed)):
                        packed = bytes.fromhex(r[label])
                        bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))
                        assert (
                            len(bits) == (n + 7) // 8 * 8 and bits[:n].sum() == bits.sum() == count
                        )
                        if precision == "64":
                            blocks = [checks[k][i::4] for k in parts]
                            actual = np.concatenate(
                                [a[:, -1] if label == "terminal_bits" else a.any(1) for a in blocks]
                            )
                            np.testing.assert_array_equal(bits[:n], actual)
                            assert int(r["errors"]) == sum(a.sum() for a in blocks)
                    assert int(r["terminal_bits"], 16) & ~int(r["path_bits"], 16) == 0
                    for tag in tags:
                        groups[(tag, horizon, precision, cond)].append((mistakes, failed, n))
    assert not pending
    return groups


def run():
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    rows = []
    for (tag, horizon, precision, cond), values in sorted(verify().items()):
        final, path, n = np.array(values).T
        rows.append(
            dict(
                cohort=tag,
                horizon=horizon,
                precision=precision,
                condition=cond,
                fits=len(n),
                words=int(n.sum()),
                detected=int((final > 0).sum()),
                path_detected=int((path > 0).sum()),
                mean_terminal_error=float(np.mean(final / n)),
                mean_path_error=float(np.mean(path / n)),
                mistakes=int(final.sum()),
            )
        )
    write_csv(OUT / "action_transfer/summary.csv", rows)
    print("Verified and summarized 960 fits including 384 binary64 recomputations")


if __name__ == "__main__":
    run()
