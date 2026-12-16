"""Verify the paired inputs of the short and longer fits directly in ML2 storage."""

import json
from itertools import product
from pathlib import Path
import sys

import torch

from budgets import PREFIX, STREAMS
from harness.plan import digest
from harness.storage import open_bank, read_manifest, read_record, require
from plants import DESIGNS
from study.run import file_hash

BUDGETS = {"stage": ("two_stage_both", 1920), "feedback": ("liquid", 2688)}
CONTROLS = ("swiglu", "gru")


def checked_models(run):
    if run.startswith("schedule_confirm_"):
        return CONTROLS + tuple(model for model, _ in BUDGETS.values())
    return CONTROLS


def check_batches(first, small, large, repeat):
    for x, a, b in zip(first, small, large, strict=True):
        n = len(x)
        require(
            len(a) > n
            and len(b) > len(a)
            and torch.equal(x, a[:n])
            and torch.equal(a, b[: len(a)]),
            "Mismatched training prefix",
        )
        if repeat:
            for i in range(n, len(b), n):
                require(
                    torch.equal(x[: len(b) - i], b[i : i + n]),
                    "Changed repeated training set",
                )
        else:
            require(not torch.equal(x, b[n : 2 * n]), "Missing extra examples")


def verify(root):
    stamps = {}

    def records(run, task, seed):
        src = root / run
        if run not in stamps:
            stamps[run] = dict(study=read_manifest(src)["identity"], trials=[])
        stamp = stamps[run]
        data = None
        for method in checked_models(run):
            key = f"{task}/{seed}/{method}"
            record = read_record(src / "trials" / key / "attempt-001/record.json")
            data = data or record["data"]
            require(
                record["key"] == key
                and record["status"] == "ok"
                and record["attempt"] == 1
                and record["study"] == stamp["study"]
                and record["data"] == data
                and record["trial"] == digest([stamp["study"], key, data]),
                "Unmatched trial",
            )
            stamp["trials"].append(record["trial"])
        info = data.pop("train")
        return data, open_bank(src, {"train": info})["train"]

    count = 0
    for design, seed in product(DESIGNS, range(71327, 71359)):
        original = "schedule_confirm_" + ("a" if seed < 71343 else "b")
        evaluation, first = records(original, "schedule_" + design, seed)
        require(len(first[0]) == PREFIX, "Changed training length")
        for stream in STREAMS:
            banks = []
            for tag, (_, steps) in BUDGETS.items():
                other, train = records(
                    "schedule_budget_" + tag, stream + "_" + design, seed
                )
                require(
                    other == evaluation and len(train[0]) == steps * 32,
                    "Changed evaluation or budget",
                )
                banks.append(train)
                count += 1
            check_batches(first, *banks, stream == "retrain")
    require(count == 1280, "Incomplete inputs")
    for stamp in stamps.values():
        stamp["trials"] = digest(sorted(stamp["trials"]))
    return dict(source=file_hash(Path(__file__)), checked=count, studies=stamps)


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), sort_keys=True))
