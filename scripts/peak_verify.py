"""Replay peak proof certificates from the compact integer envelope tables."""

import argparse
from fractions import Fraction as F
from itertools import product
import csv
import json
import math
import re

import numpy as np

from harness.plan import digest
from harness.storage import require
from latching.data import TESTS
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.peak_export import ARMS, VARIANTS, NAME, sources
from scripts.peak_reach import uniform, finite
from scripts.stick_mechanism import means
from scripts.sweep_summary import OUT
from study.run import file_hash

BASE = OUT / NAME


def evidence(record):
    dest = BASE / "enclosures"
    if record:
        src = OUT / "private" / (NAME + "_export") / NAME
        for ext in (".json", ".npy"):
            file = dest.with_suffix(ext)
            if not file.exists():
                with file.open("xb") as f:
                    f.write(src.with_suffix(ext).read_bytes())
            require(
                file_hash(file) == file_hash(src.with_suffix(ext)),
                "Changed peak enclosures",
            )
    meta = json.loads((BASE / "plan.json").read_text())
    key = meta.pop("identity")
    info = json.loads(dest.with_suffix(".json").read_text())
    file = dest.with_suffix(".npy")
    require(
        digest(meta) == key == info["study"]
        and digest(info["rows"]) == info["keys"]
        and file_hash(file) == info["file"]
        and info["code"] == sources(),
        "Unverified evidence",
    )
    cfg = meta["config"]
    expected = len(cfg["tasks"]) * len(cfg["seeds"])
    values = np.load(file, allow_pickle=False)
    require(
        values.dtype == np.int64
        and values.shape == (expected * len(ARMS), 2, 9, 79)
        and len(info["rows"]) == len(values)
        and len(info["seconds"]) == expected
        and min(info["seconds"]) > 0,
        "Unexpected number of panels",
    )
    return cfg, zip(info["rows"], values, strict=True)


def check(scores, reported, drift):
    require(0 <= drift < 2e-4, "Excess drift")
    for k, v in scores.items():
        field = k + "_robust" if k in TESTS else k
        require(
            abs(float(reported[field]) - v) <= drift + 1e-9, "Replay drift inconsistent"
        )


def certify(panel, n, passed, scores):
    result = {}
    for i, (k, (d, _, _)) in enumerate(TESTS.items()):
        size = 3 + 4 * (2 * d + 3)
        require(not panel[i, :, size:].any(), "Unrecognized panel fields")
        result[k] = finite(panel[i, :, :size], n, k)
        require(scores[k] <= float(result[k]) + 1e-10, "Endpoint above certified bound")
    result.update(uniform(panel[1], n))
    require(result["eight"] <= result["grid_robust"], "Incompatible reachability sets")
    out = {}
    for k, v in result.items():
        d = TESTS[k][0] if k in TESTS else TESTS["eight"][0]
        # Decisions use the exact rational result, independent of display rounding.
        out[k + "_upper"] = math.ceil(v * 10**12) / 10**12
        out[k + "_pass"] = int(
            passed and n <= d and v + F(1, 10**5) < F(1, 2 * (d + 1))
        )
    return out


def analyze(record):
    cfg, panels = evidence(record)
    trials = {f"{t}/{s}/{m}": r for (t, m, s), r in rows(BASE / "report/trials.csv")}
    with (BASE / "fits.csv").open() as fp:
        fits = {f"{r['task']}/{r['seed']}/{r['model']}": r for r in csv.DictReader(fp)}
    proof = []
    ablate = []
    for task, seed, model in product(cfg["tasks"], cfg["seeds"], ARMS):
        item, panel = next(panels)
        key = f"{task}/{seed}/{model}"
        trial = trials[key]
        require(
            item["key"] == key and trial["trial"] == item["trial"], "Swapped enclosures"
        )
        spec = cfg["models"][model]["kwargs"]
        rule = spec["cell"]
        scores = item["scores"]
        choices = VARIANTS if rule == "adaptive" else (rule,)
        require(
            list(scores) == list(choices)
            and (
                bool(re.fullmatch("[0-9a-f]{64}", item["trace"] or ""))
                == (rule == "adaptive")
            ),
            "Invalid intervention keys",
        )
        for score in scores.values():
            require(
                set(score)
                == {
                    "id",
                    "twice",
                    "long",
                    "history",
                    "four",
                    "four_clean",
                    "eight",
                    "eight_clean",
                }
                and all(math.isfinite(v) and v >= 0 for v in score.values()),
                "Invalid score",
            )
        check(scores[rule], fits[key], item["drift"])
        passed = trial["id_ok"] == "True"
        tag = dict(task=task, model=model, seed=seed, passed=int(passed))
        proof.append(
            tag
            | dict(drift=item["drift"])
            | certify(panel, spec["d"], passed, scores[rule])
        )
        if rule == "adaptive":
            for alt, score in scores.items():
                ablate.append(
                    tag
                    | dict(rule=alt)
                    | score
                    | {k + "_delta": v - scores[rule][k] for k, v in score.items()}
                )
    for prefix, data, fields in [
        ("proof", proof, ("task", "model")),
        ("rule", ablate, ("task", "model", "rule")),
    ]:
        write_csv(BASE / (prefix + "_fits.csv"), data)
        write_csv(BASE / (prefix + "_means.csv"), means(data, fields))
    print(
        len(proof),
        "verifications",
        len(ablate),
        "rate evaluations",
        max(r["drift"] for r in proof),
        "maximum drift",
    )
    for k in proof[0]:
        if k.endswith("_pass"):
            print(k, sum(r[k] for r in proof))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    analyze(parser.parse_args().record)
