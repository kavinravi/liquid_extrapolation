"""Extract and certify concrete clean-word failures of fitted power recurrences."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from harness.storage import audit
from research.evaluate import install, machine
from scripts.simplex_certificate import S, ceil, certify, distinguish, enclosed
from study.run import file_hash


def real_gap(weights, decoder, scale, power, sequence, correct, rival):
    """Lower bound on rival minus correct logit, invariant to common state rescaling."""
    if power not in (1, 2, 4) or correct == rival:
        raise ValueError("Expected a fitted power and distinct labels")
    n = len(decoder)
    rows = [[enclosed(r, scale) for r in a] for a in weights]
    lo = hi = [S * int(i == sequence[0]) for i in range(n)]
    for a in sequence[1:]:
        cols = list(zip(*rows[a], strict=True))
        left = [sum(v * r[0] for v, r in zip(lo, c, strict=True)) ** power for c in cols]
        right = [sum(v * r[1] for v, r in zip(hi, c, strict=True)) ** power for c in cols]
        # The next homogeneous map and the decoder are invariant in class to this common scale.
        d = max(right)
        lo = [S * v // d for v in left]
        hi = [ceil(S * v, d) for v in right]
    coeff = [8 * (Fraction(float(row[rival])) - Fraction(float(row[correct]))) for row in decoder]
    lower = sum(v * (low if v >= 0 else high) for v, low, high in zip(coeff, lo, hi, strict=True))
    if lower <= 0 and not sum(lo):
        return None
    return lower / (sum(hi) if lower >= 0 else sum(lo))


def verify(item):
    weights, decoder, scale = item["weights"], item["decoder"], item["scale"]
    sequence = item["sequence"]
    table, colors = item["target"]
    if (
        not sequence
        or not 0 <= sequence[0] < len(colors)
        or any(a not in range(len(table)) for a in sequence[1:])
        or item["rival"] not in range(len(decoder[0]))
        or item["selected"] is None
    ):
        raise ValueError("Illegal start, action, output or missing correction")
    state = sequence[0]
    for a in sequence[1:]:
        state = table[a][state]
    if colors[state] != item["correct"]:
        raise ValueError("Incorrect reference label")
    out = certify(weights, decoder, scale)
    if (
        out["power"] != item["selected"]
        or distinguish((out["table"], out["colors"]), (table, colors)) is not None
    ):
        raise ValueError("Invalid correction")
    gap = real_gap(
        weights, decoder, scale, item["trained"], sequence, item["correct"], item["rival"]
    )
    if gap is None or gap <= 0 or str(gap) != item["lower"]:
        raise ValueError("Unproven counterexample")
    return float(gap)


def extract(root):
    install()
    meta, records = audit(root)
    fits = {}
    for row in records:
        task, _, model = row["key"].split("/")
        spec = meta["config"]["models"][model]
        params = spec.get("kwargs", {})
        if (
            spec.get("factory") != "research.policies:Simplex"
            or params.get("logits")
            or row["status"] != "ok"
        ):
            continue
        trained = params.get("power", 1)
        scale = params.get("scale", 6)
        folder = root / "trials" / row["key"] / f"attempt-{row['attempt']:03d}"
        raw = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        weights, decoder = raw["transitions"].tolist(), raw["decoder"].tolist()
        test = certify(weights, decoder, scale)
        law = meta["tasks"][task]["world"]
        target = [v.tolist() for v in machine(law)]
        if not test["power"] or distinguish((test["table"], test["colors"]), target) is not None:
            continue
        failures = []
        with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
            for split in saved.files:
                pred = saved[split].argmax(-1)
                path = root / "data" / (row["data"][split]["key"] + ".npz")
                with np.load(path, allow_pickle=False) as data:
                    x, y = data["x"], data["y"]
                times = np.flatnonzero((pred != y).any(0))
                if len(times):
                    t = int(times[0])
                    i = int(np.flatnonzero(pred[:, t] != y[:, t])[0])
                    word = [int(x[i, 0, :-4].argmax()), *x[i, 1 : t + 1, -4:-1].argmax(-1).tolist()]
                    failures.append((t, split, i, word, int(y[i, t]), int(pred[i, t])))
        if not failures:
            continue
        _, split, i, word, correct, rival = min(failures)
        lower = real_gap(weights, decoder, scale, trained, word, correct, rival)
        item = dict(
            trial=row["trial"],
            source=row["files"]["weights.pt"],
            world=law,
            split=split,
            row=i,
            sequence=word,
            correct=correct,
            rival=rival,
            lower=str(lower),
            selected=test["power"],
            trained=trained,
            scale=scale,
            weights=weights,
            decoder=decoder,
            target=target,
        )
        if lower is None or lower <= 0:
            print(row["key"], "inconclusive", flush=True)
            continue
        print(row["key"], len(word), verify(item))
        fits[row["key"]] = item
    return dict(
        study=meta["identity"],
        files={
            f: file_hash(Path(f))
            for f in ("scripts/soft_witness.py", "scripts/simplex_certificate.py")
        },
        fits=fits,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--from-study", type=Path)
    args = parser.parse_args()
    if args.from_study:
        result = extract(args.from_study)
        with args.file.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        results = json.loads(args.file.read_text())
        if not results["fits"]:
            raise ValueError("No witnessed cases")
        for name, item in results["fits"].items():
            if item["target"] != [v.tolist() for v in machine(item["world"])]:
                raise ValueError("Wrong target law")
            print(name, len(item["sequence"]), verify(item))
