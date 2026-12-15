"""Compare fitted dynamics, weight-only corrections and a supervised transition table."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from harness.storage import audit, open_bank
from research.evaluate import install, machine
from scripts.simplex_certificate import certify, distinguish
from study.run import file_hash


def symbols(x):
    n = x.shape[-1] - 4
    return x[:, 0, :n].argmax(-1), x[:, 1:, n:-1].argmax(-1)


def trace(table, start, word):
    state = np.empty((len(start), word.shape[1] + 1), dtype=np.int32)
    state[:, 0] = start
    for t, a in enumerate(word.T):
        state[:, t + 1] = table[a, state[:, t]]
    return state


def passive(x, y):
    """Identify transitions from overlapping labeled continuations. Abstain on ambiguity."""
    start, word = symbols(x)
    n = x.shape[-1] - 4
    observed = {}
    for i, t in zip(*np.nonzero(y[:, :4] >= 0), strict=True):
        key = (int(start[i]), *word[i, :t].tolist())
        label = int(y[i, t])
        if observed.setdefault(key, label) != label:
            raise ValueError("Conflicting training labels")
    colors = [observed.get((i,)) for i in range(n)]
    suffixes = [s for d in range(3) for s in product(range(3), repeat=d)]

    def compatible(i, a, j):
        for s in suffixes:
            parent, child = observed.get((i, a, *s)), observed.get((j, *s))
            if parent is not None and child is not None and parent != child:
                return False
        return True

    candidates = [
        [[j for j in range(n) if compatible(i, a, j)] for i in range(n)] for a in range(3)
    ]
    found = sum(len(c) == 1 for row in candidates for c in row)
    result = dict(
        observations=len(observed),
        identified=found,
        colors=colors,
        candidates=candidates,
        table=None,
    )
    if found == 3 * n and None not in colors:
        table = [[c[0] for c in row] for row in candidates]
        pred = np.array(colors)[trace(np.array(table), start, word)]
        if np.any((y >= 0) & (pred != y)):
            raise ValueError("Inferred transducer contradicts later training observations")
        result["table"] = table
    return result


def probes(n, seed):
    """Same three long words per start for every model, independent of fitting."""
    rng = np.random.default_rng(seed)
    starts = np.arange(n)
    active = rng.choice(3, (n, 4095), p=[0.2, 0.4, 0.4])
    rare = rng.choice(3, (n, 4095), p=[0.98, 0.01, 0.01])
    wait = np.zeros_like(active)
    wait[:, ::178] = active[:, : len(wait[0, ::178])]
    return {"active4096": (starts, active), "rare4096": (starts, rare), "space4096": (starts, wait)}


def softmax(z):
    p = np.exp(z - z.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def roll(w, decoder, start, word, power=1, logit=False):
    """Recompute in float64, using a common rescaling before high powers."""
    p = w if logit else softmax(w)
    h = np.eye(len(decoder))[start]
    z = np.empty((len(start), word.shape[1] + 1, decoder.shape[-1]), dtype=np.float64)
    z[:, 0] = h @ decoder
    for t, a in enumerate(word.T):
        h = (h[:, None] @ p[a]).squeeze(1)
        if logit:
            h = softmax(h)
        elif power > 1:
            h = (h / h.max(-1, keepdims=True)) ** power
            h /= h.sum(-1, keepdims=True)
        z[:, t + 1] = h @ decoder
    if not np.isfinite(z).all():
        raise ArithmeticError("Nonfinite output")
    return z


def scores(logits, y):
    ok = logits.argmax(-1) == y
    missed = np.flatnonzero(~ok.all(0))
    return dict(
        rows=len(y),
        tokens=y.size,
        final=float(ok[:, -1].mean()),
        all=float(ok.mean()),
        exact=float(ok.all(1).mean()),
        errors=int((~ok).sum()),
        first=int(missed[0] + 1) if len(missed) else None,
    )


def compare(result, truth):
    table, colors = result["table"], result["colors"]
    if table is not None:
        result.update(
            word=distinguish((table, colors), truth),
            transition_errors=int(np.sum(np.array(table) != truth[0])),
            color_errors=int(np.sum(np.array(colors) != truth[1])),
        )


def interventions(weights, spec):
    # No data or targets are arguments to the correction rule.
    params = spec.get("kwargs", {})
    scale = params.get("scale", 6.0)
    logit = params.get("logits", False)
    trained = params.get("power", 1)
    raw = weights["transitions"].double().numpy()
    decoder = weights["decoder"].double().numpy()
    proof = certify(raw, decoder, scale)
    q = proof["power"]
    proof.update(
        trained_power=None if logit else trained,
        trained_certified=bool(q and not logit and trained >= q),
    )
    variants = {
        "fit64": (trained, logit, 1),
        "linear": (1, False, 1),
        "power16": (16, False, 1),
        "temperature16": (1, False, 16),
    }
    if q:
        variants["certified"] = (q, False, 1)
    return raw * scale, decoder * 8, proof, variants


def run(root, out, seed):
    install()
    meta, records = audit(root)
    if any(r["status"] != "ok" for r in records):
        raise ValueError("Analyze only a complete sweep")
    out.mkdir(parents=True, exist_ok=False)
    raw = out / "raw"
    raw.mkdir()
    fits, reference, measured, hashes = {}, {}, [], {}
    last = None
    for r in records:
        task, s, model = r["key"].split("/")
        pair = f"{task}/{s}"
        spec = meta["config"]["models"][model]
        if pair != last:
            last = pair
            bank = open_bank(root, r["data"])
            inferred = passive(*(t.numpy() for t in bank["train"]))
            reference[pair] = inferred
            law = meta["tasks"][task]["world"]
            table, colors = (m.numpy() for m in machine(law))
            compare(inferred, (table, colors))
            cases = {k: symbols(x.numpy()) for k, (x, _) in bank.items() if k != "train"}
            cases.update(probes(len(colors), seed))
            labels = {}
            data = {}
            for split, (start, word) in cases.items():
                labels[split] = colors[trace(table, start, word)]
                if split in bank:
                    np.testing.assert_array_equal(labels[split], bank[split][1].numpy())
                data.update(
                    {split + "_start": start, split + "_ops": word, split + "_y": labels[split]}
                )
            path = raw / f"{task}-{s}-data.npz"
            np.savez_compressed(path, **data)
            hashes[path.name] = file_hash(path)
        if spec.get("factory") != "research.policies:Simplex":
            continue
        folder = root / "trials" / r["key"] / f"attempt-{r['attempt']:03d}"
        weights = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        w, decoder, proof, variants = interventions(weights, spec)
        compare(proof, (table, colors))
        proof.update(weights=r["files"]["weights.pt"], id_ok=r["id_ok"], trial=r["trial"])
        fits[r["key"]] = proof
        data = {}
        learned = np.asarray(proof["table"])
        with np.load(folder / "predictions.npz", allow_pickle=False) as original:
            for split, (start, word) in cases.items():
                y = labels[split]
                hard = decoder[trace(learned, start, word)]

                def record(name, z, **extra):
                    data[split + "_" + name] = z
                    measured.append(
                        dict(
                            task=task,
                            seed=s,
                            model=model,
                            policy=name,
                            split=split,
                            **scores(z, y),
                            **extra,
                        )
                    )

                record("hard", hard)
                for policy, (q, logit, mult) in variants.items():
                    z = roll(w * mult, decoder, start, word, q, logit)
                    if policy == "certified":
                        np.testing.assert_array_equal(z.argmax(-1), hard.argmax(-1))
                    check = {}
                    if policy == "fit64" and split in original:
                        ref = original[split]
                        check = dict(
                            original_flips=int((ref.argmax(-1) != z.argmax(-1)).sum()),
                            max_abs=float(np.abs(ref - z).max()),
                        )
                    record(policy, z, **check)
        path = raw / f"{task}-{s}-{model}.npz"
        np.savez_compressed(path, **data)
        hashes[path.name] = file_hash(path)
        print(r["key"], "word", proof["word"], "power", proof["power"], flush=True)
    with (out / "scores.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=[*measured[0], "original_flips", "max_abs"])
        writer.writeheader()
        writer.writerows(measured)
    sources = {
        p: file_hash(Path(p))
        for p in (
            "scripts/action_analysis.py",
            "scripts/simplex_certificate.py",
            "research/evaluate.py",
        )
    }
    record = dict(
        study_id=meta["identity"],
        probe_seed=seed,
        sources=sources,
        raw=hashes,
        scores=file_hash(out / "scores.csv"),
        inference=reference,
        fits=fits,
    )
    (out / "proofs.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=961137)
    run(**vars(parser.parse_args()))
