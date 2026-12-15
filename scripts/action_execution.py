"""Cross-check rule extraction, bounded searches and certified interventions in the action panel."""

import csv
import json
from itertools import product

import numpy as np
import torch

from research.evaluate import examples, machine, stream
from scripts.action_analysis import passive, softmax
from scripts.byte_certificate import choose, quantize
from scripts.compare import write_csv
from scripts.erasure_rank import verify
from scripts.simplex_certificate import certify, distinguish
from scripts.soft_witness import real_gap
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

FOLDER = OUT / "action_execution"


def check_gap(w, b, power, table, colors, seq):
    z = seq[0]
    for a in seq[1:]:
        z = table[a][z]
    correct = colors[z]
    bound = real_gap(w, b, 6, power, seq, correct, 1 - correct)
    return dict(
        sequence=seq, correct=correct, lower=str(bound), proved=bound is not None and bound > 0
    )


def search(w, b, table, colors, proof=None):
    """Find a concrete linear-policy error, using binary64 only to select the word."""
    n = len(colors)
    p = softmax(6 * np.array(w))
    d = 8 * np.diff(np.array(b), axis=1)[:, 0]
    if proof is None:
        scores = d
        for t in range(4096):
            gap = scores * (1 - 2 * np.array(colors))
            if gap.max() > 1e-10:
                seq = [int(gap.argmax())] + [0] * t
                return check_gap(w, b, 1, table, colors, seq)
            scores = p[0] @ scores
        return None
    words = [v + u for v, u in product(proof["prefixes"], proof["suffixes"])]
    scores, signs = [], []
    for word in words:
        states = np.arange(n)
        y = d
        for a in word:
            states = np.asarray(table[a])[states]
        for a in reversed(word):
            y = p[a] @ y
        signs.append(1 - 2 * np.array(colors)[states])
        scores.append(y)
    scores, signs = np.stack(scores, 1), np.stack(signs, 1)
    best = None
    for t in [0, *(2**i for i in range(13))]:
        gap = (np.linalg.matrix_power(p[0], t) @ scores) * signs
        starts, indices = np.nonzero(gap > 1e-10)
        if len(starts):
            j = min(range(len(starts)), key=lambda i: len(words[indices[i]]))
            seq = [int(starts[j])] + [0] * t + words[indices[j]]
            if best is None or len(seq) < len(best):
                best = seq
    return None if best is None else check_gap(w, b, 1, table, colors, best)


def references(config, proofs):
    out = []
    steps = config["training"]["batch_size"] * config["training"]["steps"]
    for task in config["tasks"]:
        if "_mixed_" not in task:
            continue
        world = task.split("_probe_")[1]
        table, colors = (a.tolist() for a in machine(world))
        for seed in config["seeds"]:
            staged = examples(world, "staged", steps, seed)
            mixed = examples(world, "mixed", steps, seed)
            g = torch.Generator().manual_seed(stream(world, seed) + 2)
            torch.rand(steps, generator=g)  # The labeled positions are drawn before the permutation.
            order = torch.randperm(steps, generator=g)
            assert all(torch.equal(x[order], y) for x, y in zip(staged, mixed, strict=True))
            ref = passive(*(x.numpy() for x in staged))
            for kind in ("mixed", "staged"):
                key = task.replace("mixed", kind) + "/" + str(seed)
                saved = proofs["inference"][key]
                assert all(saved[k] == v for k, v in ref.items())
                agrees = (
                    ref["table"] is not None
                    and distinguish((ref["table"], ref["colors"]), (table, colors)) is None
                )
                assert not agrees or saved["word"] is None
                out.append(
                    dict(
                        pair=key,
                        observations=ref["observations"],
                        identified=ref["identified"],
                        same=agrees,
                    )
                )
    return out


def rows(file):
    with file.open() as f:
        for row in csv.DictReader(f):
            yield "/".join(row[k] for k in ("task", "seed", "model")), row


def assess(row, law, model, proof):
    table, colors = (v.tolist() for v in machine(law))
    w, b, failure = (json.loads(row[k]) for k in ("transitions", "decoder", "failure"))
    test = certify(w, b, 6)
    rule = test["table"], test["colors"]
    power = dict(linear=1, square=2, fourth=4, logit=None)[model]
    word = distinguish(rule, (table, colors))
    result = dict(
        equivalent=word is None,
        power=test["power"],
        trained=word is None
        and power is not None
        and test["power"] is not None
        and power >= test["power"],
        saved_error=failure is not None,
    )
    counter = {}
    if power and failure:
        t, part, i, seq, label, rival = failure
        assert t == len(seq) - 1 and rival == 1 - label
        counter["saved"] = check_gap(w, b, power, table, colors, seq)
        assert counter["saved"]["correct"] == label
    if model == "linear":
        counter["wait"] = search(w, b, table, colors)
        if law == "erase12":
            counter["rank"] = search(w, b, table, colors, proof)
    for tag in ("saved", "wait", "rank"):
        found = counter.get(tag)
        result[tag + "_proof"] = bool(found and found["proved"])
        if found:
            result[tag + "_length"] = len(found["sequence"])
        assert not (result["trained"] and result[tag + "_proof"])
    if word is None:
        d, q, decoder = quantize(dict(weights=w, decoder=b, scale=6), 8)
        byte = choose(d, q, decoder, *rule)
        result.update(byte_power=byte["power"], byte_margin=byte["margin"])
    return result, counter, test, word


def run():
    FOLDER.mkdir(exist_ok=True)
    inputs = (
        "action_sweep/report/study.json",
        "action_sweep/report/trials.csv",
        "action-exec/proofs.json",
        "action_weights/scores.csv",
        "erasure.json",
    )
    study = json.loads((OUT / inputs[0]).read_text())
    trials = dict(rows(OUT / inputs[1]))
    proofs = json.loads((OUT / inputs[2]).read_text())
    assert study["identity"] == proofs["study_id"]
    proof = json.loads((OUT / inputs[4]).read_text())
    verify(*(a.tolist() for a in machine("erase12")), proof)
    refs = references(study["config"], proofs)
    results, errors = [], {}
    previous = None
    for k, row in rows(OUT / inputs[3]):
        task = row["task"]
        if task != previous:
            print(task, flush=True)
            previous = task
        fit = proofs["fits"][k]
        trial = trials[k]
        assert row["trial"] == fit["trial"] == trial["trial"] and row["weights"] == fit["weights"]
        assert fit["id_ok"] == (trial["id_ok"] == "True")
        outcome, errs, test, word = assess(row, task.split("_probe_")[1], row["model"], proof)
        assert (
            all(fit[key] == v for key, v in json.loads(json.dumps(test)).items())
            and fit["word"] == word
        )
        results.append(
            dict(
                key=k,
                task=task,
                seed=row["seed"],
                model=row["model"],
                id_ok=fit["id_ok"],
                **outcome,
            )
        )
        errors[k] = errs
    assert len(results) == len(errors) == 384 and set(errors) == proofs["fits"].keys()
    assert len(refs) == 96
    write_csv(FOLDER / "fits.csv", results)
    write_csv(FOLDER / "references.csv", refs)
    write_json(FOLDER / "witnesses.json", errors)
    scripts = (
        "scripts/action_execution.py",
        "scripts/action_analysis.py",
        "scripts/byte_certificate.py",
        "scripts/simplex_certificate.py",
        "scripts/soft_witness.py",
        "scripts/erasure_rank.py",
        "research/evaluate.py",
        "notes/action_execution.md",
    )
    sources = [ROOT / f for f in scripts] + [OUT / f for f in inputs]
    write_json(
        FOLDER / "manifest.json",
        dict(
            study=study["identity"],
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={
                k: file_hash(FOLDER / k) for k in ("fits.csv", "references.csv", "witnesses.json")
            },
        ),
    )


if __name__ == "__main__":
    run()
