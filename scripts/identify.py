"""Identify a deterministic machine by matching suffixes of sparsely labeled inputs."""

import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

from research.evaluate import WORLDS, examples, machine
from scripts.action_analysis import symbols, trace
from scripts.compare import write_csv
from scripts.simplex_certificate import distinguish
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

SEEDS = (4813, 4831, 4861, 4877, 4903, 4931, 4951, 4973, 4993, 5011, 5023, 5051)
SIZES = tuple(384 * 2**i for i in range(7))


def hypothesis(n, rows, skip):
    obs = [{} for _ in range(n)]
    proof = set()
    for k, (state, s, label) in enumerate(rows):
        if skip is not None:
            s = s.replace(bytes([skip]), b"")
        value, first = obs[state].setdefault(s, (label, k))
        if value != label:
            return "reject", None, {first, k}
    table = []
    for a in range(3):
        if a == skip:
            table.append(list(range(n)))
            continue
        action = []
        for start in obs:
            parent = {s[1:]: v for s, v in start.items() if s and s[0] == a}
            options = []
            for j, child in enumerate(obs):
                for s in sorted(parent.keys() & child.keys()):
                    if parent[s][0] != child[s][0]:
                        proof.update((parent[s][1], child[s][1]))
                        break
                else:
                    options.append(j)
                    if len(options) == 2:
                        return "open", None, proof
            if not options:
                return "reject", None, proof
            action.append(options[0])
        table.append(action)
    colors = [None] * n
    for i, (state, s, label) in enumerate(rows):
        for a in s:
            state = table[a][state]
        if colors[state] is None:
            colors[state] = label
            proof.add(i)
        elif colors[state] != label:
            return "reject", None, proof | {i}
    if None in colors:
        return "open", None, proof
    return "unique", (table, colors), proof


def identify(n, rows, identity):
    outcomes = [hypothesis(n, rows, i) for i in (range(3) if identity else (None,))]
    candidates = [v for status, v, _ in outcomes if status == "unique"]
    proof = sorted(set().union(*(s for _, _, s in outcomes)))
    if any(status == "open" for status, _, _ in outcomes) or any(
        v != candidates[0] for v in candidates
    ):
        return "open", None, proof
    if not candidates:
        return "reject", None, proof
    return "unique", candidates[0], proof


def observed(x, y):
    start, word = symbols(x)
    if not ((y >= 0).sum(1) == 1).all():
        raise ValueError("Require exactly one label per row")
    stop = y.argmax(1)
    label = y[np.arange(len(y)), stop]
    return [v.astype(np.uint8) for v in (start, word, stop, label)]


def check_subset(path):
    obj = json.loads(path.read_text())
    rows = [(state, bytes(s), color) for _, state, s, color in obj["rows"]]
    status, found, _ = identify(obj["states"], rows, True)
    if status != "unique" or list(found) != obj["recovered"]:
        raise ValueError("Subset did not identify the claimed machine")
    return len(rows)


def run(out):
    configure()
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    log = []
    proofs = {}
    for world in WORLDS:
        true, c = machine(world)
        true = true.numpy()
        alt = true.copy()
        alt[0] = true[1].argsort()
        n = len(c)
        if (alt == np.arange(n)).all(axis=1).any():
            raise ValueError("Control still contains identity")
        for seed in SEEDS:
            for scheme in ("mixed", "uniform", "tail"):
                x, y = examples(world, scheme, max(SIZES), seed)
                start, word, stop, label = observed(x.numpy(), y.numpy())
                del x, y
                other = c.numpy()[trace(alt, start, word)[np.arange(len(word)), stop]]
                key = f"{world}-{seed}-{scheme}"
                np.savez_compressed(
                    raw / (key + ".npz"),
                    start=start,
                    word=word,
                    stop=stop,
                    label=label,
                    control=other,
                )
                for control, reference, values in ((False, true, label), (True, alt, other)):
                    data = [
                        (int(i), s[:t].tobytes(), int(v))
                        for i, s, t, v in zip(start, word, stop, values, strict=True)
                    ]
                    for size in SIZES:
                        for assisted in (False, True):
                            status, fit, ids = identify(n, data[:size], assisted)
                            exact = equiv = False
                            if fit:
                                law = reference.tolist(), c.tolist()
                                exact = fit == law
                                equiv = distinguish(fit, law) is None
                                proofs[f"{key}/{control}/{size}/{assisted}"] = fit
                            log.append(
                                dict(
                                    world=world,
                                    seed=seed,
                                    scheme=scheme,
                                    control=control,
                                    size=size,
                                    assisted=assisted,
                                    status=status,
                                    exact=exact,
                                    equivalent=equiv,
                                )
                            )
                            if (
                                fit
                                and scheme == "tail"
                                and seed == SEEDS[0]
                                and world == "echo8"
                                and size == max(SIZES)
                                and assisted
                                and not control
                            ):
                                rows = [[k, data[k][0], list(data[k][1]), data[k][2]] for k in ids]
                                write_json(
                                    out / "subset.json",
                                    dict(states=n, key=key, rows=rows, recovered=fit),
                                )
                                print(
                                    check_subset(out / "subset.json"),
                                    "rows in training certificate",
                                    flush=True,
                                )
            print(world, seed, flush=True)
    write_csv(out / "draws.csv", log)
    write_json(raw / "tables.json", proofs)
    groups = defaultdict(list)
    for r in log:
        groups[r["world"], r["scheme"], r["control"], r["size"], r["assisted"]].append(r)
    summary = []
    for (world, scheme, control, size, assisted), vals in groups.items():
        counts = Counter(r["status"] for r in vals)
        exact = sum(r["exact"] for r in vals)
        equiv = sum(r["equivalent"] for r in vals)
        if len(vals) != len(SEEDS) or (not (assisted and control) and counts["unique"] != exact):
            raise ValueError("Missing draw or invalid identification")
        summary.append(
            dict(
                world=world,
                scheme=scheme,
                control=control,
                size=size,
                assisted=assisted,
                exact=exact,
                equivalent=equiv,
                false=counts["unique"] - equiv,
                open=counts["open"],
                reject=counts["reject"],
            )
        )
    write_csv(out / "summary.csv", summary)
    files = {str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()}
    names = (
        "scripts/identify.py",
        "notes/identification.md",
        "research/evaluate.py",
        "scripts/action_analysis.py",
        "scripts/simplex_certificate.py",
        "supplement/transfer.py",
    )
    write_json(
        out / "manifest.json", dict(files=files, sources={n: file_hash(ROOT / n) for n in names})
    )


if __name__ == "__main__":
    run(Path("results/local/identification"))
