"""Check frozen short panels and long trajectories on the original checkpoints."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from harness import TASKS
from harness.evaluation import predict
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from research.evaluate import WORLDS, install, machine
from research.policies import Simplex
from scripts.action_analysis import scores
from scripts.compare import write_csv
from scripts.simplex_certificate import distinguish
from src.pilot import ROOT
from study.run import configure, file_hash, write_json
from supplement.transfer import encode

PANEL = "results/sweeps/chosen_words/scores.csv"
NAMES = ("chosen", "ordinary", "rare", "permuted", "relocated", "wait")


def panels(world):
    with (ROOT / PANEL).open() as f:
        rows = [r for r in csv.DictReader(f) if r["world"] == world]
    require([int(r["rank"]) for r in rows] == list(range(1, 9)), "Missing chosen word")
    table, colors = machine(world)
    rng = np.random.default_rng([1_966_601, list(WORLDS).index(world)])
    selected = np.array([json.loads(r["word"]) for r in rows])
    require(selected.shape == (8, 24), "Expected eight training-length words")
    start, op = selected[:, 0], selected[:, 1:]
    require(
        ((0 <= op) & (op < 3)).all() and ((0 <= start) & (start < len(colors))).all(),
        "Unknown command or initial marker",
    )

    def pack(markers, commands):
        x, state = encode(table, torch.from_numpy(markers), torch.from_numpy(commands))
        return x, colors[state]

    ordinary = (rng.integers(5, size=op.shape) + 1) // 2
    rare = rng.choice(3, size=op.shape, p=[0.9, 0.05, 0.05])
    shuffle = np.stack([rng.permutation(r) for r in op])
    moved = np.zeros_like(op)
    for j, word in enumerate(op):
        active = word[word != 0]
        moved[j, np.sort(rng.choice(23, len(active), replace=False))] = active
    short = pack(
        np.tile(start, len(NAMES)),
        np.concatenate([op, ordinary, rare, shuffle, moved, np.zeros_like(op)]),
    )
    targets = short[1][:, -1].reshape(len(NAMES), 8)
    require(
        targets[0].tolist() == [int(r["answer"]) for r in rows]
        and torch.equal(targets[0], targets[4]),
        "Changed answers",
    )
    shape = (len(colors), 2047)
    long = pack(
        np.tile(np.arange(len(colors)), 2),
        np.concatenate(
            [
                (rng.integers(5, size=shape) + 1) // 2,
                rng.choice(3, size=shape, p=[0.98, 0.01, 0.01]),
            ]
        ),
    )
    return dict(short=short, long=long)


def run(root, out):
    configure()
    install()
    meta, records = audit(root)
    cfg = meta["config"]
    require(all(r["status"] == "ok" for r in records), "Incomplete sweep")
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw").mkdir()
    answers, parameters, files, banks = [], [], {}, {}

    def save(name, **arrays):
        f = out / "raw" / (name + ".npz")
        with f.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        files[str(f.relative_to(out))] = file_hash(f)

    previous = None
    for r in records:
        key = r["key"]
        task, s, arm = key.split("/")
        world = TASKS[task].world
        if world not in banks:
            banks[world] = panels(world)
            save(
                world,
                **{
                    k + tag: t.numpy()
                    for k, pair in banks[world].items()
                    for tag, t in zip(("_x", "_y"), pair, strict=True)
                },
            )
        if previous != (task, s):
            previous = task, s
            print(task, s, flush=True)
            data = open_bank(root, {k: r["data"][k] for k in ("train", "id")})
            bank = {"id": data["id"]} | banks[world]
            x, y = data["train"]
            selected = bank["short"][0][:8, :, :-1].argmax(-1)
            train = x[:, :, :-1].argmax(-1)
            hits = (train[:, None, :] == selected[None, :, :]).all(-1).any(-1)
            overlap = int(hits.sum())
            labeled = int((hits & (y[:, -1] != -100)).sum())
        model = initialize(TASKS[task], cfg["models"][arm], cfg["training"]["width"], int(s), "cpu")
        path = root / "trials" / key / f"attempt-{r['attempt']:03}"
        model.load_state_dict(
            torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        )
        raw = predict(model, TASKS[task], bank, "cpu", 64)
        require(all(np.isfinite(z).all() for z in raw.values()), "Nonfinite predictions")
        save(r["trial"], **raw)
        with np.load(path / "predictions.npz", allow_pickle=False) as f:
            saved = f["id"]
        flips = int((raw["id"].argmax(-1) != saved.argmax(-1)).sum())
        fields = dict(
            key=key,
            trial=r["trial"],
            id_ok=r["id_ok"],
            cpu_id_flips=flips,
            cpu_id_max=float(np.abs(saved - raw["id"]).max()),
            train_overlap=overlap,
            labeled=labeled,
        )
        if isinstance(model, Simplex):
            table = model.transitions.detach().numpy()
            decoder = model.decoder.detach().numpy()
            decoded = (table.argmax(-1).tolist(), decoder.argmax(-1).tolist())
            example = distinguish(decoded, tuple(z.tolist() for z in machine(world)))
            fields.update(equivalent=example is None)
            parameters.append(
                dict(
                    key=key,
                    trial=r["trial"],
                    weights=r["files"]["weights.pt"],
                    transitions=json.dumps(table.tolist()),
                    decoder=json.dumps(decoder.tolist()),
                    mistake=json.dumps(example),
                )
            )
        answers.append(dict(**fields, split="id", **scores(saved, bank["id"][1].numpy())))
        for k, names in [("short", NAMES), ("long", ("ordinary2048", "rare2048"))]:
            for name, z, y in zip(
                names,
                np.split(raw[k], len(names)),
                np.split(bank[k][1].numpy(), len(names)),
                strict=True,
            ):
                answers.append(
                    dict(
                        **fields,
                        split=name,
                        final_bits=np.packbits(z[:, -1].argmax(-1) != y[:, -1]).tobytes().hex(),
                        **scores(z, y),
                    )
                )
    for name, rows in (("scores.csv", answers), ("parameters.csv", parameters)):
        write_csv(out / name, rows)
        files[name] = file_hash(out / name)
    src = [
        PANEL,
        "research/evaluate.py",
        "scripts/vote_scores.py",
        "scripts/action_analysis.py",
        "scripts/simplex_certificate.py",
    ]
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            files=files,
            sources={k: file_hash(ROOT / k) for k in src},
            torch=torch.__version__,
            numpy=np.__version__,
        ),
    )
    print(len(records), "checkpoints", len(answers), "scores", len(parameters), "structured")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
