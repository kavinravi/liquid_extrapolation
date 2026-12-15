"""Evaluate reductions, phase estimates and label-only reference on the variable-order study."""

import json
from pathlib import Path

import numpy as np
import torch

from harness import build_model
from harness.storage import open_bank
from latent import predict
from orders import CASES, draw, installed
from scripts.balancing import balanced, error, project
from scripts.compare import write_csv
from scripts.latent_replay import load
from scripts.modal import from_words, regress_five, rollout, spectral
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

TICKS = np.r_[31:65, 144]
STUDY = "latent_orders"


def score(path, targets):
    values = {}
    for k, b in targets.items():
        a = path[k]
        if a.shape != b.shape:
            raise ValueError("Invalid response")
        e, zero = error(a.astype(float) - b), error(b)
        if not zero:
            raise ValueError("Empty reference norm")
        values[k] = dict(
            rmse=e,
            zero=zero,
            finite=e is not None,
            unusable=e is None or e > 10 * zero,
            capped=1.0 if e is None else min(1.0, e / zero),
        )
    return values


def block(task, seed, bank, paths, w):
    rank, noise = CASES[task]
    info = dict(task=task, seed=seed, order=rank, noise=noise)
    targets = {k: y.double().numpy() for k, (_, y) in bank.items() if k != "train"}
    inputs = {k: bank[k][0] for k in targets}
    rows, phases = [], []
    g, center = draw(rank, seed)
    save = dict(generator=g.numpy(), center=center.numpy())

    def add(name, pred, n=None, failure=""):
        values = score(pred, targets)
        for k, v in values.items():
            rows.append(
                dict(
                    **info,
                    model=name,
                    kept=n,
                    shift=k,
                    qualified=values["id"]["capped"] < 0.5,
                    error=failure,
                    **v,
                )
            )
            if name not in paths:
                save[name + "_" + k] = pred[k]

    for name, pred in paths.items():
        add(name, pred, {"rank8": 8, "known": rank, "continuous": 8}.get(name))
    missing = {k: np.full_like(v, np.nan) for k, v in targets.items()}

    def evaluate(name, weights, c, *, phase=False, slow=False):
        try:
            if phase:
                maps, detail = spectral(weights, TICKS, slow=slow)
                save[name + "_maps"] = maps
                for d in detail:
                    phases.append(dict(**info, model=name, **d))
                pred = {k: rollout(maps, TICKS, c, x) for k, x in inputs.items()}
            else:
                m, read = torch.from_numpy(weights), torch.from_numpy(c)
                pred = {k: predict(m, x, read).numpy() for k, x in inputs.items()}
        except (ArithmeticError, torch.linalg.LinAlgError, np.linalg.LinAlgError) as exc:
            add(name, missing, len(c), str(exc))
        else:
            add(name, pred, len(c))

    c = np.eye(8)[0]
    factors = balanced(w, c)
    s = factors[0]
    sizes = dict(
        full=8,
        two=2,
        true=rank,
        **{f"cut{i}": int(np.sum(s >= i * 0.001 * s[0])) for i in (1, 10, 50)},
    )
    details = dict(**info, **sizes, **{f"s{i + 1}": v for i, v in enumerate(s)})
    for n in sorted(set(sizes.values())):
        names = [k for k in sizes if sizes[k] == n]
        try:
            mat, head = (w, c) if n == 8 else project(w, c, factors, n)
        except (ArithmeticError, ValueError) as exc:
            if "cut10" in names:
                names.extend(["phase", "slow"])
            for name in names:
                add(name, missing, n, str(exc))
            continue
        save[f"w{n}"] = mat
        save[f"c{n}"] = head
        for name in names:
            evaluate(name, mat, head)
        if "cut10" in names:
            evaluate("phase", mat, head, phase=True)
            evaluate("slow", mat, head, phase=True, slow=True)
    evaluate("all_phase", w, c, phase=True)
    try:
        moments = regress_five(*bank["train"])
        save["moments"] = np.array(list(moments.values()))
        a, h, svals = from_words(moments, rank)
    except ArithmeticError as exc:
        for name in ("labels", "labels_phase"):
            add(name, missing, rank, str(exc))
    else:
        save.update(labels_w=a, labels_c=h, labels_spectrum=svals)
        evaluate("labels", a, h)
        evaluate("labels_phase", a, h, phase=True)
    return rows, details, phases, save


@torch.inference_mode()
def run():
    configure()
    root, meta, records, previous = load(STUDY)
    replay = ROOT / "results/sweeps" / STUDY / "replay.json"
    evidence = json.loads(replay.read_text())
    failures = {r["key"]: r for r in evidence["nonfinite"]}
    verified = {r["key"]: r for r in evidence["records"] + evidence["nonfinite"]}
    if verified.keys() != records.keys():
        raise ValueError("Incomplete replay")
    out = root.parent / (STUDY + "_scores")
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    cfg = meta["config"]
    rows, ranks, modes = [], [], []
    for seed in cfg["seeds"]:
        for task in cfg["tasks"]:
            prefix = f"{task}/{seed}/"
            paths = {}
            data = records[prefix + "rank8"]["data"]
            bank = open_bank(root, data)
            for model, spec in cfg["models"].items():
                key = prefix + model
                rec = records[key]
                folder = root / "trials" / key / f"attempt-{rec['attempt']:03}"
                if (
                    rec["data"] != data
                    or file_hash(folder / "record.json") != verified[key]["record"]
                ):
                    raise ValueError(f"Trial mismatch {key}")
                source = folder / "predictions.npz"
                if rec["status"] == "failed":
                    source = root / failures[key]["saved"]
                    if file_hash(source) != failures[key]["sha256"]:
                        raise ValueError(f"Changed failed path {key}")
                with np.load(source) as p:
                    paths[model] = {k: p[k] for k in bank if k != "train"}
                if model == "rank8":
                    net = build_model(task, spec, cfg["training"]["width"]).eval()
                    net.load_state_dict(
                        torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
                    )
                    w = net.matrices().double().numpy()
            scores, details, phases, arrays = block(task, seed, bank, paths, w)
            if len(scores) != 119 or len({(r["model"], r["shift"]) for r in scores}) != 119:
                raise ValueError("Missing or duplicate outcome")
            np.savez_compressed(raw / f"{task}-{seed}.npz", **arrays)
            rows.extend(scores)
            ranks.append(details)
            modes.extend(phases)
            print(seed, task, flush=True)
    write_csv(out / "scores.csv", rows)
    write_csv(out / "ranks.csv", ranks)
    write_csv(out / "modes.csv", modes)
    sources = [
        Path(__file__),
        ROOT / "scripts/modal.py",
        ROOT / "notes/modal.md",
    ]
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            interrupted=previous,
            replay=file_hash(replay),
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()},
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
