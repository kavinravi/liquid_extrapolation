"""Rescore existing sparse-action checkpoints on a bank built from other seeds."""

import argparse
from pathlib import Path

import numpy as np
import torch

from challenge import CONDITIONS, stress
from harness import TASKS
from harness.evaluation import predict
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from research.evaluate import install
from research.policies import Simplex
from scripts.action_analysis import roll, symbols
from scripts.compare import write_csv
from study.run import configure, file_hash, write_json


def score(bank, predictions, model, saved_id):
    native = predictions["id"]
    require(native.shape == saved_id.shape, "Invalid ID comparison")
    flags = {
        "id_max_abs": float(np.max(np.abs(native - saved_id))),
        "id_flips": int((native.argmax(-1) != saved_id.argmax(-1)).sum()),
    }
    double = {}
    if isinstance(model, Simplex):
        w = model.transitions.detach().double().numpy() * model.scale
        d = model.decoder.detach().double().numpy() * 8
        for k, (x, _) in bank.items():
            double[k] = roll(w, d, *symbols(x.numpy()), power=model.power, logit=model.logits)
    for arrays in [predictions, double]:
        for k, z in arrays.items():
            require(z.shape == (*bank[k][1].shape, 2) and np.isfinite(z).all(), "Invalid logits")

    rows = []
    for precision, outputs in [(32, predictions), (64, double)]:
        for horizon in ("short", "long"):
            keys = [
                k
                for k, (_, y) in bank.items()
                if k != "id" and (y.shape[1] <= 24) == (horizon == "short")
            ]
            if not keys or not outputs:
                continue
            for i, condition in enumerate(CONDITIONS):
                wrong, flips = [], 0
                for k in keys:
                    pred = outputs[k][i::4].argmax(-1)
                    wrong.append(pred != bank[k][1].numpy()[i::4])
                    flips += int((pred != predictions[k][i::4].argmax(-1)).sum())
                final = np.concatenate([a[:, -1] for a in wrong])
                any_error = np.concatenate([a.any(1) for a in wrong])
                rows.append(
                    dict(
                        precision=precision,
                        horizon=horizon,
                        condition=condition,
                        words=len(final),
                        mistakes=int(final.sum()),
                        failed_paths=int(any_error.sum()),
                        tokens=sum(a.size for a in wrong),
                        errors=sum(int(a.sum()) for a in wrong),
                        flips=flips,
                        terminal_bits=np.packbits(final).tobytes().hex(),
                        path_bits=np.packbits(any_error).tobytes().hex(),
                        **flags,
                    )
                )
    return rows, {**predictions, **{k + "_double": z for k, z in double.items()}}


def run(root, out):
    configure()
    install()
    meta, records = audit(root)
    cfg = meta["config"]
    require(all(r["status"] == "ok" for r in records), "Expected completed checkpoints")
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw").mkdir()
    rows, files = [], {}

    def save(name, data):
        f = out / "raw" / (name + ".npz")
        with f.open("xb") as handle:
            np.savez_compressed(handle, **data)
        files[str(f.relative_to(out))] = file_hash(f)

    previous = None
    for r in records:
        task, s, arm = r["key"].split("/")
        seed = int(s)
        if previous != (task, seed):
            print(task, seed, flush=True)
            previous = task, seed
            cases = stress(TASKS[task].world, seed)
            bank = open_bank(root, {"id": r["data"]["id"]}) | cases
            save(
                f"{task}_{seed}",
                {
                    k + tag: t.numpy()
                    for k, pair in cases.items()
                    for tag, t in zip(("_x", "_y"), pair, strict=True)
                },
            )
        net = initialize(
            task=TASKS[task],
            spec=cfg["models"][arm],
            width=cfg["training"]["width"],
            seed=seed,
            device="cpu",
        )
        path = root / "trials" / r["key"] / f"attempt-{r['attempt']:03}"
        net.load_state_dict(torch.load(path / "weights.pt", weights_only=True, map_location="cpu"))
        predictions = predict(net, TASKS[task], bank, "cpu", cfg["eval_batch"])
        with np.load(path / "predictions.npz", allow_pickle=False) as saved:
            scores, arrays = score(bank, predictions, net, saved["id"])
        save(r["trial"], arrays)
        rows.extend(dict(key=r["key"], trial=r["trial"], id_ok=r["id_ok"], **row) for row in scores)
    write_csv(out / "scores.csv", rows)
    files["scores.csv"] = file_hash(out / "scores.csv")
    sources = [
        "notes/action_transfer.md",
        "challenge/__init__.py",
        "challenge/minima.json",
        "scripts/action_transfer.py",
        "scripts/action_analysis.py",
    ]
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            files=files,
            sources={k: file_hash(Path(k)) for k in sources},
            fits=len(records),
            device="cpu",
            torch=torch.__version__,
            numpy=np.__version__,
        ),
    )
    print(len(records), "models", len(rows), "score rows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
