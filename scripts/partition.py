"""Physical endpoint errors under partitions with equal elapsed time and token count."""

import argparse
import json
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from extension import paths, structured
from harness import build_model
from harness.plan import source_hashes
from harness.storage import audit
from scripts.compare import effect, holm, write_csv
from src.evaluate import rollout
from study.run import configure, file_hash

DEVIATIONS = (0, 4, 8, 12, 16, 20)
SEED = 910701


def cases(task, seed=SEED):
    offset = seed + 10 * ("switching", *structured.SYSTEMS).index(task)
    x = paths.controls(48, 8, 1, offset)
    x[..., 2] = 0.72
    g = torch.Generator().manual_seed(offset + 1)
    if task == "switching":
        ends = torch.randint(2, 5, x.shape[:2], generator=g).cumsum(1)
        index = torch.searchsorted(ends, torch.arange(8).repeat(len(x), 1), right=True)
        x[..., 1] = (index + torch.randint(2, (len(x), 1), generator=g)) % 2
    law = "cascade" if task == "switching" else task
    y = structured.simulate(law, paths.subdivide(x, 3))[:, 2::3]
    check = structured.simulate(law, paths.subdivide(x, 6))[:, 5::6]
    torch.testing.assert_close(y, check, atol=3e-6, rtol=1e-6)
    perm = torch.tensor(list(permutations((-1, 0, 1))))[torch.randint(6, x.shape[:2], generator=g)]

    def make(durations):
        z = paths.subdivide(x, durations.shape[-1])
        z[..., 2] = durations.flatten(1)
        torch.testing.assert_close(durations.sum(2), x[..., 2], atol=2e-15, rtol=0)
        if task == "switching":
            z = torch.cat((torch.zeros_like(z[:, :, :1]), z), -1)
        return z.float()

    bank = {"coarse": make(x[..., 2:])}
    for d in DEVIATIONS:
        times = 0.24 + (d / 100) * perm.double()
        bank[f"{d}a"] = make(times)
        if d:
            bank[f"{d}b"] = make(times.flip(-1))
    max_time_error = max(
        float((v[..., -1].double().reshape(48, 8, -1).sum(2) - 0.72).abs().max())
        for v in bank.values()
    )
    if max_time_error > 1e-7:
        raise ValueError("Physical times differ")
    return (
        bank,
        y.numpy(),
        dict(reference_max=float((y - check).abs().max()), time_max=max_time_error),
    )


def score(pred, y):
    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    uniform = pred["0a"][:, 2::3].astype(np.float64)
    if any(not np.isfinite(v).all() for v in pred.values()):
        raise ArithmeticError("Nonfinite trajectory")

    def metrics(a, b):
        pair = np.stack([a, b]).astype(np.float64)
        if pair.shape != (2, *y.shape):
            raise ValueError("Unmatched endpoints")
        return dict(
            error=rmse(pair, y), order=rmse(pair[0], pair[1]), deviation=rmse(pair, uniform)
        )

    scores = {"coarse": metrics(pred["coarse"], pred["coarse"])}
    for d in DEVIATIONS:
        a, b = pred[f"{d}a"], pred[f"{d}b"] if d else pred["0a"]
        scores[d] = metrics(a[:, 2::3], b[:, 2::3])
    return scores


def summarize(rows, nseeds):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["task"], r["model"], r["spread"])].append(r)
    means = []
    contrasts = []
    for (task, model, d), group in groups.items():
        if len({r["seed"] for r in group}) != nseeds or len(group) != nseeds:
            raise ValueError("Incomplete training pairs")
        avgs = {k: np.mean([r[k] for r in group]) for k in ("error", "order", "deviation")}
        means.append(dict(task=task, model=model, spread=d, n=nseeds, **avgs))
        if d != 20 or nseeds < 2:
            continue
        narrow = {r["seed"]: r["error"] for r in groups.get((task, model, 4), [])}
        if set(narrow) != {r["seed"] for r in group}:
            raise ValueError("Incomplete training pairs")
        diff = [r["error"] - narrow[r["seed"]] for r in group]
        values = effect(diff)
        values["penalty"] = values.pop("benefit")
        contrasts.append(
            dict(
                task=task,
                model=model,
                narrow=np.mean(list(narrow.values())),
                wide=avgs["error"],
                **values,
            )
        )
    if contrasts:
        holm(contrasts)
        for c in contrasts:
            c["reliable"] = c["wide"] >= 1.1 * c["narrow"] and c["p_holm"] < 0.05 and c["low"] > 0
    return means, contrasts


@torch.inference_mode()
def run(root, out):
    configure()
    meta, records = audit(root)
    cfg = meta["config"]
    if source_hashes(cfg) != meta["sources"] or any(
        r["status"] != "ok" or r["previous"] for r in records
    ):
        raise ValueError("Require complete original fits and matching sources")
    out.mkdir(parents=True, exist_ok=False)
    raw = out / "raw"
    raw.mkdir()
    rows, hashes, checks = [], {}, {}
    last = None
    for r in records:
        task, seed, name = r["key"].split("/")
        if task not in structured.SYSTEMS and not (
            cfg["tasks"] == ["switching"] and task == "switching"
        ):
            continue
        if last != task:
            bank, y, checks[task] = cases(task)
            path = raw / f"cases-{task}.npz"
            np.savez_compressed(path, y=y, **{k: v.numpy() for k, v in bank.items()})
            hashes[path.name] = file_hash(path)
            last = task
        net = build_model(task, cfg["models"][name], cfg["training"]["width"]).eval()
        w = root / "trials" / r["key"] / f"attempt-{r['attempt']:03d}" / "weights.pt"
        net.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
        pred = {
            k: (rollout(net, x, 1) if task == "switching" else net(x)).numpy()
            for k, x in bank.items()
        }
        path = raw / f"{task}-{seed}-{name}.npz"
        np.savez_compressed(path, **pred)
        hashes[path.name] = file_hash(path)
        for d, stat in score(pred, y).items():
            rows.append(
                dict(
                    task=task,
                    model=name,
                    seed=seed,
                    spread=d,
                    trial=r["trial"],
                    id_ok=r["id_ok"],
                    **stat,
                )
            )
        print(r["key"], flush=True)
    means, contrasts = summarize(rows, len(cfg["seeds"]))
    write_csv(out / "scores.csv", rows)
    write_csv(out / "summary.csv", means)
    if contrasts:
        write_csv(out / "penalties.csv", contrasts)
    logs = {p.name: file_hash(p) for p in out.glob("*.csv")}
    sources = {p: file_hash(Path(p)) for p in ("scripts/partition.py", "notes/partition.md")}
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                study=meta["identity"],
                seed=SEED,
                checks=checks,
                raw=hashes,
                sources=sources,
                logs=logs,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
