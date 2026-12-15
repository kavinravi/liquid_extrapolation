"""Separate fitting the sampled maps from using them beyond the observed time steps."""

from pathlib import Path

import numpy as np
import torch

from aliasing import BASE, SHIFTS, installed
from harness import build_model
from harness.storage import open_bank
from scripts.alias_scores import geometry, load_study, rms
from scripts.compare import effect, holm, write_csv
from scripts.transport_scores import fit_steps, path
from src.evaluate import rollout
from src.pilot import ROOT
from study.run import configure, file_hash, metrics, write_json


def apply(w, x):
    i = (x[..., -1] > BASE).long()
    j = x[..., 3].long()
    u = torch.cat((x[..., :3], torch.ones_like(x[..., :1])), -1)
    return (w[i, j, :2] * u.unsqueeze(-2)).sum(-1)


def probe(net, x):
    y = torch.cat([net(batch) for batch in x.split(128)])
    return fit_steps(x, y), y


def twice(net, x):
    repeated = x.repeat_interleave(2, 1)
    repeated[:, 1:, :2] = 0
    repeated[:, 0::2, -1] = BASE * 31 / 32
    repeated[:, 1::2, -1] = BASE * 33 / 32
    return torch.cat([rollout(net, batch, 2) for batch in repeated.split(128)]).numpy()


def evaluate(bank, ref, w, labels):
    x, y = bank["id"]
    one = apply(w, x)
    free = rollout(lambda z: apply(w, z), x.double(), 2)
    scores = metrics(one, y, free)
    ok = (
        scores["one"] < 0.8 * ref["one_step_rmse"] and scores["rollout"] < 0.8 * ref["rollout_rmse"]
    )
    extra = dict(w=w.numpy(), one=one.numpy(), free=free.numpy(), labels=labels.numpy())
    match = rms((labels - apply(w, bank["train"][0][: len(labels)])).numpy())
    curves = {}
    for shift, duration in SHIFTS.items():
        pred = path(w, bank[shift + "_low"][0], int(32 * duration), "balanced")
        curves[shift] = extra[shift] = pred
    return dict(**scores, id_ok=ok, residual=match), extra, curves


def compare(rows, models, seeds):
    lookup = {(r["model"], r["shift"], r["seed"], r["method"]): r for r in rows}
    if len(lookup) != len(rows) or len(models) != 5 or len(seeds) != 12:
        raise ValueError("Invalid experiment inventory")
    all_rows = []
    for family, control, candidate in (
        ("high_id", "raw", "scaled"),
        ("direct", "floor", "scaled"),
        ("projected", "floor", "scaled_map"),
        ("change", "raw_map", "scaled_map"),
    ):
        group = []
        for name in models:

            def values(key, shift="half"):
                method = candidate if key == "floor" else key
                return [lookup[name, shift, s, method] for s in seeds]

            def score(key, shift):
                column = (
                    "high_id" if family == "high_id" else "floor" if key == "floor" else "joint"
                )
                return np.array([v[column] for v in values(key, shift)])

            a, b = (score(k, "half") for k in (control, candidate))
            field = "ok_high" if family == "high_id" else "qualified"
            n = sum(
                x[field] and y[field]
                for x, y in zip(values(control), values(candidate), strict=True)
            )
            near = (
                (score(control, "near") - score(candidate, "near")).mean()
                if family != "high_id"
                else None
            )
            group.append(
                dict(
                    family=family,
                    model=name,
                    control=control,
                    candidate=candidate,
                    qualified=n,
                    base=a.mean(),
                    mean=b.mean(),
                    near=near,
                    **effect(a - b),
                )
            )
        holm(group)
        for r in group:
            r["passes"] = bool(
                r["qualified"] == 12
                and r["low"] > 0
                and r["p_holm"] < 0.05
                and r["benefit"] >= 0.1 * r["base"]
                and (r["near"] is None or r["near"] >= 0)
            )
        all_rows.extend(group)
    return all_rows


def summarize(rows):
    out = []
    for model, method, shift in sorted({(r["model"], r["method"], r["shift"]) for r in rows}):
        scores = [
            r for r in rows if (r["model"], r["method"], r["shift"]) == (model, method, shift)
        ]
        if len(scores) != 12 or len({r["seed"] for r in scores}) != 12:
            raise ValueError("Incomplete seed pairs")
        means = {
            k: np.mean([r[k] for r in scores])
            for k in ("low_id", "high_id", "low", "high", "joint", "floor", "separation")
        }
        out.append(
            dict(
                model=model,
                method=method,
                shift=shift,
                qualified=sum(int(r["qualified"]) for r in scores),
                **means,
            )
        )
    return out


@torch.inference_mode()
def run():
    configure()
    studies = {
        name: load_study(study)
        for name, study in (("raw", "alias_varied"), ("scaled", "time_input"))
    }
    root, meta, fits = studies["scaled"]
    cfg = meta["config"]
    out = ROOT / "results/local/input_scores"
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    scores, details = [], []
    for seed in cfg["seeds"]:
        predictions, info, truth = {}, {}, {}
        for task in cfg["tasks"]:
            world = task.split("_")[1]
            prefix = f"{task}/{seed}"
            example = fits[prefix + "/unit"]
            bank = open_bank(root, example["data"])
            for shift in SHIFTS:
                truth[world, shift] = bank[f"{shift}_{world}"][1].numpy()
            x, y = (v[:2048] for v in bank["train"])
            ref = example["references"]["id"]["persistence"]
            for arm in ("truth", *cfg["models"]):
                for kind, (target, metadata, records) in studies.items():
                    if arm == "truth":
                        if kind == "scaled":
                            continue
                        w, labels = fit_steps(x, y), y
                        method = "least_squares"
                        direct_ok = True
                    else:
                        r = records[prefix + "/" + arm]
                        if r["data"] != example["data"]:
                            raise ValueError("Mismatched examples")
                        folder = target / "trials" / r["key"] / "attempt-001"
                        net = build_model(
                            task, metadata["config"]["models"][arm], cfg["training"]["width"]
                        ).eval()
                        net.load_state_dict(
                            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
                        )
                        w, labels = probe(net, x)
                        method = kind + "_map"
                        direct_ok = r["id_ok"]
                        info[arm, kind, world] = dict(
                            rollout=r["metrics"]["id"]["rollout"], id_ok=direct_ok
                        )
                        with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
                            for shift in SHIFTS:
                                low = saved[f"{shift}_low_path"]
                                if not np.array_equal(low, saved[f"{shift}_high_path"]):
                                    raise ValueError("Hidden branch used")
                                predictions[arm, kind, world, shift] = low
                    d, extra, curves = evaluate(bank, ref, w, labels)
                    details.append(dict(task=task, seed=seed, model=arm, method=method, **d))
                    d["id_ok"] = d["id_ok"] and direct_ok
                    info[arm, method, world] = d
                    for shift, arr in curves.items():
                        predictions[arm, method, world, shift] = arr
                    if arm != "truth":
                        two = twice(net, bank["double_low"][0])
                        extra["two"] = two
                        predictions[arm, kind, world, "twice"] = two[:, 1::2]
                    np.savez_compressed(raw / f"{task}-{seed}-{arm}-{method}.npz", **extra)
        for arm, method in sorted({(a, m) for a, m, _ in info}):
            a, b = (info[arm, method, k] for k in ("low", "high"))
            for shift in (*SHIFTS, "twice") if method in studies else SHIFTS:
                observed = shift if shift != "twice" else "double"
                stats = geometry(
                    truth["low", observed],
                    truth["high", observed],
                    predictions[arm, method, "low", shift],
                    predictions[arm, method, "high", shift],
                )
                scores.append(
                    dict(
                        seed=seed,
                        model=arm,
                        method=method,
                        shift=shift,
                        low_id=a["rollout"],
                        high_id=b["rollout"],
                        ok_high=b["id_ok"],
                        qualified=a["id_ok"] and b["id_ok"],
                        **stats,
                    )
                )
        print(seed, flush=True)
    tests = compare(scores, cfg["models"], cfg["seeds"])
    for name, data in (
        ("scores", scores),
        ("summary", summarize(scores)),
        ("contrasts", tests),
        ("projections", details),
    ):
        write_csv(out / (name + ".csv"), data)
    files = {str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()}
    sources = [
        Path(__file__),
        ROOT / "scripts/alias_scores.py",
        ROOT / "scripts/transport_scores.py",
        ROOT / "transport/__init__.py",
    ]
    write_json(
        out / "manifest.json",
        dict(
            studies={k: v[1]["identity"] for k, v in studies.items()},
            files=files,
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
