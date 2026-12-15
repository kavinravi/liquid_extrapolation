"""Compare two orders for the same learned maps, with an affine least-squares control."""

from pathlib import Path

import numpy as np
import torch

from aliasing import BASE, SHIFTS, installed
from harness import build_model
from harness.storage import open_bank
from scripts.alias_scores import compare, geometry, load_study, rms
from scripts.compare import effect, holm, write_csv
from src.pilot import ROOT
from study.run import configure, file_hash, write_json
from transport import compose


def fit_steps(x, y):
    """No center, damping or frequency assumptions. Fit the full affine transition."""
    a = x.reshape(-1, 5).double().numpy()
    b = y.reshape(-1, 2).double().numpy()
    design = np.column_stack([a[:, :3], np.ones(len(a))])
    maps = np.tile(np.eye(4), (2, 2, 1, 1))
    for i, k in enumerate((31, 33)):
        for m in (0, 1):
            mask = (a[:, 3] == m) & (a[:, 4] == BASE * k / 32)
            beta, _, rank, _ = np.linalg.lstsq(design[mask], b[mask], rcond=None)
            if rank != 4:
                raise ValueError("Insufficient rank")
            maps[i, m, :2] = beta.T
    return torch.from_numpy(maps)


def path(w, x, ticks, order, net=None):
    if not (x[..., -1] == BASE * ticks / 32).all():
        raise ValueError("Incorrect test interval")
    mat = compose(w.double(), ticks, order)[:, :2].to(w.dtype)
    z = x[:, 0, :2].to(w.dtype)
    history = []
    for command in x[..., 2:4].to(w.dtype).unbind(1):
        h = net.coordinates(z, command) if net is not None else z
        u, mode = command.split(1, -1)
        a = torch.cat((h, u, torch.ones_like(u)), -1)
        p = (mat[mode[:, 0].long()] * a[:, None, :]).sum(-1)
        z = net.coordinates(p, command, invert=True) if net is not None else p
        history.append(z)
    return torch.stack(history, 1).numpy()


def order_tests(rows, models, seeds):
    lookup = {(r["model"], r["shift"], r["seed"], r["cohort"]): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate result")
    results = []
    for name in models:
        for shift in ("half", "near"):
            balanced = [lookup[name, shift, s, "balanced"] for s in seeds]
            control = [lookup[name, shift, s, "forward"] for s in seeds]
            a = np.array([r["joint"] for r in balanced])
            b = np.array([r["joint"] for r in control])
            results.append(
                dict(
                    model=name,
                    shift=shift,
                    balanced=a.mean(),
                    forward=b.mean(),
                    qualified=sum(int(r["qualified"]) for r in balanced),
                    **effect(b - a),
                )
            )
    if len(results) != 4 or len(seeds) != 12:
        raise ValueError("Wrong test family")
    holm(results)
    for r in results:
        r["passes"] = bool(
            r["qualified"] == 12
            and r["benefit"] >= 0.1 * r["forward"]
            and r["low"] > 0
            and r["p_holm"] < 0.05
        )
    return results


@torch.inference_mode()
def run():
    configure()
    root, meta, fits = load_study("transport")
    _, reference, others = load_study("alias_varied")
    cfg = meta["config"]
    if any(cfg[k] != reference["config"][k] for k in ("tasks", "seeds", "case_seed", "training")):
        raise ValueError("Study mismatch")
    out = ROOT / "results/local/transport_scores"
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    scores, differences = [], []
    for seed in cfg["seeds"]:
        paths, truth, ok = {}, {}, {}
        for task, label in zip(cfg["tasks"], ("low", "high"), strict=True):
            ref = others[f"{task}/{seed}/unit"]["data"]
            bank = open_bank(root, ref)
            extra = {}
            for shift in SHIFTS:
                truth[label, shift] = bank[f"{shift}_{label}"][1].numpy()
            for name in (*cfg["models"], "analytic"):
                if name == "analytic":
                    net = None
                    w = fit_steps(*bank["train"])
                    extra["affine_fit"] = w.numpy()
                else:
                    r = fits[f"{task}/{seed}/{name}"]
                    if r["data"] != ref:
                        raise ValueError("Changed examples")
                    folder = root / "trials" / r["key"] / "attempt-001"
                    net = build_model(task, cfg["models"][name], cfg["training"]["width"]).eval()
                    net.load_state_dict(
                        torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
                    )
                    w = net.matrices()
                    ok[name] = ok.get(name, True) and r["id_ok"]
                    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
                        original = {k: saved[k + "_low_path"] for k in SHIFTS}
                        if any(
                            not np.array_equal(original[k], saved[k + "_high_path"]) for k in SHIFTS
                        ):
                            raise ValueError("Branch dependence")
                for shift, duration in SHIFTS.items():
                    x = bank[shift + "_low"][0]
                    for order in ("balanced", "forward"):
                        y = path(w, x, int(32 * duration), order, net)
                        extra[f"{name}_{order}_{shift}"] = y
                        paths[name, order, shift, label] = y
                    a, b = (paths[name, o, shift, label] for o in ("balanced", "forward"))
                    if net is not None:
                        np.testing.assert_allclose(a, original[shift], atol=1e-5, rtol=1e-4)
                    if shift == "double" and not np.array_equal(a, b):
                        raise ValueError("Orders differ at the positive control")
                    differences.append(
                        dict(
                            model=name,
                            shift=shift,
                            seed=seed,
                            task=task,
                            order_rms=rms(a.astype(float) - b),
                            check_max=np.max(np.abs(a - original[shift]))
                            if net is not None
                            else None,
                        )
                    )
            np.savez_compressed(raw / f"{task}-{seed}.npz", **extra)
        for name in (*cfg["models"], "analytic"):
            for order in ("balanced", "forward"):
                for shift in SHIFTS:
                    metrics = geometry(
                        truth["low", shift],
                        truth["high", shift],
                        paths[name, order, shift, "low"],
                        paths[name, order, shift, "high"],
                    )
                    scores.append(
                        dict(
                            seed=seed,
                            cohort=order,
                            model=name,
                            shift=shift,
                            qualified=ok.get(name),
                            **metrics,
                        )
                    )
        print(seed, flush=True)
    summary, floor = compare(scores, primary="balanced", family_size=2)
    orders = order_tests(scores, cfg["models"], cfg["seeds"])
    for name, table in (
        ("scores", scores),
        ("summary", summary),
        ("contrasts", floor),
        ("orders", orders),
        ("differences", differences),
    ):
        write_csv(out / f"{name}.csv", table)
    files = {str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()}
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            reference=reference["identity"],
            files=files,
            source=file_hash(Path(__file__)),
            scoring=file_hash(ROOT / "scripts/alias_scores.py"),
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
