"""Symmetric error, identical-input checks and training-only rotation estimates."""

import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from aliasing import BASE, COHORTS, JITTER, SHIFTS, installed
from harness import build_model
from harness.plan import load_config, source_hashes
from harness.storage import audit, open_bank
from scripts.compare import effect, holm, write_csv
from src.evaluate import rollout
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def geometry(low, high, a, b):
    if any(x.shape != low.shape or not np.isfinite(x).all() for x in (a, b, low, high)):
        raise ValueError("Expected matching finite paths")
    low, high, a, b = (x.astype(np.float64) for x in (low, high, a, b))
    left, right = rms(a - low), rms(b - high)
    joint = math.hypot(left, right) / math.sqrt(2)
    floor = rms((low - high) / 2)
    center = rms((a + b - low - high) / 2)
    delta = rms((a - b - low + high) / 2)
    if not math.isclose(joint, math.hypot(center, delta), rel_tol=1e-12, abs_tol=1e-13):
        raise ArithmeticError("Paired error identity failed")
    return dict(
        low=left,
        high=right,
        joint=joint,
        floor=floor,
        benefit=floor - joint,
        midpoint_error=center,
        contrast_error=delta,
        separation=rms(a - b),
    )


def estimate(x, y):
    """Regress the complex multiplier independently at each observed time and mode."""
    q, v, u, m, t = x.double().numpy().reshape(-1, 5).T
    target = y.double().numpy().reshape(-1, 2)
    z = (q - u) + 1j * v
    w = (target[:, 0] - u) + 1j * target[:, 1]
    result = []
    times = np.unique(t / BASE).tolist()
    if times not in ([1.0], [1 - JITTER, 1 + JITTER]):
        raise ValueError("Unexpected training grid")
    for mode in (0, 1):
        multipliers = []
        for h in times:
            mask = (m == mode) & (t == BASE * h)
            denom = np.vdot(z[mask], z[mask])
            if denom.real <= 0:
                raise ValueError("Insufficient excitation")
            multipliers.append(np.vdot(z[mask], w[mask]) / denom)
        a = multipliers[0]
        omega = (
            np.angle(a)
            if len(times) == 1
            else np.angle(multipliers[1] * a.conjugate()) / (2 * JITTER)
        )
        result.append([float(-np.log(np.abs(multipliers)).mean()), float(omega)])
    return np.array(result)


def simulate(x, params, lift=0):
    u, m, t = x[..., 2:].double().numpy().transpose(2, 0, 1)
    rates, freq = params[m.astype(int)].transpose(2, 0, 1)
    a = np.exp((-rates + 1j * (freq + math.tau * lift)) * t / BASE)
    z = np.zeros(len(x), dtype=np.complex128)
    result = []
    for center, multiplier in zip(u.T, a.T, strict=True):
        z = center + (z - center) * multiplier
        result.append(np.stack((z.real, z.imag), axis=1))
    return np.stack(result, axis=1)


@torch.inference_mode()
def collect(root, meta, cohort, seed, bank, records):
    cfg = meta["config"]
    models = cfg["models"]
    fixed = COHORTS[cohort] is None
    width = cfg["training"]["width"]
    train, target = bank["train"]
    paths, verified, extra = {}, {}, {}
    losses = []
    first = None
    for name, spec in models.items():
        r = records[f"{cohort}/{seed}/{name}"]
        folder = root / "trials" / r["key"] / "attempt-001"
        verified[name] = r["id_ok"]
        paths[name] = {}
        with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
            for shift in SHIFTS:
                lo = saved[shift + "_low_path"]
                if not np.array_equal(lo, saved[shift + "_high_path"]):
                    raise ValueError("A free rollout used branch information")
                paths[name][shift] = lo
        if name not in ("branch0", "branch1") and not (fixed and name == "unit"):
            continue
        model = build_model(cohort, spec, width).eval()
        model.load_state_dict(
            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        )
        if name == "unit":
            for rule in ("power", "odds"):
                model.last.sub.rule = rule
                verified[rule] = r["id_ok"]
                paths[rule] = {}
                for k in SHIFTS:
                    x = bank[k + "_low"][0]
                    y = torch.cat(
                        [rollout(model, b, 2) for b in x.split(cfg["eval_batch"])]
                    ).numpy()
                    paths[rule][k] = extra[rule + "_" + k] = y
        else:
            prediction = model(train)
            losses.append(float((prediction.double() - target).square().mean()))
            extra[name + "_train"] = prediction.numpy()
            if fixed:
                trace = np.load(folder / "training.npy", allow_pickle=False)
                if name == "branch0":
                    first = model.raw.clone(), trace
                elif not torch.equal(first[0], model.raw) or not np.array_equal(
                    first[1]["token_loss"], trace["token_loss"]
                ):
                    raise ValueError("Branch models changed during identical training")
    if len(losses) != 2 or fixed and losses[0] != losses[1]:
        raise ValueError("Branch selection inconsistency")
    best = [f"branch{i}" for i, z in enumerate(losses) if z == min(losses)]
    paths["selected"] = {
        k: np.mean([paths[b][k] for b in best], axis=0, dtype=np.float64) for k in SHIFTS
    }
    verified["selected"] = all(verified[b] for b in best)
    params = estimate(train, target)
    paths["analytic"] = {}
    verified["analytic"] = None
    for k in SHIFTS:
        x = bank[k + "_low"][0]
        solutions = [simulate(x, params, lift) for lift in range(2 if fixed else 1)]
        for j, y in enumerate(solutions):
            extra[f"analytic_{k}_{j}"] = y
        paths["analytic"][k] = np.mean(solutions, axis=0)
        extra["selected_" + k] = paths["selected"][k]
    log = dict(
        task=cohort,
        seed=seed,
        loss0=losses[0],
        loss1=losses[1],
        choice="+".join(best),
        rate0=params[0, 0],
        rate1=params[1, 0],
        freq0=params[0, 1],
        freq1=params[1, 1],
    )
    return paths, verified, extra, log


def compare(rows, *, primary="varied", family_size=10):
    groups = defaultdict(dict)
    for r in rows:
        key = r["cohort"], r["model"], r["shift"]
        if r["seed"] in groups[key]:
            raise ValueError("Duplicate measurement")
        groups[key][r["seed"]] = r
    results = []
    means = []
    for (cohort, model, shift), group in groups.items():
        tags = dict(cohort=cohort, model=model, shift=shift, n=len(group))
        values = list(group.values())
        if len(values) != 12:
            raise ValueError("Incomplete seed group")
        data = {
            k: np.mean([r[k] for r in values])
            for k in (
                "low",
                "high",
                "joint",
                "floor",
                "benefit",
                "midpoint_error",
                "contrast_error",
                "separation",
            )
        }
        passed = sum(int(r["qualified"]) for r in values) if model != "analytic" else None
        means.append(dict(**tags, qualified=passed, **data))
        if cohort != primary or model == "analytic" or shift != "half":
            continue
        if set(group) != set(groups[cohort, model, "near"]):
            raise ValueError("Unpaired shifts")
        near = np.mean([v["benefit"] for v in groups[cohort, model, "near"].values()])
        results.append(
            dict(
                model=model,
                qualified=passed,
                floor=data["floor"],
                joint=data["joint"],
                mild=near,
                **effect([x["benefit"] for x in values]),
            )
        )
    if len(results) != family_size:
        raise ValueError("Unexpected test family")
    holm(results)
    for r in results:
        r["passes"] = bool(
            r["qualified"] == 12
            and r["benefit"] >= 0.1 * r["floor"]
            and r["p_holm"] < 0.05
            and r["low"] > 0
            and r["mild"] >= 0
        )
    return means, results


def load_study(study):
    path = ROOT / "results/local" / study
    meta, records = audit(path)
    cfg = meta["config"]
    if (
        cfg != load_config(ROOT / "configs" / (study + ".json"))
        or source_hashes(cfg) != meta["sources"]
        or any(r["status"] != "ok" or r["previous"] for r in records)
    ):
        raise ValueError(f"Need complete original data for {study}")
    return path, meta, {x["key"]: x for x in records}


def run():
    configure()
    out = ROOT / "results/local/alias_scores"
    data = {}
    studies = {}
    cases = {}
    for study in ("alias_regular", "alias_varied"):
        path, meta, lookup = load_study(study)
        cfg = meta["config"]
        studies[study] = meta["identity"]
        for task in cfg["tasks"]:
            for seed in cfg["seeds"]:
                ref = lookup[f"{task}/{seed}/unit"]
                case_ids = {
                    k: v["sha256"] for k, v in ref["data"].items() if k not in ("id", "train")
                }
                if cases and case_ids != cases:
                    raise ValueError("Controls or targets differ between fits")
                cases = case_ids
                data[task, seed] = (path, meta, lookup, ref["data"])
    raw = out / "raw"
    if set(data) != {(k, seed) for k in COHORTS for seed in cfg["seeds"]}:
        raise ValueError("Different training seed sets")
    raw.mkdir(parents=True, exist_ok=False)
    rows, selection = [], []
    for seed in cfg["seeds"]:
        predictions = {}
        flags = {}
        banks = {}
        for cohort in COHORTS:
            path, meta, lookup, info = data[cohort, seed]
            banks[cohort] = bank = open_bank(path, info)
            paths, ok, extra, log = collect(path, meta, cohort, seed, bank, lookup)
            selection.append(log)
            predictions[cohort] = paths
            flags[cohort] = ok
            np.savez_compressed(raw / f"{cohort}-{seed}.npz", **extra)
        reg, slow, fast = (banks[n]["train"][0] for n in COHORTS)
        if (
            not torch.equal(reg[..., 2:4], slow[..., 2:4])
            or not torch.equal(slow[..., 2:], fast[..., 2:])
            or not torch.all(reg[..., 4] == BASE)
            or not torch.all((slow[..., 4] / BASE - 1).abs() == JITTER)
        ):
            raise ValueError("Training command mismatch")
        for kind, low, high in (
            ("regular", "clock_regular", "clock_regular"),
            ("varied", "clock_low", "clock_high"),
        ):
            for model in predictions[low]:
                joint = flags[low][model] and flags[high][model]
                for key in SHIFTS:
                    truth_low = bank[key + "_low"][1].numpy()
                    truth_high = bank[key + "_high"][1].numpy()
                    v = geometry(
                        truth_low,
                        truth_high,
                        predictions[low][model][key],
                        predictions[high][model][key],
                    )
                    if (
                        kind == "regular"
                        and (v["separation"] != 0 or v["benefit"] > 1e-12)
                        or (key == "double") != (v["floor"] == 0)
                    ):
                        raise ValueError("Sampling claim violated")
                    rows.append(
                        dict(seed=seed, cohort=kind, model=model, shift=key, qualified=joint, **v)
                    )
        print(seed, flush=True)
    means, contrasts = compare(rows)
    for name, table in (
        ("scores", rows),
        ("selection", selection),
        ("summary", means),
        ("contrasts", contrasts),
    ):
        write_csv(out / f"{name}.csv", table)
    files = {str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()}
    write_json(
        out / "manifest.json",
        dict(studies=studies, cases=cases, files=files, source=file_hash(Path(__file__))),
    )


if __name__ == "__main__":
    with installed():
        run()
