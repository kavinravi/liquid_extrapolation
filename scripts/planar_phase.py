"""Separate duration-dependent velocity from a fitted sensor phase in frozen controllers."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import planar
from harness.storage import require
from planar.models import Field
from scripts import planar_context as ctx
from scripts.planar_contrasts import HYBRIDS, PARENT, SEEDS, SPLITS
from scripts.readout_deploy import score
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash

NAME = "planar_phase"
VERSIONS = ("joint", "rate", "phase", "through", "shared", "refined", "drift")


def design(x):
    t = x[..., 4].astype(float)
    dt = np.column_stack([(t * (x[..., 2] == i)).sum(1) for i in (0, 1)])
    return np.column_stack((np.ones(len(x)), dt))


def integrated(x, changes):
    return (x[..., 4:].astype(float) * changes).sum(1)


def fit(x, changes):
    y = integrated(x, changes)
    X = design(x)
    trace = dict(times=X, integral=y)
    for name, matrix in (
        ("joint", X),
        ("through", X[:, 1:]),
        ("shared", np.column_stack((X[:, 0], X[:, 1:].sum(1)))),
    ):
        coef, _, rank, s = np.linalg.lstsq(matrix, y, rcond=None)
        require(
            rank == matrix.shape[1] and np.isfinite(coef).all(), "Degenerate controller projection"
        )
        trace[name + "_sv"] = s
        trace[name + "_residual"] = y - matrix @ coef
        if name == "through":
            coef = np.vstack((np.zeros(2), coef))
        elif name == "shared":
            coef = coef[[0, 1, 1]]
        trace[name] = coef
    return trace


def translate(sensor, a):
    u = np.array([*a, a.sum()]) * 2 * np.pi
    c, s = sensor.T
    return np.column_stack((c * np.cos(u) + s * np.sin(u), s * np.cos(u) - c * np.sin(u)))


def deploy(state, version, trace):
    require(version in VERSIONS, "Wrong intervention")
    net = Field(None, 32, version if version in ("refined", "drift") else "field").eval()
    net.load_state_dict({k: state[k] for k in net.state_dict()})
    params = trace[version if version in ("through", "shared") else "joint"]
    with torch.no_grad():
        if version != "phase":
            net.offset.add_(torch.from_numpy(params[1:]))
        if version != "rate":
            sensor = translate(net.sensor.numpy().astype(float), params[0])
            net.sensor.copy_(torch.from_numpy(sensor))
    return net


def rms(d):
    return np.mean(np.square(d)) ** 0.5


def diagnostic(x, trace, observed, law, state):
    drift = np.array([law[0][1:3], law[1][1:3][::-1]])
    sensor = law[2]
    fitted = state["sensor"].numpy().astype(float)
    speeds = (state["base"] + state["offset"]).numpy().astype(float)
    delta = trace["joint"]
    variation = rms(trace["integral"] - trace["integral"].mean(0))
    require(variation > 0, "Constant training correction")
    info = dict(
        explained=1 - (rms(trace["joint_residual"]) / variation) ** 2,
        variation=variation,
        intercept=rms(delta[0]),
        beta=rms(delta[1:]),
        rate_before=rms(speeds - drift),
        rate_after=rms(speeds + delta[1:] - drift),
    )

    def angle(z):
        return np.arctan2(z[:, 1], z[:, 0]) / (2 * np.pi)

    present = np.linalg.norm(fitted, axis=1) > 0
    info["nonzero"] = int(present.sum())
    for tag, z in (("before", fitted), ("after", translate(fitted, delta[0]))):
        shift = (angle(z) - angle(sensor) + 0.5) % 1 - 0.5
        info["phase_" + tag] = rms(shift[present]) if present.any() else None
    for k in SPLITS[1:]:
        actual = integrated(x[k], observed[k + "_delta"])
        info[k] = rms(actual - design(x[k]) @ delta)
    return info


@torch.inference_mode()
def run(seed, replay):
    pilot = seed == 54991
    parent = "planar_pilot" if pilot else PARENT
    name = NAME if pilot else NAME + "_replication"
    prior = Path(ctx.NAME) if pilot else Path(ctx.NAME + "_replication") / str(seed)
    source = OUT / prior / "manifest.json"
    meta = json.loads(source.read_text())
    study, keys, x, targets = ctx.recovery.inputs(parent, seed)
    require(
        meta["study"] == study and meta["keys"] == keys and meta["seed"] == seed, "Changed inputs"
    )
    archive = Archive(name if pilot else f"{name}/{seed}", replay)
    scores, diagnostics = [], []
    for i, task in enumerate(keys):
        y = {k: targets[k][:, i] for k in SPLITS[1:]}
        for model in HYBRIDS:
            tag = dict(task=task, seed=seed, model=model, train_key=keys[task]["train"])
            key = f"{task}/{seed}/{model}"
            weights = LOCAL / parent / "trials" / key / "attempt-001/weights.pt"
            p = LOCAL / prior / "raw" / (task + "_" + model + ".npz")
            require(
                file_hash(weights) == meta["models"][key]["weights.pt"]
                and file_hash(p) == meta["files"]["raw/" + p.name],
                "Changed controller",
            )
            state = torch.load(weights, weights_only=True, map_location="cpu")
            with np.load(p) as obs:
                trace = fit(x["train"][: ctx.SIZE], obs["training"])
                for version in VERSIONS:
                    net = deploy(state, version, trace)
                    forecasts = {}
                    for k in SPLITS[1:]:
                        pred = torch.cat(
                            [net(u)[:, -1, 0] for u in torch.from_numpy(x[k]).split(128)]
                        )
                        trace[version + "_" + k] = pred.numpy()
                        forecasts[k] = pred.double().numpy()
                    scores.append(tag | dict(version=version) | score(forecasts, y))
                law = planar.system(seed, *task.split("_")[1:])
                diagnostics.append(tag | diagnostic(x, trace, obs, law, state))
            archive.save(task + "_" + model, **trace)
    paths = [
        Path(__file__),
        source,
        ROOT / "notes/planar_phase.md",
        ROOT / "scripts/planar_context.py",
        ROOT / "scripts/planar_recovery.py",
        ROOT / "scripts/readout_deploy.py",
        ROOT / "planar/models.py",
        ROOT / "planar/__init__.py",
        ROOT / "torus/__init__.py",
        ROOT / "readouts/__init__.py",
    ]
    if not pilot:
        paths.append(ROOT / f"notes/{name}.md")
    archive.finish(
        dict(scores=scores, diagnostics=diagnostics), paths, seed=seed, study=study, keys=keys
    )
    print(seed, len(scores), len(diagnostics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=(0, 1))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    for seed in (54991,) if args.worker is None else SEEDS[args.worker :: 2]:
        run(seed, args.replay)
