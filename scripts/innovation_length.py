"""Exactly reduce the constant-key attention input and test fitted time scales on longer paths."""

import math
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from evidence import SYSTEMS
from harness import TASKS
from harness.plan import source_hashes
from harness.runner import initialize
from harness.storage import audit, require
from scripts.bridges import signals
from scripts.compare import write_csv
from scripts.sweep_summary import OUT, index
from sensor import installed
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

SOURCE = "innovation_replication"
LENGTHS = tuple(4**j for j in range(2, 9))
MODELS = ("late_feedback", "fixed_0", "fixed_1", "learn_0", "learn_1", "late_linear", "late_disk")


def power(net):
    if not hasattr(net, "power"):
        return 0.5
    return float(net.power())


def effective(p, n):
    return (n / 16) ** (0.5 - p)


def feedback(x, gains, rates):
    """Read terminal states. Shape of x is time by case. Columns of the result are channels."""
    n, batch = x.shape
    amp = gains / np.sqrt(n)
    decay = np.exp(-rates / n)
    require(
        np.all((0 <= decay) & (decay <= 1)) and np.all((decay < 1) | (rates == 0)),
        "Unresolved rate",
    )
    state = np.empty((batch, len(gains)))
    keep = rates > 0
    if not keep.all():
        state[:, ~keep] = np.tanh(x.sum(0)[:, None] * amp[~keep])
    a, d = amp[keep], decay[keep]
    if len(a):
        h = np.zeros((batch, len(a)))
        for z in x:
            np.multiply(h, d, out=h)
            np.arctanh(h, out=h)
            h += z[:, None] * a
            np.tanh(h, out=h)
        state[:, keep] = h
    return state


def other(x, gain, rate, kind):
    n = len(x)
    a = gain / np.sqrt(n)
    decay = np.exp(-rate / n)
    require(kind in ("linear", "disk"), "Unexpected filter")
    y = np.zeros((x.shape[1], len(a)))
    if kind == "linear":
        return np.tanh((x.T @ (decay ** np.arange(n - 1, -1, -1)[:, None])) * a)
    # Each reset contributes the rotation over its suffix.
    z = np.cumsum(x[::-1], 0)
    for start in range(0, n, 512):
        block = z[start : start + 512]
        ids = np.arange(start, start + len(block))[:, None]
        w = decay**ids * np.where(ids == n - 1, 1.0, 1 - decay)
        y += np.einsum("tbc,tc->bc", np.sin(block[:, :, None] * a), w)
    return y


@torch.no_grad()
def terminal(x, key, g, k, nets):
    """Use the original heads. Powers labelled half override just the fitted exponent."""
    n, batch = x.shape
    context = torch.zeros(1, 1, 5, dtype=torch.double)
    context[..., key] = 1
    context[..., -1] = 1 / n
    rates, gains, answers, params = [], [], {}, {}
    layout = []
    tags = []
    for name, net in nets.items():
        z = net.trunk(context)
        rate, gain = net.cell.map(net.norm(z)).flatten().chunk(2)
        rate = torch.nn.functional.softplus(rate).numpy()
        gain = gain.numpy()
        params[name + "_rate"] = rate
        params[name + "_gain"] = gain
        params[name + "_z"] = z.numpy()
        for tag, p in [(name, power(net))] + (
            [(name + "_half", 0.5)] if name.startswith("learn_") else []
        ):
            v = gain * effective(p, n)
            params[tag + "_effective"] = v
            if net.kind == "feedback":
                rates.extend(rate)
                gains.extend(v)
                layout.append((tag, net, z, len(v)))
            else:
                state = other(x, v, rate, net.kind)
                answers[tag] = net.head(z[0] + torch.from_numpy(state)).numpy()[:, 0]
    for name in MODELS[:5]:
        tag = "known_" + name
        rates.append(k)
        gains.append(g * effective(power(nets[name]), n))
        tags.append(tag)
    states = feedback(x, np.array(gains), np.array(rates))
    offset = 0
    for tag, net, z, width in layout:
        state = torch.from_numpy(states[:, offset : offset + width])
        answers[tag] = net.head(z[0] + state).numpy()[:, 0]
        offset += width
    for tag, result in zip(tags, states[:, offset:].T, strict=True):
        answers[tag] = result
    if n == 16:
        for name in ("learn_0", "learn_1"):
            np.testing.assert_array_equal(answers[name], answers[name + "_half"])
        for tag in tags:
            np.testing.assert_array_equal(answers[tag], answers[tags[0]])
    require(
        all(v.shape == (batch,) and np.isfinite(v).all() for v in answers.values()),
        "Bad predictions",
    )
    return answers, params


@torch.no_grad()
def verify(x, key, nets, answers):
    n, batch = x.shape
    data = torch.zeros(batch, n, 7, dtype=torch.double)
    data[..., key] = 1
    data[..., 4] = torch.from_numpy(x.T)
    data[..., 5] = data[..., 4] / math.sqrt(n)
    data[..., 6] = 1 / n
    errors = {}
    for name, net in nets.items():
        full = net(data)[:, -1, 0].numpy()
        errors[name] = float(abs(full - answers[name]).max())
        np.testing.assert_allclose(answers[name], full, rtol=1.0e-10, atol=2.0e-10)
    return errors


def intervals(rows):
    for task in dict.fromkeys(r["task"] for r in rows):
        for n in LENGTHS:
            for name in ("learn_0", "learn_1"):
                cases = [r for r in rows if r["task"] == task and r["n"] == n]
                left = {r["seed"]: r for r in cases if r["model"] == name}
                for control in ("late_feedback", name + "_half", name.replace("learn", "fixed")):
                    right = {r["seed"]: r for r in cases if r["model"] == control}
                    require(len(left) == 16 and left.keys() == right.keys(), "Incomplete pairing")
                    v = np.array([left[s]["rmse"] - right[s]["rmse"] for s in left])
                    radius = t.ppf(0.975, 15) * v.std(ddof=1) / 4
                    yield dict(
                        task=task,
                        n=n,
                        model=name,
                        control=control,
                        mean=v.mean(),
                        low=v.mean() - radius,
                        high=v.mean() + radius,
                        id_pairs=sum(left[s]["id_ok"] and right[s]["id_ok"] for s in left),
                    )


@torch.no_grad()
def run():
    configure()
    parent = ROOT / "results/local" / SOURCE
    meta, records = audit(parent)
    cfg = meta["config"]
    info = index(OUT / SOURCE / "report")
    require(
        info["id"] == meta["identity"]
        and info["replayed"] == info["complete"] == info["planned"] == 1792
        and info["max_abs"] == 0,
        "Missing verified fits",
    )
    require(meta["sources"] == source_hashes(cfg), "Different sources")
    by_key = {r["key"]: r for r in records}
    raw = ROOT / "results/local/innovation_length/raw"
    raw.mkdir(parents=True)
    files, rows, powers = {}, [], []
    for i, task in enumerate(cfg["tasks"]):
        k, values = SYSTEMS[task.removeprefix("evidence_")]
        key = int(np.argmax(np.abs(values)))
        g = values[key]
        for seed in cfg["seeds"]:
            nets = {}
            tags = {}
            for name in MODELS:
                r = by_key[f"{task}/{seed}/{name}"]
                require(r["status"] == "ok" and r["attempt"] == 1, "Expected first-attempt weights")
                path = parent / "trials" / r["key"] / "attempt-001/weights.pt"
                net = initialize(
                    TASKS[task], cfg["models"][name], cfg["training"]["width"], seed, "cpu"
                )
                net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                trained = power(net)
                nets[name] = net.eval().double()
                tags[name] = dict(
                    task=task, seed=seed, key=key, g=g, k=k, trial=r["trial"], id_ok=r["id_ok"]
                )
                powers.append(
                    tags[name]
                    | dict(model=name, native=trained, p=power(net), weights=file_hash(path))
                )
            for n in LENGTHS:
                rng = np.random.default_rng([27751, seed, i, n])
                noise = rng.normal(size=(n, 32))
                u = rng.random(noise.shape)
                sign = signals(u, k)
                x = noise + g / math.sqrt(n) * sign
                answers, params = terminal(x, key, g, k, nets)
                gaps = verify(x, key, nets, answers) if n <= 64 else {}
                target = answers["known_late_feedback"]
                for tag, pred in answers.items():
                    arm = tag.removeprefix("known_").removesuffix("_half")
                    p = 0.5 if tag.endswith("_half") else power(nets[arm])
                    rows.append(
                        tags[arm]
                        | dict(
                            n=n,
                            model=tag,
                            p=p,
                            scale=effective(p, n),
                            check=gaps.get(tag),
                            rmse=np.sqrt(np.mean((pred - target) ** 2)),
                            mse=np.mean((pred - sign[-1]) ** 2),
                            correlation=np.mean(pred * sign[-1]),
                            power=np.mean(pred**2),
                            zero=np.sqrt(np.mean(target**2)),
                        )
                    )
                path = raw / f"{task}_{seed}_{n}.npz"
                with path.open("xb") as f:
                    np.savez(f, x=x, noise=noise, u=u, sign=sign, **answers, **params)
                files["raw/" + path.name] = file_hash(path)
            print(task, seed, len(rows), flush=True)
    summary = list(intervals(rows))
    require(
        len(rows) == 6272 and len(powers) == 448 and len(files) == 448 and len(summary) == 168,
        "Incomplete long panel",
    )
    dest = OUT / "innovation_length"
    dest.mkdir()
    for name, group in (("scores", rows), ("powers", powers), ("intervals", summary)):
        path = dest / (name + ".csv")
        write_csv(path, group)
        files[path.name] = file_hash(path)
    note = "notes/innovation_length.md"
    write_json(
        dest / "manifest.json",
        dict(
            study=meta["identity"],
            files=files,
            source=file_hash(Path(__file__)),
            sources={p: file_hash(ROOT / p) for p in (note, "scripts/bridges.py")},
            replay=file_hash(OUT / SOURCE / "replay.json"),
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
