"""Change just the final transition of a trained interval Transformer on ML2."""

import argparse
from contextlib import ExitStack
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from harness import TASKS, build_model
from harness.plan import digest, source_hashes
from harness.storage import history, read_manifest, require
from stiction import installed
from stiction.cells import advance, carry
from study.run import configure, file_hash, put_data


NAME = "stick_pilot"
EXACT = ("adaptive", "viscous", "quadratic")
STEPPED = ("power", "liquid", "frozen", "power4", "liquid4", "frozen4")
CHANGES = ("swap", "remove", "freeze", "limit")
STEPS = (4, 32, 512)


def opposite(x):
    """Swap the signs in both the short pair and the long pair."""
    return x.reshape(2, 2, -1, *x.shape[1:]).flip(1).reshape_as(x)


def altered(h, c, a, b, t, rule, change):
    if change == "swap":
        return advance(opposite(h), c, a, b, t, rule)
    if change == "input":
        require(rule == "adaptive", "Input intervention is specific to Adaptive")
        return advance(h, c, a, b, t, "input")
    if rule == "adaptive":
        if change == "remove":
            return advance(h, c, a, b.clamp_min(0), t, rule)
        if change == "freeze":
            return advance(h, c, a, b, t, "frozen")
        radius = (-b).clamp_min(0) / a
    else:
        require(rule in ("viscous", "quadratic"), "No stopping interval")
        power = 1 if rule == "viscous" else 2
        radius = 0.65 * torch.sigmoid(b - 0.5)
        if change == "remove":
            return h - torch.expm1(-a * t) * (c - h)
        if change == "freeze":
            entry = a * (1 - (radius / torch.maximum(radius, (h - c).abs())) ** power)
            return h - torch.expm1(-entry * t) * (c - h)
    require(change == "limit", "Unknown intervention")
    return c + (h - c).clamp(-radius, radius)


def edit(change, which, states):
    def apply(c, a, b, dt, rule, steps):
        side = "first" if not states else "last"
        require(side not in states and steps == 1, "Unexpected branch order")
        h = carry(c[:, :-1], a[:, :-1], b[:, :-1], dt[:, :-1], rule)
        args = h[:, -1], c[:, -1], a[:, -1], b[:, -1], dt[:, -1], rule
        states[side] = args
        if side == which or which == "both":
            y = altered(*args, change)
        else:
            y = advance(*args)
        return torch.cat((h, y[:, None]), 1)

    return apply


def intervention(model, x, change, which):
    states = {}
    with patch("stiction.cells.carry", edit(change, which, states)):
        result = model(x)
    require(len(states) == 2, "Expected two liquid residual blocks")
    return result, states


def statistics(args):
    h, c, a, b, t, rule = args
    # Quartet ordering and identical commands make the coefficients common within pairs.
    for v in (c, a, b, t):
        torch.testing.assert_close(v, opposite(v), rtol=1e-5, atol=1e-6)
    radius = (
        (-b).clamp_min(0) / a if rule == "adaptive" else 0.65 * torch.sigmoid(b - 0.5)
    )
    arrived = advance(*args)
    projected = altered(*args, "limit")
    active = (h - c).abs() > radius

    def frac(x):
        return float(x.double().mean())

    def rms(x):
        return frac(x.double().square()) ** 0.5

    def distinct(x):
        return frac((x - opposite(x)).abs() > 1e-5)

    return dict(
        band=frac(radius > 0),
        motion=frac(active),
        changed=frac(active != opposite(active)),
        inside_pair=frac(~active & ~opposite(active)),
        incoming=distinct(h),
        lasting=distinct(projected),
        remaining=rms((arrived - projected).chunk(2)[1]),
        distance=rms(projected - opposite(projected)),
    )


def repeat_end(x, n):
    return torch.cat((x[:, :-1], x[:, -1:].expand(-1, n, -1)), 1)


def divided(forward, n):
    def run(local, context, dt):
        step = repeat_end(dt, n)
        step[:, -n:] /= n
        result = forward(repeat_end(local, n), repeat_end(context, n), step)
        return torch.cat((result[:, : local.size(1) - 1], result[:, -1:]), 1)

    return run


def refined(model, x, n):
    # The local keys and values make the final attention mass invariant under this split.
    net = model.model.encoder
    with ExitStack() as scope:
        for layer in (net.first, net.last):
            scope.enter_context(
                patch.object(layer.sub, "forward", divided(layer.sub.forward, n))
            )
        return model(x)


def variants(rule):
    yield "original", "both"
    if rule in EXACT:
        yield from product(CHANGES, ("first", "last", "both"))
        if rule == "adaptive":
            yield "input", "both"
    else:
        require(rule in STEPPED, "Unsupported rule")
        for n in STEPS:
            yield "split" + str(n), "both"


@torch.inference_mode()
def probe(model, x, rule):
    original = model(x)[:, -1, 0]
    for change, where in variants(rule):
        stats = {}
        if change == "original":
            last = original
        elif rule in EXACT:
            values, states = intervention(model, x, change, where)
            last = values[:, -1, 0]
            if (change, where) == ("swap", "both"):
                stats = {k: statistics(args) for k, args in states.items()}
        else:
            n = int(change.removeprefix("split"))
            early, late = x.chunk(2)
            parts = [refined(model, b, n)[:, -1, 0] for b in late.split(128)]
            last = torch.cat([original[: len(early)], *parts])
        require(last.isfinite().all().item(), "Nonfinite intervention")
        yield change, where, last.numpy().copy(), stats


def extract(path, out, save):
    meta = read_manifest(path)
    cfg = meta["config"]
    require(source_hashes(cfg) == meta["sources"], "Source revision changed")
    fit = cfg["training"]
    rows = []
    values = []
    times = []
    for task, seed in product(cfg["tasks"], cfg["seeds"]):
        start = perf_counter()
        t = TASKS[task]
        bank = t.batches(
            seed,
            cfg["eval_size"],
            fit["batch_size"] * fit["steps"],
            case_seed=cfg["case_seed"],
        )
        x = bank["far"][0]
        with TemporaryDirectory(dir=out) as tmp:
            data = put_data(Path(tmp), bank)
        for rule in (*EXACT, *STEPPED):
            name = "interval_" + rule
            key = f"{task}/{seed}/{name}"
            d = path / "trials" / key
            (r,) = history(d, meta, key, data, bank)
            require(r["status"] == "ok", "Missing final weights")
            folder = d / "attempt-001"
            model = build_model(t, cfg["models"][name], fit["width"]).eval()
            model.load_state_dict(
                torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
            )
            with np.load(folder / "predictions.npz", allow_pickle=False) as src:
                expected = src["far"][:, -1, 0]
            for change, where, y, stats in probe(model, x, rule):
                drift = None
                if change == "original":
                    drift = float(np.max(np.abs(expected - y)))
                    require(drift < 2e-4, f"CPU drift {drift} for {key}")
                rows.append(
                    dict(
                        key=key,
                        change=change,
                        position=where,
                        trial=r["trial"],
                        drift=drift,
                        states=stats,
                    )
                )
                values.append(y)
        dt = perf_counter() - start
        print(task, seed, len(rows), round(dt, 3), flush=True)
        times.append(dt)
    panel = np.stack(values)
    file = out / (NAME + ".npy")
    if save:
        with file.open("xb") as f:
            np.save(f, panel, allow_pickle=False)
    np.testing.assert_array_equal(np.load(file, allow_pickle=False), panel, strict=True)
    info = dict(
        study=meta["identity"],
        code=file_hash(Path(__file__)),
        file=file_hash(file),
        rows=rows,
        keys=digest(rows),
    )
    receipt = file.with_suffix(".json")
    if save:
        with receipt.open("x") as f:
            json.dump(info | dict(seconds=times), f, allow_nan=False)
    saved = json.loads(receipt.read_text())
    watched = saved.pop("seconds")
    require(
        len(watched) == len(times) and min(watched) > 0 and info == saved,
        "Changed interventions",
    )
    print(panel.shape, file_hash(receipt))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--record", action="store_true")
    args = a.parse_args()
    if args.record:
        args.out.mkdir()
    configure()
    with installed():
        extract(args.root / NAME, args.out, args.record)
