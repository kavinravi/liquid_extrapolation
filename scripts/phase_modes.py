"""Extract the final oscillatory modes and measure a true-frequency intervention."""

import json
from unittest.mock import patch

import numpy as np
import torch

from harness import TASKS
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from phase import OMEGA, SLOPE, installed
from phase.models import integrate, energy
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


@torch.no_grad()
def modes(net, x):
    calls = []

    def capture(c, w, g, dt, rule, saturation=0.0):
        result = integrate(c, w, g, dt, rule, saturation)
        calls.append((c, w, g, dt, rule, saturation, result))
        return result

    with patch("phase.models.integrate", capture):
        expected = net(x)[:, -1, 0].numpy()
    c, w, g, dt, rule, k, state = calls[-1]
    center = c[:, -1]
    previous = state[:, -2]
    if rule == "input":
        p = center.square()
    else:
        p = energy(previous if rule == "energy" else calls[0][-1][:, -2], center)
    rate = (w[:, -1] + g[:, -1] * p / (1 + k * p)).numpy()
    q, v = previous.chunk(2, -1)
    weight = [1.0, 0.0] if net.head is None else net.head.weight[0].numpy()
    u, b = np.split(np.array(weight), 2)
    a = (u - 1j * b) * ((q - center).numpy() + 1j * v.numpy())
    offset = center.numpy() @ u
    amps = np.column_stack((offset, a))
    freqs = np.column_stack((np.zeros(len(x)), rate))
    actual = signal(amps, freqs, dt[:, -1].numpy())
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)
    return amps, freqs


def signal(a, w, t):
    return (a * np.exp(1j * w * t)).real.sum(-1)


def target(law, x):
    z = np.zeros(len(x), complex)
    for c, t in x.numpy().transpose(1, 2, 0):
        e = z - c
        if law == "iso":
            f = np.full(len(z), np.pi / 3)
        elif law == "spin":
            f = OMEGA + SLOPE * abs(e) ** 2
        elif law == "soft":
            f = 0.83 + 1.65 * abs(e) ** 2 / (1 + 0.68 * abs(e) ** 2)
        else:
            raise ValueError(law)
        z = c + e * np.exp(1j * t * f)
    require((c == 0).all(), "Last command must be a free hold")
    return e, f


def power(a, w, left, right):
    """Time mean square of the real part of each row of a complex exponential sum."""

    def kernel(v):
        return np.exp(0.5j * (left + right) * v) * np.sinc(v * (right - left) / (2 * np.pi))

    h, w0 = a[:, :, None], w[:, :, None]
    plus = h * a[:, None, :] * kernel(w0 + w[:, None, :])
    minus = h * a[:, None, :].conj() * kernel(w0 - w[:, None, :])
    y = 0.5 * (plus + minus).real.sum((1, 2))
    require(np.isfinite(y).all() and y.min() > -1e-12, "Invalid mean square")
    return np.maximum(y, 0)


def run():
    configure()
    name = "phase_pilot"
    raw = ROOT / "results/local" / name
    dest = OUT / "phase_modes"
    local = ROOT / "results/local/phase_modes/raw"
    meta, records = audit(raw)
    require(all(r["status"] == "ok" for r in records), "Missing pilot trial")
    cfg = meta["config"]
    replay = OUT / name / "replay.json"
    evidence = json.loads(replay.read_text())
    require(
        {r["key"] for r in evidence["records"] if r["max_abs"] == 0} == {r["key"] for r in records},
        "Missing replay",
    )
    local.mkdir(parents=True)
    scores, files = [], {}
    for r in records:
        task, seed, arm = r["key"].split("/")
        law = task.removeprefix("phase_")
        if (
            law == "duff"
            or arm.split("_")[0] not in ("point", "event", "single", "rational", "bank")
            or arm in ("bank_mlp", "bank_square")
        ):
            continue
        folder = raw / "trials" / r["key"] / "attempt-001"
        data = open_bank(raw, {k: r["data"][k] for k in ("release", "change")})
        net = initialize(
            TASKS[task], cfg["models"][arm], cfg["training"]["width"], int(seed), "cpu"
        )
        net.load_state_dict(
            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        )
        net.eval().double()
        arrays = {}
        for split, (inputs, labels) in data.items():
            x = inputs.double()
            a, w = modes(net, x)
            z, f = target(law, x)
            t = x[:, -1, 1:].numpy()
            with np.load(folder / "predictions.npz", allow_pickle=False) as pred:
                difference = abs(signal(a, w, t) - pred[split][:, -1, 0]).max()
            np.testing.assert_allclose(
                signal(z[:, None], f[:, None], t), labels[:, -1, 0].numpy(), atol=1.2e-7, rtol=0
            )
            fixed = w.copy()
            fixed[:, 1:] = np.where(w[:, 1:] < 0, -1, 1) * f[:, None]
            delta = np.column_stack((a, -z))
            power_weights = abs(a[:, 1:]) ** 2
            gap = abs(w[:, 1:]) - f[:, None]
            for k, value in dict(
                amplitude=a,
                rate=w,
                truth=z,
                frequency=f,
                terminal_error=signal(a, w, t) - labels[:, -1, 0].numpy(),
            ).items():
                arrays[f"{split}_{k}"] = value
            for t0 in (2, 8, 32, 128):
                row = dict(
                    key=r["key"],
                    law=law,
                    model=arm,
                    split=split,
                    start=t0,
                    end=2 * t0,
                    id_ok=r["id_ok"],
                    saved_discrepancy=difference,
                    weighted_rate_rmse=np.sqrt(np.average(gap**2, weights=power_weights)),
                )
                for k, rate in (("original", w), ("oracle_rate", fixed)):
                    y = power(delta, np.column_stack((rate, f)), t0, 2 * t0)
                    arrays[f"{split}_{t0}_{k}"] = y
                    row[k] = np.sqrt(y.mean())
                scores.append(row)
        path = local / (r["trial"] + ".npz")
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        files["raw/" + path.name] = file_hash(path)
    require(len(scores) == 360, "Wrong study size")
    dest.mkdir()
    write_csv(dest / "scores.csv", scores)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(ROOT / "scripts/phase_modes.py"),
            study=meta["identity"],
            replay=file_hash(replay),
            files=files,
        ),
    )
    print(
        len(scores),
        "comparisons, maximum discrepancy with saved float32 predictions",
        max(r["saved_discrepancy"] for r in scores),
    )


if __name__ == "__main__":
    with installed():
        run()
