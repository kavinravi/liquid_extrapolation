"""Training-only recovery of angular laws and a quartic spring from rest."""

import json

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ellipj

from harness.storage import open_bank, read_record, require
from phase import LAWS
from scripts.compare import write_csv
from scripts.sweep_summary import index, OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def fit(first, y):
    u, h = first.astype(float).T
    cosine = 1 - y.astype(float) / u
    require((abs(cosine) < 1).all() and np.all(h > 0), "Need interior first turns")
    f = np.arccos(cosine) / h
    p = u * u
    a, b = np.linalg.lstsq(np.column_stack((np.ones(len(p)), p)), f, rcond=None)[0]
    history = {"frequency": f}

    def solve(name, residual, initial, bounds):
        log = []

        def fn(v):
            r = residual(*v)
            log.append([*v, np.mean(r * r)])
            return r

        sol = least_squares(fn, initial, bounds=bounds, ftol=1e-13, xtol=1e-13, gtol=1e-13)
        require(sol.success and np.isfinite(sol.x).all(), sol.message)
        history[name] = np.array(log)
        return tuple(sol.x)

    def spring(k, beta):
        d = k + beta * p
        return u * (1 - ellipj(h * np.sqrt(d), beta * p / (2 * d))[1]) - y

    rational = solve(
        "rational",
        lambda w, g, c: w + g * p / (1 + c * p) - f,
        [a, b, 0.5],
        ([-np.inf, -np.inf, 0.0], [np.inf, np.inf, 3.0]),
    )
    quartic = solve("quartic", spring, [1.0, 1.0], ([0.2, 0.0], [2.0, 5.0]))
    return {
        "constant": (f.mean(), 0.0, 0.0),
        "affine": (a, b, 0.0),
        "rational": rational,
        "quartic": quartic,
    }, history


def spring_step(q, v, h, k, beta):
    """Jacobi addition formula, independent of the simulator's phase inversion."""
    power = v * v + k * q * q + 0.5 * beta * q**4
    d = np.sqrt(k * k + 2 * beta * power)
    amp = np.sqrt(2 * power / (k + d))
    m = 0.5 * beta * amp * amp / d
    scale = np.where(amp == 0, 1.0, amp)
    c = q / scale
    f = np.sqrt(1 - m * (1 - c * c))
    s = -v / (scale * np.sqrt(d) * f)
    a, b, g, _ = ellipj(h * np.sqrt(d), m)
    den = 1 - m * (a * s) ** 2
    cosine = (c * b - s * a * f * g) / den
    sine = (s * b * g + a * c * f) / den
    dn = (f * g - m * s * a * c * b) / den
    return amp * cosine, -amp * np.sqrt(d) * sine * dn


def predict(x, params, rule):
    z = np.zeros(len(x), complex)
    proxy = np.zeros_like(z)
    y = np.empty(x.shape[:2])
    for j, (u, h) in enumerate(x.astype(float).transpose(1, 2, 0)):
        e = z - u
        if rule == "quartic":
            q, v = spring_step(e.real, e.imag, h, *params)
            z = u + q + 1j * v
        else:
            a, b, c = params
            if rule == "scan":
                r = proxy - u
                proxy = u + r * np.exp(1j * h * (a + b * u**2 / (1 + c * u**2)))
                p = abs(r) ** 2
            elif rule == "input":
                p = u**2
            elif rule == "energy":
                p = abs(e) ** 2
            else:
                raise ValueError(rule)
            z = u + e * np.exp(1j * h * (a + b * p / (1 + c * p)))
        y[:, j] = z.real
    require(np.isfinite(y).all(), "Nonfinite prediction")
    return y


def select(x, y):
    models, log = fit(x[:, 0], y[:, 0])
    risks = {}
    candidates = {}
    for name, params in models.items():
        rules = {"constant": ["energy"], "quartic": ["quartic"]}.get(
            name, ["energy", "input", "scan"]
        )
        for rule in rules:
            tag = name if len(rules) == 1 else name + "_" + rule
            q = log["train_" + tag] = predict(x, params, rule)
            risks[tag] = np.mean((y[:, 1:] - q[:, 1:]) ** 2)
            candidates[tag] = params, rule
    return candidates, risks, min(risks, key=risks.get), log


def main():
    root = ROOT / "results/local/phase_pilot"
    study = index(OUT / "phase_pilot/report")
    require(study["replayed"] == 100 and study["max_abs"] == 0, "Unverified pilot")
    raw = ROOT / "results/local/phase_identify/raw"
    raw.mkdir(parents=True)
    rows, files, banks = [], {}, {}
    commands = {}
    for law in LAWS:
        path = root / f"trials/phase_{law}/15061/token_gru/attempt-001/record.json"
        r = read_record(path)
        require(r["study"] == study["id"], "Unrelated bank")
        banks[law] = {k: v["key"] for k, v in r["data"].items()}
        data = open_bank(root, r["data"])
        x, y = (z.numpy().astype(float) for z in data["train"])
        candidates, risks, winner, arrays = select(x, y[..., 0])
        print(law, winner, candidates[winner], flush=True)
        for tag, (params, rule) in candidates.items():
            row = dict(
                law=law,
                model=tag,
                selected=tag == winner,
                params=json.dumps(params),
                train_rmse=np.sqrt(risks[tag]),
            )
            for name, (inputs, output) in data.items():
                if name == "train":
                    continue
                u = inputs.numpy()
                np.testing.assert_array_equal(commands.setdefault(name, u), u)
                estimated = arrays[name + "_" + tag] = predict(u, params, rule)
                delta = estimated - output[..., 0].numpy()
                row[name] = np.sqrt(np.mean(delta**2 if name == "id" else delta[:, -1] ** 2))
                if name == "id":
                    row["id_ok"] = row[name] < np.sqrt(np.mean(output.double().numpy() ** 2)) / 2
            rows.append(row)
        archive = raw / (law + ".npz")
        with archive.open("xb") as f:
            np.savez_compressed(f, **arrays)
        files["raw/" + archive.name] = file_hash(archive)
    dest = OUT / "phase_identify"
    dest.mkdir()
    write_csv(dest / "scores.csv", rows)
    write_json(dest / "inputs.json", banks)
    files.update({n: file_hash(dest / n) for n in ["scores.csv", "inputs.json"]})
    write_json(
        dest / "manifest.json",
        dict(
            study=study["id"],
            files=files,
            sources={
                s: file_hash(ROOT / s)
                for s in ["notes/phase_identify.md", "scripts/phase_identify.py"]
            },
        ),
    )


if __name__ == "__main__":
    main()
