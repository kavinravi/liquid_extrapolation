"""Training-only sensor and flip estimates with all outcomes retained."""

import json

import numpy as np
from scipy.optimize import brentq

from evidence import installed
from harness.storage import open_bank, read_record, read_manifest, require
from scripts.compare import write_csv
from scripts.evidence_scores import score
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import file_hash, write_json


def estimate(x, y, separate):
    """Least squares for the conditional mean. Equate observed and expected sign changes."""
    sensor = x[..., :4].argmax(-1)
    dt = x[..., -1].astype(float)
    signal = np.sqrt(dt) * x[..., 4] * y
    change = y[:, 1:] != y[:, :-1]

    def rate(mask):
        h = dt[:, 1:][mask]
        count = change[mask].sum()
        require(h.size and (h > 0).all() and 2 * count < h.size, "Flip rate has no finite solution")
        if count == 0:
            return 0.0
        return brentq(lambda k: (-0.5 * np.expm1(-k * h)).sum() - count, 0.0, 64 / h.min())

    values = np.zeros((4, 2))
    if not separate:
        values[:, 1] = rate(np.ones_like(change))
    for j in range(4):
        chosen = sensor == j
        require(chosen.any(), "Empty sensor")
        values[j, 0] = signal[chosen].sum() / dt[chosen].sum()
        if separate:
            values[j, 1] = rate(chosen[:, 1:])
    return values


def reference(x, values, rule):
    dt = x[..., -1].astype(float)
    params = values[x[..., :4].argmax(-1)]
    amount = np.sqrt(dt) * x[..., 4] * params[..., 0]
    decay = np.exp(-dt * params[..., 1])
    if rule == "sum":
        return np.tanh(amount.cumsum(1))[..., None]
    if rule not in ("feedback", "linear", "bounded"):
        raise ValueError(rule)
    plus, minus = np.full(len(x), 0.5), np.full(len(x), 0.5)
    h = np.zeros(len(x))
    out = []
    for v, a in zip(amount.T, decay.T, strict=True):
        if rule == "feedback":
            plus, minus = (
                ((1 + a) * plus + (1 - a) * minus) * np.exp(v),
                ((1 - a) * plus + (1 + a) * minus) * np.exp(-v),
            )
            total = plus + minus
            plus, minus = plus / total, minus / total
            h = plus - minus
        elif rule == "linear":
            h = a * h + v
        else:
            u = np.tanh(v)
            h = (1 - abs(u)) * a * h + u
        out.append(h)
    y = np.stack(out, axis=1)
    return (np.tanh(y) if rule == "linear" else y)[..., None]


def run(name):
    base = OUT / name
    source = OUT / (name + "_scores/manifest.json")
    meta = json.loads(source.read_text())
    evidence = index(base / "report")
    raw = ROOT / "results/local" / name
    study = read_manifest(raw)
    require(
        study["identity"] == meta["study"] == evidence["id"] and evidence["max_abs"] == 0,
        "Wrong parent",
    )
    cfg = study["config"]
    files, rows = {}, []
    folder = ROOT / "results/local" / (name + "_moments") / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    for task in cfg["tasks"]:
        for seed in cfg["seeds"]:
            arm = cfg["baseline"]
            record = read_record(
                raw / "trials" / task / str(seed) / arm / "attempt-001/record.json"
            )
            bank = open_bank(raw, record["data"])
            file = ROOT / "results/local" / (name + "_scores") / "raw" / f"{task}_{seed}.npz"
            require(file_hash(file) == meta["files"]["raw/" + file.name], "Wrong training bank")
            data = {}
            with np.load(file, allow_pickle=False) as f:
                truth = {k + "_sign": f[k + "_sign"] for k in bank}
                pairs = {k: f[k + "_pure"] for k in ("id", "weak", "mild")}
                truth.update({k + "_pure": x for k, x in pairs.items()})
            train, labels = bank["train"]
            np.testing.assert_array_equal(truth["train_sign"], labels[..., 0].numpy())
            for separate in (False, True):
                params = estimate(train.numpy(), truth["train_sign"], separate)
                for rule in ("feedback", "linear", "sum", "bounded"):
                    kind = ("by_key_" if separate else "shared_") + rule
                    if separate and rule == "sum":
                        continue
                    p = {
                        k: reference(x.numpy(), params, rule)
                        for k, (x, _) in bank.items()
                        if k != "train"
                    }
                    pure = {k: reference(x, params, rule) for k, x in pairs.items()}
                    data.update({kind + "_" + key: v for key, v in p.items()})
                    data.update({kind + "_pure_" + key: v for key, v in pure.items()})
                    rows.append(
                        dict(
                            task=task,
                            seed=seed,
                            model=kind,
                            coefficients=json.dumps(params.tolist()),
                            **score(p, bank, truth, pure),
                        )
                    )
            path = folder / file.name
            with path.open("xb") as h:
                np.savez_compressed(h, **data)
            files["raw/" + path.name] = file_hash(path)
    dest = OUT / (name + "_moments")
    dest.mkdir()
    write_csv(dest / "scores.csv", rows)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    sources = ("scripts/evidence_scores.py", str(source.relative_to(ROOT)))
    write_json(
        dest / "manifest.json",
        dict(
            study=evidence["id"],
            files=files,
            sources={k: file_hash(ROOT / k) for k in sources},
            source=file_hash(ROOT / "scripts/sign_moments.py"),
        ),
    )
    print(len(rows), "comparisons from", len(files) - 1, "draws")


if __name__ == "__main__":
    with installed():
        run("evidence_pilot")
