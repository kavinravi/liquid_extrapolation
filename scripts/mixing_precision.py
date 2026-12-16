"""How much do two batch sizes and two arithmetic precisions affect the same learned law?"""

import argparse
import json
from pathlib import Path

import mpmath as mp
import numpy as np
import torch

import mixing as m
from mixing import models
from harness import TASKS
from harness.storage import open_bank, read_manifest, read_record, require
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure, file_hash

NAME = "mixing_precision"
PARENT = "mixing_replication"


def reference(net, x):
    w, b, v, a = [w.detach().numpy().astype(np.longdouble) for w in net.parameters()]
    v, a = v.reshape(4, 2, -1), a.reshape(4, 2)
    z = x[:, 0, :2].astype(np.longdouble)
    states = np.empty((len(x), x.shape[1], 2))
    norm = np.empty(x.shape[:2])
    p = np.tile(np.eye(2, dtype=np.longdouble), (len(x), 1, 1))
    row = np.arange(len(x))
    for n, t in enumerate(x.transpose(1, 0, 2)):
        k = t[:, 2:6].argmax(1)
        i = k // 2
        j = 1 - i
        c = np.cos(z[row, i])[:, None]
        s = np.sin(z[row, i])[:, None]
        h = c * w[:, 0] + s * w[:, 1] + b
        q = 1 / (1 + np.exp(-h))
        uv = t[:, 6:8].astype(np.longdouble) * t[:, -1:]
        coef = (v[k] * uv[..., None]).sum(1)
        z[row, j] += (coef * h * q).sum(1) + (a[k] * uv).sum(1)
        dh = c * w[:, 1] - s * w[:, 0]
        rate = (coef * q * (1 + h * (1 - q)) * dh).sum(1)
        p[row, j] += rate[:, None] * p[row, i]
        states[:, n] = z
        norm[:, n] = np.sqrt((p * p).sum((1, 2)))
    return states, norm


def accurate(net, x):
    with mp.workdps(70):
        w, b, v, a = [w.detach().numpy().tolist() for w in net.parameters()]
        z = list(map(mp.mpf, x[0, :2].tolist()))
        states = []
        for t in x:
            k = int(t[2:6].argmax())
            i = k // 2
            c, s = mp.cos(z[i]), mp.sin(z[i])
            h = [c * u + s * y + l0 for (u, y), l0 in zip(w, b, strict=True)]
            h = [l0 / (1 + mp.exp(-l0)) for l0 in h]
            for j in range(2 * k, 2 * k + 2):
                value = mp.fdot(h, v[j]) + a[j]
                z[1 - i] += float(t[6 + j % 2]) * float(t[-1]) * value
            states.append([float(v0) for v0 in z])
        return np.array(states)


def readout(x, states):
    return 2**0.5 * ((states + x[:, -1:, 10:11]).cos() * x[:, -1:, 8:10]).sum(-1)


def full(net, x, size):
    chunks = list(x.split(size))
    z = [net.states(t) for t in chunks]
    values = torch.cat([readout(t, v) for t, v in zip(chunks, z, strict=True)])
    return torch.cat(z).numpy(), values.numpy()


def audit(archive, root, study, seed, amp, failed):
    task = f"mixing_{amp}"
    key = f"{task}/{seed}/field"
    folder = root / "trials" / key / "attempt-001"
    rec = read_record(folder / "record.json")
    require(
        rec["key"] == key
        and rec["study"] == study
        and rec["attempt"] == 1
        and rec["status"] == ("failed" if key in failed else "ok"),
        "Wrong trial",
    )
    path = folder / "weights.pt"
    require(file_hash(path) == rec["files"]["weights.pt"], "Changed weight")
    net = models.model(TASKS[task], 32, "field").eval()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    bank = open_bank(root, rec["data"])
    x = bank["m96"][0]
    z, norm = reference(net, x.numpy())
    arrays = dict(ref=z, norm=norm)
    for bits in (32, 64):
        if bits == 64:
            net.double()
            x = x.double()
        for size in (128, 1):
            lab = f"b{size}_{bits}"
            arrays["states_" + lab], arrays[lab] = full(net, x, size)
        diff = arrays[f"states_b128_{bits}"] != arrays[f"states_b1_{bits}"]
        first = diff.any(-1)
        arrays[f"first_{bits}"] = np.where(first.any(1), first.argmax(1) + 1, 0)
    # The maximum discrepancy can occur before the final step.
    delta = abs(arrays["states_b128_64"] - arrays["states_b1_64"]).max((1, 2))
    idx = np.unique([delta.argmax(), norm.max(1).argmax()])
    checked = np.stack([accurate(net, x[i].numpy()) for i in idx])
    reference_error = abs(z[idx] - checked).max()
    arrays.update(checked=checked, checked_rows=idx)
    sensor = x.numpy()[:, -1, 8:11]
    y = 2**0.5 * (np.cos(z + sensor[:, None, 2:]) * sensor[:, None, :2]).sum(-1)
    arrays["pred_ref"] = y
    rows = []
    file = root / failed[key]["saved"] if key in failed else folder / "predictions.npz"
    require(
        file_hash(file)
        == (failed[key]["sha256"] if key in failed else rec["files"]["predictions.npz"]),
        "Changed predictions",
    )
    with np.load(file) as f:
        for split, n in m.LENGTHS.items():
            truth = bank[split][1][:, -1, 0].double().numpy()
            actual = f[split + "_32_full"] if key in failed else f[split][:, -1, 0]
            np.testing.assert_array_equal(arrays["b128_32"][:, n - 1], actual, strict=True)
            both = np.ones(len(x), bool)
            for bits, tol in ((32, 1e-4), (64, 1e-9)):
                a = arrays[f"b128_{bits}"][:, n - 1].astype(float)
                b = arrays[f"b1_{bits}"][:, n - 1].astype(float)
                both &= abs(a - b) > tol * (1 + abs(a))
            for bits in (32, 64):
                a = arrays[f"b128_{bits}"][:, n - 1].astype(float)
                b = arrays[f"b1_{bits}"][:, n - 1].astype(float)
                ref = y[:, n - 1]
                tol = 1e-4 if bits == 32 else 1e-9
                d = abs(a - b)
                first = arrays[f"first_{bits}"]

                def rms(v):
                    return np.sqrt(np.mean(v * v))

                rows.append(
                    dict(
                        seed=seed,
                        panel=amp,
                        original_failure=key in failed,
                        bits=bits,
                        length=n,
                        n=len(x),
                        state_drift=((first > 0) & (first <= n)).sum(),
                        shape_fail=(d > tol * (1 + abs(a))).sum(),
                        both=both.sum(),
                        first_step=(first == 1).sum(),
                        typical_log_norm=np.median(np.log(norm[:, n - 1])),
                        large=(d > 0.01).sum(),
                        difference=rms(d),
                        maximum=d.max(),
                        rmse=rms(a - truth),
                        solo_rmse=rms(b - truth),
                        ref_rmse=rms(ref - truth),
                        batch_vs_ref=rms(a - ref),
                        solo_vs_ref=rms(b - ref),
                        checked_max=reference_error,
                    )
                )
    archive.save(f"{amp}_{seed}", **arrays)
    return rows, file_hash(folder / "record.json")


@torch.inference_mode()
def run(worker, replay):
    base = OUT / PARENT
    root = LOCAL / PARENT
    meta = read_manifest(root)
    require(meta == json.loads((base / "plan.json").read_text()), "Study changed")
    study = meta["identity"]
    name = f"{NAME}/worker_{worker}"
    metadata = OUT / NAME / f"environment_{worker}.json"
    seeds = tuple(range(59101 + worker, 59133, 2))
    paths = [base / f"replay-{i}.json" for i in range(4)]
    failed = {v["key"]: v for p in paths for v in json.loads(p.read_text())["mixing_failures"]}
    require(len(failed) == 7, "Changed failure inventory")
    if not replay:
        metadata.parent.mkdir(exist_ok=True)
        with metadata.open("x") as f:
            json.dump(environment("cpu") | dict(seeds=seeds, mpmath=mp.__version__), f, indent=2)
    archive = Archive(name, replay)
    rows, hashes = [], {}
    for seed in seeds:
        for amp in m.AMPLITUDES:
            scores, sha = audit(archive, root, study, seed, amp, failed)
            hashes[f"{amp}_{seed}"] = sha
            rows.extend(scores)
        print(seed, len(rows), flush=True)
    sources = paths + [
        base / "plan.json",
        metadata,
        ROOT / f"notes/{NAME}.md",
        Path(__file__),
        Path(m.__file__),
        Path(models.__file__),
    ]
    archive.finish(dict(scores=rows), sources, study=study, field_records=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, required=True, choices=range(2))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    with m.installed():
        run(args.worker, args.replay)
