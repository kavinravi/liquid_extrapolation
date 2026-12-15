"""A cubic moment of two filtering likelihoods, evaluated without drawing any histories."""

from itertools import product
from math import fsum
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from harness.storage import require
from scripts.bridge_constant import CASES
from scripts.compare import write_csv
from scripts.path_likelihood import design
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

SIGNS = np.array([-1.0, 1.0])
ONES = np.ones(2)


def direction(b, plan):
    t = np.linspace(0, 1, b)
    s = t * (1 - t) * (1 - 2 * t)
    d = np.diff(s, append=0)
    U = plan["observed"]
    w = d - U @ (U.T @ d)
    return s, d, w / np.linalg.norm(w)


def limit(k, q, s, d):
    b = len(s)
    step = -2 * np.sqrt(q / b) * np.subtract.outer(s, s) / np.linalg.norm(d)
    c = k * k / (4 * b * b) * np.sum(np.tril(step) ** 3)
    L = np.zeros((5, 5))
    rate = 0.5 * k * np.array([[-1.0, 1.0], [1.0, -1.0]])
    L[:4, :4] = (
        np.kron(rate, np.eye(2)) + np.kron(np.eye(2), rate) + q * np.diag(np.kron(SIGNS, SIGNS))
    )
    L[1, -1] = 1.0
    L[-1, -1] = -(k + q)
    require(c > 0, "Wrong cubic direction")
    return c, 4 * c * expm(L)[:4, -1].mean()


def paths(b, m, k, q, plan):
    signs = np.array(list(product((-1, 1), repeat=b)))
    a = np.exp(-k / (m * b))
    p = -0.5 * np.expm1(-k / (m * b))
    transitions = np.where(signs[:, 1:] == signs[:, :-1], (1 + a) / 2, p).prod(1)
    end = signs[:, -1, None] == SIGNS
    start = np.where(signs[:, 0, None] == SIGNS, (1 + a) / 2, p)
    mass = transitions[:, None, None] * start[:, :, None] * end[:, None, :]
    index = np.arange(b)
    switches = np.where(index[None, :] < index[:, None], 1, -1) * np.sqrt(q / (m * b))
    common = plan["observed"] @ plan["transfer"] @ ONES
    means = np.vstack((-common, common, switches, -switches))
    weight = np.zeros((len(means), 2, 2))
    flip = -0.5 * np.expm1(-k / m)
    weight[0, 0, 0] = weight[1, 1, 1] = 1 - flip
    weight[2 : 2 + b, 1, 0] = weight[2 + b :, 0, 1] = flip / b
    totals = [[fsum(mass[:, i, j]) for j in range(2)] for i in range(2)]
    np.testing.assert_allclose(totals, weight.sum(0), atol=2e-14, rtol=0)
    return dict(v=signs * np.sqrt(q / (m * b)), u=means, pm=mass, pd=weight)


def tensors(v, u, pm, pd, w):
    # Reorder (old sign, new sign) pairs to get the transition on two simultaneous chains.
    def contract(kernel):
        a = pm.reshape(-1, 4).T @ kernel @ pd.reshape(-1, 4)
        return a.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)

    g = np.exp(v @ u.T)
    z = ((v @ w)[:, None] + u @ w) ** 3
    return contract(g), contract(g * z)


def evaluate(m, k, q, b):
    plan = design(m * b, k, q, m)
    s, d, w = direction(b, plan)
    c, asymptotic = limit(k, q, s, d)
    data = paths(b, m, k, q, plan)
    A, B = tensors(**data, w=w)
    matrix = np.block([[A, B], [np.zeros_like(A), A]])
    insertions = np.linalg.matrix_power(matrix, m)[:4, 4:]
    contrast = np.kron(SIGNS, ONES) - np.kron(ONES, SIGNS)
    moment = (insertions @ contrast).mean() / np.sqrt(m)
    row = dict(
        k=k,
        q=q,
        b=b,
        m=m,
        moment=moment,
        scaled=moment * m**3,
        c=c,
        limit=asymptotic,
        ratio=moment * m**3 / asymptotic,
    )
    return row, dict(**data, s=s, d=d, w=w, A=A, B=B, insertions=insertions)


def run():
    raw = ROOT / "results/local/one_change_cubic/raw"
    raw.mkdir(parents=True)
    files, rows = {}, []
    for k, q in CASES:
        for b in (4, 5, 8, 10):
            for i in range(4, 14):
                m = 2**i
                row, data = evaluate(m, k, q, b)
                require(
                    all(np.isfinite(v).all() for v in data.values()), "Nonfinite likelihood product"
                )
                path = raw / f"chain_{k}_{b}_{m}.npz"
                with path.open("xb") as f:
                    np.savez_compressed(f, **data)
                files["raw/" + path.name] = file_hash(path)
                rows.append(row)
    require(len(rows) == len(files) == 160, "Missing cubic moment")
    dest = OUT / "one_change_cubic"
    dest.mkdir()
    write_csv(dest / "scores.csv", rows)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    sources = (
        "scripts/path_likelihood.py",
        "scripts/signed_modes.py",
        "scripts/bridges.py",
        "scripts/bridge_constant.py",
        "notes/one_change_cubic.md",
    )
    write_json(
        dest / "manifest.json",
        dict(
            files=files,
            source=file_hash(Path(__file__)),
            sources={p: file_hash(ROOT / p) for p in sources},
        ),
    )


if __name__ == "__main__":
    run()
