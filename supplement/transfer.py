"""New full group and vertex actions, paired dense and delayed single-label training."""

from itertools import permutations

import torch
from torch.nn import functional as F

from extension.composition import Product, summarize as action_scores
from extension.flow import STEP, PathModel
from supplement.cells import ProjectedLSTM, Update, Window

SOURCES = ("supplement/cells.py",)
SPACES = ("square8", "vertex8", "even12")
MOTIFS = ((0,), (1,), (2,), *permutations(range(3), 2), (0, 1, 2), (2, 0, 1), (2, 1, 0))


def actions(group):
    if group == "even12":
        elements = [
            p
            for p in permutations(range(4))
            if sum(x > y for i, x in enumerate(p) for y in p[i + 1 :]) % 2 == 0
        ]
        return torch.tensor(
            [
                [elements.index(tuple(g[i] for i in p)) for p in elements]
                for g in ((0, 1, 2, 3), (1, 2, 0, 3), (1, 0, 3, 2))
            ]
        )
    x = torch.arange(8)
    if group == "square8":
        k, s = x % 4, x // 4
        return torch.stack((x, 4 * s + (k + 1) % 4, 4 * (1 - s) + (-k) % 4))
    if group == "vertex8":
        return torch.stack((x, (x + 1) % 8, torch.where(x < 2, 1 - x, x)))
    raise ValueError(group)


def encode(table, start, word):
    n = table.shape[1]
    symbols = torch.cat((start[:, None], word + n), 1)
    x = torch.cat((F.one_hot(symbols, n + 3).float(), torch.full((*symbols.shape, 1), STEP)), -1)
    states = [start]
    for a in word.unbind(1):
        states.append(table[a, states[-1]])
    return x, torch.stack(states, 1)


def datasets(task, seed, train_size, eval_size):
    how, group = task.split("_")
    table = actions(group)
    n = table.shape[1]
    stream = 80_000_000 + 100 * seed + 10 * SPACES.index(group)

    def draw(size, length, index):
        rng = torch.Generator().manual_seed(stream + index)
        start = torch.randint(n, (size,), generator=rng)
        ops = (torch.randint(5, (size, length - 1), generator=rng) + 1) // 2
        return start, ops

    x, y = encode(table, *draw(train_size, 24, 0))
    if how == "single":
        rng = torch.Generator().manual_seed(stream + 2)
        pos = torch.randint(11, 24, (train_size, 1), generator=rng)
        y = y.masked_fill(pos != torch.arange(24), -100)
    elif how != "dense":
        raise ValueError(how)
    start, ops = draw(eval_size, 192, 1)
    prefix = ops[:, :23]
    spaced = torch.zeros_like(ops)
    spaced[:, torch.linspace(0, 190, 23).round().long()] = prefix
    repeated = torch.tensor([(m * 192)[:192] for m in MOTIFS])
    return {
        "train": (x, y),
        "id": encode(table, start, prefix),
        "act192": encode(table, start, ops),
        "end192": encode(table, start, F.pad(prefix, (0, 168))),
        "space192": encode(table, start, spaced),
        "periodic": encode(
            table, torch.arange(n).repeat_interleave(len(MOTIFS)), repeated.repeat(n, 1)
        ),
    }


def model(arm, cfg):
    _, group = cfg["task"].split("_")
    n, d = actions(group).shape[1], cfg["width"]
    view, kind = arm.split("_")
    if view == "win2":
        return Window(n, d, kind, 2)
    if kind in ("swiglu", "gru", "cfc"):
        return PathModel(arm, d, n + 4, n)
    if kind == "product":
        net = PathModel(view + "_delta", d, n + 4, n)
        net.cell = Product(d)
    else:
        net = PathModel(view + "_cfc", d, n + 4, n)
        net.cell = ProjectedLSTM(d) if kind == "lstm" else Update(d, kind)
    net.kind = kind
    return net


def summarize(predictions, targets):
    scores = action_scores(predictions, targets)
    ok = predictions["act192"].argmax(-1) == targets["act192"]
    for t in (24, 48, 96):
        scores["act192"][f"at{t}"] = ok[:, t - 1].mean()
    return scores
