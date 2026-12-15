"""Finite-state actions with matched identity padding, spacing and active composition."""

import torch
from torch import nn
from torch.nn import functional as F

from .flow import STEP, PathModel

SIZES = {"dihedral": 4, "permutation": 5}
LENGTHS = (48, 96, 192)


def update(task, state, action):
    # 0 is the identity. 1 rotates by one vertex. 2 reflects (D4) or swaps 0 and 1 (S5).
    alternate = (-state) % 4 if task == "dihedral" else torch.where(state < 2, 1 - state, state)
    return torch.where(
        action == 0, state, torch.where(action == 1, (state + 1) % SIZES[task], alternate)
    )


def encode(task, start, actions):
    n = SIZES[task]
    tokens = torch.cat((start[:, None], actions + n), dim=1)
    x = torch.cat((F.one_hot(tokens, n + 3).float(), torch.full((*tokens.shape, 1), STEP)), dim=-1)
    path = [start]
    for a in actions.unbind(1):
        path.append(update(task, path[-1], a))
    return x, torch.stack(path, 1)


def datasets(task, seed, train_size, eval_size):
    def draw(n, t, stream):
        g = torch.Generator().manual_seed(24_000_000 + 100 * seed + 10 * SIZES[task] + stream)
        start = torch.randint(SIZES[task], (n,), generator=g)
        acts = torch.randint(5, (n, t - 1), generator=g)
        return start, (acts + 1) // 2

    train = draw(train_size, 24, 0)
    start, events = draw(eval_size, max(LENGTHS), 1)
    prefix = events[:, :23]
    data = {"train": encode(task, *train), "id": encode(task, start, prefix)}
    for length in LENGTHS:
        spread = events.new_zeros((eval_size, length - 1))
        slots = torch.linspace(0, length - 2, 23).round().long()
        spread[:, slots] = prefix
        data[f"act{length}"] = encode(task, start, events[:, : length - 1])
        data[f"end{length}"] = encode(task, start, F.pad(prefix, (0, length - 24)))
        data[f"space{length}"] = encode(task, start, spread)
    return data


class Product(nn.Module):
    """Two generalized Householder updates per token, followed by a read (four heads)."""

    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, 5 * d)
        self.write = nn.Linear(d, 8)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        q, k1, v1, k2, v2 = self.proj(x).unflatten(-1, (5, 4, -1)).unbind(2)
        q, k1, k2 = (F.normalize(v, dim=-1) for v in (q, k1, k2))
        beta = (2 * self.write(x).sigmoid()).unflatten(-1, (2, 4, 1, 1))
        state = x.new_zeros(len(x), 4, q.size(-1), q.size(-1))
        result = []
        for t in range(x.size(1)):
            for j, (k, v) in enumerate(((k1, v1), (k2, v2))):
                key = k[:, t].unsqueeze(-1)
                error = v[:, t].unsqueeze(-2) - key.transpose(-1, -2) @ state
                state = state + beta[:, t, j] * key * error
            result.append((q[:, t].unsqueeze(-2) @ state).flatten(1))
        return self.out(torch.stack(result, 1))


class Bistable(nn.Module):
    """Neuromodulated bistable update with a two-layer drive."""

    def __init__(self, d):
        super().__init__()
        self.gates = nn.Linear(2 * d, 2 * d)
        self.drive = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, x):
        state = torch.zeros_like(x[:, 0])
        result = []
        for z, u in zip(x.unbind(1), self.drive(x).unbind(1), strict=True):
            a, c = self.gates(torch.cat((z, state), -1)).chunk(2, -1)
            target = (u + (1 + a.tanh()) * state).tanh()
            state = target + c.sigmoid() * (state - target)
            result.append(state)
        return torch.stack(result, 1)


def model(arm, cfg):
    task, d = cfg["task"], cfg["width"]
    n = SIZES[task]
    view, kind = arm.split("_", 1)
    added = {"product": Product, "bistable": Bistable}
    init = view + "_delta" if kind in added else arm
    net = PathModel(init, d, n + 4, n)
    if kind in added:
        net.cell = added[kind](d)
        net.kind = kind
    return net


def summarize(predictions, targets):
    scores = {}
    for name, y in targets.items():
        output = predictions[name]
        if output.shape[:2] != y.shape:
            raise ValueError("Wrong prefix dimension")
        ok = output.argmax(-1) == y
        scores[name] = dict(
            final=ok[:, -1].mean(),
            all=ok.mean(),
            exact=ok.all(1).mean(),
            correct_given_prefix=ok[ok[:, 23], -1].mean() if ok[:, 23].any() else 0.0,
            prefix_count=int(ok[:, 23].sum()),
        )
    return scores
