"""Development-only splits. Identical tails separate sequence length and retention."""

import torch
from torch.nn.functional import one_hot

from src.tasks import CONDITIONS, generate

PRIMARY = {"register": "gap2", "pendulum": "k2", "switching": "dt2"}


def register_pair(n, seed):
    g = torch.Generator().manual_seed(8_000_001 + 100 * seed)
    prefix = torch.randint(10, (n, 64), generator=g)
    prefix[:, 0] %= 2
    distractors = torch.randint(2, 10, (n, 40), generator=g)
    write = torch.randint(2, (n, 1), generator=g)

    def encode(events):
        length = events.size(1)
        x = torch.cat((one_hot(events, 10).float(), torch.ones(n, length, 1)), -1)
        indices = ((events < 2) * torch.arange(length)).cummax(1).values
        return x, events.gather(1, indices)

    probes = {"iid64": encode(prefix)}
    for length, gap in ((24, 8), (64, 8), (64, 24), (64, 40)):
        previous = prefix[:, : length - gap - 1]
        events = torch.cat((previous, write, distractors[:, :gap]), 1)
        probes[f"len{length}_g{gap}"] = encode(events)
    counter = events.clone()
    counter[:, -41] = 1 - counter[:, -41]
    probes["len64_g40_flip"] = encode(counter)
    return probes


def datasets(task, seed, train_size, eval_size):
    data = {"train": generate(task, "train", train_size, seed)}
    for name in CONDITIONS[task]:
        data[name] = generate(task, name, min(eval_size, 32) if name == "long" else eval_size, seed)
    if task == "register":
        data.update(register_pair(eval_size, seed))
    return data
