"""Add the sparse-label experiments to the released evaluator in this process only."""

from dataclasses import dataclass

import torch

from harness import TASKS, Task
from harness.__main__ import main
from supplement.transfer import MOTIFS, actions, encode

# An alphabet of initial markers and three commands. Only a two-color observation is exposed.
WORLDS = {"echo8": (8, 76109), "echo12": (12, 58139), "echo16": (16, 38959), "erase12": (12, 62189)}
KNOWN = ("square8", "even12", "vertex8")


def machine(world):
    if world in KNOWN:
        table = actions(world)
        return table, torch.arange(table.size(1))
    n, seed = WORLDS[world]
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=g)
    cycle = torch.empty_like(order)
    cycle[order] = order.roll(-1)
    other = torch.randperm(n, generator=g)
    if world.startswith("erase"):
        other[: n // 2] = other[n // 2 :]
    color = torch.randperm(n, generator=g) % 2
    return torch.stack([torch.arange(n), cycle, other]), color


def stream(world, seed):
    return 209_000_000 + 100 * seed + 10 * (*KNOWN, *WORLDS).index(world)


def draw(n, length, states, seed):
    g = torch.Generator().manual_seed(seed)
    start = torch.randint(states, (n,), generator=g)
    word = (1 + torch.randint(5, (n, length - 1), generator=g)) // 2
    return start, word


def examples(world, scheme, size, seed):
    table, color = machine(world)
    offset = stream(world, seed)
    x, y = encode(table, *draw(size, 24, len(color), offset))
    y = color[y]
    if scheme == "dense":
        return x, y
    g = torch.Generator().manual_seed(offset + 2)
    rows = torch.arange(size)
    if scheme == "tail":
        end = torch.randint(11, 24, (size,), generator=g)
    elif scheme == "uniform":
        end = torch.randint(24, (size,), generator=g)
    elif scheme in ("staged", "mixed"):
        # The two schedules consist of exactly the same labeled examples, in different orders.
        cap = torch.tensor([2, 5, 12, 24])[(4 * rows) // size]
        end = (torch.rand(size, generator=g) * cap).long()
    else:
        raise ValueError(scheme)
    y = y.masked_fill(torch.arange(24) != end[:, None], -100)
    if scheme == "mixed":
        order = torch.randperm(size, generator=g)
        x, y = x[order], y[order]
    return x, y


@dataclass(frozen=True)
class SequenceTask(Task):
    world: str = ""
    scheme: str = ""

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if eval_size < 2 or train_size < 0:
            raise ValueError("Invalid sample count")
        table, color = machine(self.world)
        n = len(color)
        source = stream(self.world, seed if case_seed is None else case_seed)

        def batch(first, ops):
            x, y = encode(table, first, ops)
            return x, color[y]

        start, word = draw(eval_size, 192, n, source + 1)
        prefix = word[:, :23]
        spaced = torch.zeros_like(word)
        spaced[:, torch.linspace(0, 190, 23).round().long()] = prefix
        repeat = torch.tensor([(pattern * 192)[:191] for pattern in MOTIFS])
        bank = {"id": batch(start, prefix)}
        for length in (48, 96, 192):
            bank[f"act{length}"] = batch(start, word[:, : length - 1])
            bank[f"end{length}"] = batch(start, torch.nn.functional.pad(prefix, (0, length - 24)))
        bank["space192"] = batch(start, spaced)
        bank["periodic"] = batch(
            torch.arange(n).repeat_interleave(len(repeat)), repeat.repeat(n, 1)
        )
        if train_size:
            bank["train"] = examples(self.world, self.scheme, train_size, seed)
        return bank


def install():
    for world in (*KNOWN, *WORLDS):
        table, color = machine(world)
        for scheme in ("mixed", "staged", "uniform", "tail", "dense"):
            name = ("" if scheme == "dense" else "single_") + scheme + "_probe_" + world
            task = SequenceTask(
                name,
                "transfer",
                table.size(1) + 4,
                int(color.max()) + 1,
                "act192",
                "final",
                world=world,
                scheme=scheme,
            )
            if TASKS.setdefault(name, task) != task:
                raise ValueError(f"Name conflict for {name}")


if __name__ == "__main__":
    install()
    raise SystemExit(main())
