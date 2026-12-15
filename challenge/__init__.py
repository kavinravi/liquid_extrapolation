"""Leave one training seed out of the minimum-error bank on each sparse action law."""

import hashlib
import json
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from harness import TASKS
from research.evaluate import WORLDS, SequenceTask, machine
from supplement import transfer
from supplement.transfer import summarize as native_scores

CONDITIONS = ("target", "ordinary", "permuted", "relocated")


def controls(world, word):
    seed = hashlib.sha256(world.encode("ascii") + bytes(word)).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:16], "big"))
    commands = np.array(word[1:])
    ordinary = (rng.integers(5, size=len(commands)) + 1) // 2
    permuted = rng.permutation(commands)
    moved = np.zeros_like(commands)
    active = commands[commands != 0]
    moved[np.sort(rng.choice(len(commands), len(active), replace=False))] = active
    return [(word[0], *row) for row in (commands, ordinary, permuted, moved)]


def stress(world, seed):
    sources = json.loads(Path(__file__).with_name("minima.json").read_text())[world]
    words = {tuple(w) for s, bank in sources.items() if int(s) != seed for w in bank}
    groups = defaultdict(list)
    for word in sorted(words):
        groups[len(word)].extend(controls(world, word))
    table, color = machine(world)
    bank = {}
    for size, rows in sorted(groups.items()):
        codes = torch.tensor(rows)
        x, state = transfer.encode(table, codes[:, 0], codes[:, 1:])
        if not torch.equal(state[::4, -1], state[3::4, -1]):
            raise ValueError("Moving waits changed the terminal state")
        bank[f"stress{size}"] = x, color[state]
    return bank


class Challenge(SequenceTask):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        native = super().batches(seed, eval_size, train_size, case_seed=case_seed)
        return native | stress(self.world, seed)


def summarize(predictions, targets):
    native = {k: y for k, y in targets.items() if not k.startswith("stress")}
    result = native_scores({k: predictions[k] for k in native}, native)
    for key in sorted(targets.keys() - native.keys()):
        ok = predictions[key].argmax(-1) == targets[key]
        row = result[key] = dict(final=ok[:, -1].mean(), all=ok.mean(), exact=ok.all(1).mean())
        for i, condition in enumerate(CONDITIONS):
            row[condition] = ok[i::4, -1].mean()
    return result


@contextmanager
def installed():
    tasks = {}
    for world, (n, _) in WORLDS.items():
        for scheme in ("mixed", "staged"):
            key = f"single_challenge_{scheme}_probe_{world}"
            tasks[key] = Challenge(
                key, "transfer", n + 4, 2, "act192", "final", world=world, scheme=scheme
            )
    with patch.dict(TASKS, tasks, clear=True), patch.object(transfer, "summarize", summarize):
        yield
