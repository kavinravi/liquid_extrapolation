"""Development benchmarks only. Each task owns its data, output semantics and primary metric."""

import os
from dataclasses import dataclass

import torch

from extension import composition, measured, paths, structured
from extension.flow import STEP
from scripts.rewrites import continuations
from scripts.witnesses import words
from src.tasks import DIMS
from study import data
from study.models import CLOCK
from supplement import transfer


@dataclass(frozen=True)
class Task:
    name: str
    family: str
    input_dim: int
    output_dim: int
    primary: str
    metric: str
    dt_scale: float = STEP

    @property
    def classification(self):
        return self.metric == "final"

    @property
    def observed(self):
        """Number of leading features that must be replaced by predictions during rollout."""
        return self.output_dim if self.metric == "rollout" else 0

    @property
    def length(self):
        return measured.WINDOW if self.family == "measured" else 24

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        """Generate once on CPU. Never provide a target or seed to a model's forward pass."""
        if case_seed is None:
            case_seed = seed
        for value in (seed, case_seed):
            if type(value) is not int or not 0 <= value < 2**31:
                raise ValueError("Expected a nonnegative 31-bit seed")
        if (
            type(eval_size) is not int
            or eval_size < 2
            or type(train_size) is not int
            or train_size < 0
        ):
            raise ValueError("Expected eval_size >= 2 and train_size >= 0")
        if self.family == "measured":
            if not os.environ.get("PARWH_ZIP"):
                raise ValueError("Set PARWH_ZIP to the verified ParWHFiles.zip for parwh")
            if eval_size % 4 or eval_size > 992:
                raise ValueError("parwh needs eval_size divisible by four and at most 992")
        generators = dict(
            core=data,
            actions=composition,
            paths=paths,
            structured=structured,
            measured=measured,
            transfer=transfer,
        )
        native = self.name.removeprefix("grid_")
        generate = generators[self.family].datasets
        bank = generate(
            native, case_seed, max(1, train_size) if case_seed == seed else 1, eval_size
        )
        if case_seed != seed and train_size:
            bank["train"] = generate(native, seed, train_size, 4)["train"]
        if not train_size:
            del bank["train"]
        if self.family == "actions":
            bank["motifs"] = words(native)
            x, y = (v[:128] for v in bank["id"])
            for name, (tail, labels) in continuations(native, y[:, -1], case_seed).items():
                bank["rewrite_" + name] = (torch.cat((x, tail), 1), torch.cat((y, labels), 1))
        return bank


def catalog():
    for name, (features, outputs) in DIMS.items():
        metric = "final" if name == "register" else "rollout"
        yield Task(name, "core", features, outputs, data.PRIMARY[name], metric, CLOCK[name])
    for name, n in composition.SIZES.items():
        yield Task(name, "actions", n + 4, n, "act192", "final")
    for name in paths.SYSTEMS:
        yield Task("grid_" + name, "paths", 3, 1, "x8", "rmse")
    for name in structured.SYSTEMS:
        for prefix in ("", "hold_"):
            yield Task(prefix + name, "structured", 3, 1, "x8", "rmse")
    for group in transfer.SPACES:
        n = transfer.actions(group).shape[1]
        for how in ("dense", "single"):
            yield Task(how + "_" + group, "transfer", n + 4, n, "act192", "final")
    yield Task("parwh", "measured", 2, 1, "a5", "rmse")


TASKS = {t.name: t for t in catalog()}


def get_task(name):
    if isinstance(name, Task):
        return name
    if name not in TASKS:
        raise ValueError(f"Unknown development task {name!r}. See python -m harness list")
    return TASKS[name]


def validate_bank(task, bank):
    """Validate paired inputs as well as labels before interpreting shift comparisons."""
    if not {"id", task.primary} <= bank.keys() or {"h1", "h2"} & bank.keys():
        raise ValueError("Expected the development ID and primary conditions only")
    for name, (x, y) in bank.items():
        if (
            x.ndim != 3
            or x.shape[-1] != task.input_dim
            or x.dtype != torch.float32
            or x.device.type != "cpu"
            or y.device.type != "cpu"
            or x.shape[:2] != y.shape[:2]
            or not len(x)
            or not x.isfinite().all()
            or (x[..., -1] < 0).any()
        ):
            raise ValueError(f"Invalid {task.name} input or target alignment in {name}")
        if task.classification:
            masked = name == "train" and task.name.startswith("single_")
            if (
                y.ndim != 2
                or y.dtype != torch.long
                or not (((0 <= y) & (y < task.output_dim)) | ((y == -100) & masked)).all()
            ):
                raise ValueError(f"Invalid class labels in {name}")
            if masked and not ((y != -100).sum(1) == 1).all():
                raise ValueError("Expected one supervised label per training example")
        elif (
            y.ndim != 3
            or y.shape[-1] != task.output_dim
            or y.dtype != torch.float32
            or not y.isfinite().all()
        ):
            raise ValueError(f"Invalid targets in {name}")
        if task.observed and not torch.equal(x[:, 1:, : task.observed], y[:, :-1]):
            raise ValueError(
                f"Observed states and post-step labels are offset incorrectly in {name}"
            )
        if task.family in ("actions", "transfer") and name.startswith(("act", "end")):
            if any(
                not torch.equal(a[:, : task.length], b)
                for a, b in zip((x, y), bank["id"], strict=True)
            ):
                raise ValueError(f"Unmatched ID prefix in {name}")
    if task.family in ("paths", "structured"):
        for k, _, _, folds in paths.GRIDS:
            coarse, fine = bank[k][0], bank[k + "_fine"][0]
            if not torch.allclose(paths.subdivide(coarse, folds), fine, rtol=2e-7, atol=0):
                raise ValueError(f"Unmatched controls or intervals in {k}")
    if task.name == "register":
        a, b = bank["len64_g40"][0], bank["len64_g40_flip"][0]
        expected = a.clone()
        expected[:, -41, :2] = a[:, -41, :2].flip(-1)
        if not torch.equal(expected, b):
            raise ValueError("Invalid counterfactual input pair")
