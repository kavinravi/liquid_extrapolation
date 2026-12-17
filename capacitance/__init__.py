"""In-context calibration of a voltage-dependent clock."""

from contextlib import contextmanager
from unittest.mock import patch

from extension import paths
from harness import TASKS
from src.tasks import DIMS
from study.models import CLOCK
from .data import Charge, TASK_NAMES, summarize
from .models import Graft as Graft, Flat as Flat, Baseline as Baseline


@contextmanager
def installed():
    tasks = {n: Charge(n, "paths", 6, 1, "long", "rmse", 0.1) for n in TASK_NAMES}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (6, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 0.1 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield
