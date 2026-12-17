"""Reservoir workload from a port dictionary and an irregular event sequence."""

from contextlib import contextmanager
from unittest.mock import patch

from extension import paths
from harness import TASKS
from src.tasks import DIMS
from study.models import CLOCK
from .data import Buffer, DIM, TASK_NAMES, summarize
from .models import Graft as Graft, Direct as Direct, Baseline as Baseline


@contextmanager
def installed():
    tasks = {n: Buffer(n, "paths", DIM, 1, "order", "rmse", 0.225) for n in TASK_NAMES}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (DIM, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 0.225 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield
