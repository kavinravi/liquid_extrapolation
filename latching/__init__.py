"""Long-pulse tests for an unknown mechanical response."""

from contextlib import contextmanager
from unittest.mock import patch

from extension import paths
from harness import TASKS
from src.tasks import DIMS
from study.models import CLOCK
from .data import Peak, TASK_NAMES, summarize
from .cells import Direct as Direct, Graft as Graft


@contextmanager
def installed():
    tasks = {n: Peak(n, "paths", 5, 1, "eight", "robust", 1.0) for n in TASK_NAMES}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (4, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 1.0 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield
