"""Fresh banks of weak observations, with a further sensor panel and a stronger lookup control."""

from contextlib import contextmanager
from unittest.mock import patch

import evidence
from evidence.models import Controller

NEW = (0.45, (-3.2, 0.3, -0.6, 1.6))


@contextmanager
def installed():
    with patch.dict(evidence.SYSTEMS, {"turn": NEW}), evidence.installed():
        yield


class Table(Controller):
    def coefficients(self, x):
        # The pilot's scale of four left gain estimates systematically short.
        return 16 * (x[..., :4] @ self.table)


def table(task, width, *, rule):
    if not isinstance(task, evidence.Filtering) or rule not in (
        "feedback",
        "bounded",
        "linear",
        "sum",
    ):
        raise ValueError("Expected filter and an update rule")
    return Table(width, "table", rule)
