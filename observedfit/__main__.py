"""Change only the training objective. Evaluation and replay always use the free rollout."""

from contextlib import contextmanager
from unittest.mock import patch

from exposure import installed as interval_tasks
from harness import runner
from harness.__main__ import main
from harness.evaluation import output
from study.run import token_loss

from . import Sensor


def training_prediction(model, x, task):
    if isinstance(model, Sensor) and model.training and model.objective != "roll":
        return lambda y: output(lambda a: model.supervised(a, y), x, task)
    return output(model, x, task)


def training_loss(prediction, y):
    return token_loss(prediction(y) if callable(prediction) else prediction, y)


@contextmanager
def installed():
    with (
        interval_tasks(),
        patch.object(runner, "output", training_prediction),
        patch.object(runner, "token_loss", training_loss),
    ):
        yield


if __name__ == "__main__":
    with installed():
        raise SystemExit(main())
