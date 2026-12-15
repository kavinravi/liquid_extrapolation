"""Construct native baselines or a trusted local PyTorch plug-in without editing old studies."""

import importlib
import inspect
import re
from copy import deepcopy
from pathlib import Path

from torch import nn

from extension import composition, paths, structured
from extension.flow import PathModel
from src.models import CfC
from study.models import ARMS, FEEDBACK, Hybrid
from supplement import cells, circuit, transfer

from .tasks import get_task

# The unqualified names are matched full-context architectures in every family.
COMMON = ("swiglu", "gru", "cfc", "liquid", "affine", "delta")
ACTION_EXTRA = ("product", "bistable")
CELL_ARMS = (
    "point_elman",
    "point_lstm",
    "point_direct",
    "point_average",
    "point_multiply",
    "point_carry",
    "point_gate",
    "point_liquid",
    "win2_cfc",
    "win2_gru",
    "win2_direct",
    "win4_cfc",
    "win4_gru",
    "win4_direct",
    "token_direct",
)
BUILTINS = {
    "core": (*ARMS, *FEEDBACK, "liquid_const", "affine_const"),
    "actions": (
        "token_spiral",
        "token_pitchfork",
        "point_gru",
        "point_cfc",
        *(f"{v}_{c}" for v in ("point", "token") for c in ACTION_EXTRA),
        *CELL_ARMS,
    ),
    "transfer": ("point_cfc", "point_gru", "point_product", *CELL_ARMS),
    "measured": (
        "token_cubic",
        "token_spiral",
        "point_gru",
        "point_cfc",
        "point_spiral",
        "point_affine",
        "point_liquid",
        "delay_mlp",
        "tcn",
        "parallel_fir",
    ),
    "paths": (
        "token_spiral",
        "event_gru",
        "event_cfc",
        "event_liquid",
        "event_affine",
        "event_cubic",
        "event_pitchfork",
        "event_spiral",
        "point_affine",
        "point_spiral",
    ),
    "structured": (
        "token_spiral",
        "event_affine",
        "event_spiral",
        "event_liquid",
        "norm_spiral",
        "linear_affine",
        "linear_cubic",
        "linear_liquid",
        "linear_spiral",
        "linear_polar",
        "linear_damped",
        "local_spiral",
        "local_polar",
        "local_damped",
    ),
}


def available(task):
    task = get_task(task)
    return tuple(dict.fromkeys((*COMMON, *BUILTINS[task.family])))


def resolve(ref):
    if not isinstance(ref, str) or not re.fullmatch(
        r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", ref
    ):
        raise ValueError(f"Expected a local Python module:factory, got {ref!r}")
    module, attr = ref.split(":")
    fn = getattr(importlib.import_module(module), attr)
    if not callable(fn):
        raise TypeError(f"{ref} is not callable")
    return fn


def plugin_source(spec):
    ref = spec.get("factory") or spec.get("cell")
    if ref:
        fn = resolve(ref)
        return Path(inspect.getfile(fn)).resolve()


def normalize(spec):
    if isinstance(spec, str):
        spec = {"factory" if ":" in spec else "builtin": spec}
    if not isinstance(spec, dict):
        raise ValueError("Expected a model name or object")
    types = spec.keys() & {"factory", "builtin", "cell"}
    if len(types) != 1 or not isinstance(spec[next(iter(types))], str):
        raise ValueError("Supply exactly one builtin, factory or cell")
    allowed = types | {"checkpoint"}
    if "builtin" not in types:
        allowed.add("kwargs")
        if not isinstance(spec.get("kwargs", {}), dict):
            raise ValueError("kwargs must be an object")
    if "factory" not in types:
        allowed.update(("placement", "position"))
        if spec.get("placement", "last") not in ("first", "last", "both") or spec.get(
            "position", "alibi"
        ) not in ("alibi", "none"):
            raise ValueError("Invalid placement or position")
    if extra := spec.keys() - allowed:
        raise ValueError(f"Unsupported model fields {sorted(extra)}")
    return deepcopy(spec)


def validate_model(task, spec):
    if "builtin" in spec:
        name = spec["builtin"]
        if task.family != "core":
            name = name.removeprefix("token_") if name.removeprefix("token_") in COMMON else name
            if "position" in spec or "placement" in spec:
                raise ValueError("Native placement and position overrides require a core task")
        if name not in available(task):
            raise ValueError(f"{name!r} is unavailable for {task.name}. Choices: {available(task)}")
    elif plugin_source(spec) is None:
        raise ValueError("Expected a callable local plug-in")


class _TimedCell(CfC):
    """The frozen trunks dispatch raw dt to CfC subclasses. Register only the supplied cell."""

    def __init__(self, cell):
        nn.Module.__init__(self)
        if not isinstance(cell, nn.Module):
            raise TypeError("Cell factory must return an nn.Module")
        self.cell = cell

    def forward(self, x, dt):
        y = self.cell(x, dt)
        if (
            not isinstance(y, type(x))
            or y.shape != x.shape
            or y.device != x.device
            or y.dtype != x.dtype
        ):
            raise ValueError(
                "Cell must return the hidden tensor with unchanged shape, dtype and device"
            )
        return y


def build_model(task, spec, width):
    task, spec = get_task(task), normalize(spec)
    validate_model(task, spec)
    if type(width) is not int or width < 1:
        raise ValueError("Width must be positive")
    if "factory" in spec:
        model = resolve(spec["factory"])(task, width, **spec.get("kwargs", {}))
        if not isinstance(model, nn.Module):
            raise TypeError("Model factory must return an nn.Module")
        return model
    if width % 4:
        raise ValueError("The built-in attention trunks require a width divisible by four")
    place, position = spec.get("placement", "last"), spec.get("position", "alibi")
    name = spec.get("builtin", "swiglu")
    if task.family == "core":
        net = Hybrid(task.name, name, width, place, position)
    elif "cell" in spec:
        net = PathModel("token_swiglu", width, task.input_dim, task.output_dim)
        if position == "none":
            net.slopes.zero_()
    else:
        if name in COMMON:
            name = "token_" + name
        if task.family == "transfer":
            view, kind = name.split("_", 1)
            if view in ("win2", "win4"):
                return cells.Window(task.output_dim, width, kind, int(view[-1]))
            if kind in COMMON:
                return PathModel(name, width, task.input_dim, task.output_dim)
        modules = dict(
            actions=cells if name in CELL_ARMS else composition,
            transfer=transfer,
            measured=circuit,
            paths=paths,
            structured=structured,
        )
        return modules[task.family].model(
            name, dict(task=task.name.removeprefix("grid_"), width=width)
        )
    if "cell" in spec:
        make = resolve(spec["cell"])
        for slot in ("first", "last"):
            if place in (slot, "both"):
                cell = _TimedCell(make(width, **deepcopy(spec.get("kwargs", {}))))
                if slot == "last" and task.family != "core":
                    net.cell = cell
                else:
                    getattr(net, slot).sub = cell
    return net
