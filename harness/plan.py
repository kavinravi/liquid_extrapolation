"""Validate all jobs before spending compute. Shard allocation is separate from scientific identity."""

import hashlib
import json
import math
import platform
import re
from dataclasses import asdict
from importlib.metadata import distributions
from pathlib import Path

import numpy as np
import torch

from extension.measured import SHA
from src.pilot import ROOT
from study.run import file_hash
from .models import normalize, plugin_source, validate_model
from .tasks import TASKS, get_task

DEFAULTS = dict(
    width=64, steps=512, warmup=32, batch_size=64, learning_rate=0.003, weight_decay=0.01, clip=1.0
)


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def integer(value, low=1):
    return type(value) is int and value >= low


def unique(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def load_config(path):
    return resolve_config(json.loads(Path(path).read_text(), object_pairs_hook=unique))


def resolve_config(raw):
    cfg = dict(eval_size=128, eval_batch=128, case_seed=None, baseline=None, extra_sources=[]) | raw
    required = {"tasks", "models", "seeds"}
    fields = required | {
        "training",
        "eval_size",
        "eval_batch",
        "case_seed",
        "baseline",
        "extra_sources",
    }
    if required - cfg.keys() or cfg.keys() - fields:
        raise ValueError(
            f"Missing or unknown fields {sorted((required - cfg.keys()) | (cfg.keys() - fields))}"
        )
    for field in ("tasks", "seeds"):
        vals = cfg[field]
        if not isinstance(vals, list) or not vals or len(vals) != len(set(vals)):
            raise ValueError(f"Provide distinct {field} as a nonempty list")
    if any(
        not integer(s, 0) or s >= 2**31
        for s in cfg["seeds"] + ([] if cfg["case_seed"] is None else [cfg["case_seed"]])
    ):
        raise ValueError("Seeds must be nonnegative 31-bit integers")
    if not integer(cfg["eval_size"], 2) or not integer(cfg["eval_batch"]):
        raise ValueError("Invalid evaluation sizes")
    if not isinstance(cfg["models"], dict) or not cfg["models"]:
        raise ValueError("Provide at least one named model")
    if cfg["baseline"] is not None and cfg["baseline"] not in cfg["models"]:
        raise ValueError("The baseline must name a configured model")
    if len(cfg["models"]) > 1 and cfg["baseline"] is None:
        raise ValueError("Name a baseline for paired comparisons")
    options = cfg.get("training", {})
    if not isinstance(options, dict) or options.keys() - DEFAULTS.keys():
        raise ValueError(f"Training fields are {list(DEFAULTS)}")
    fit = cfg["training"] = DEFAULTS | options
    if (
        any(not integer(fit[k]) for k in ("steps", "batch_size", "width", "warmup"))
        or fit["warmup"] >= fit["steps"]
    ):
        raise ValueError("Use positive integer sizes and 0 < warmup < steps")
    for k in ("learning_rate", "weight_decay", "clip"):
        if (
            type(fit[k]) not in (int, float)
            or not math.isfinite(fit[k])
            or fit[k] < 0
            or (k != "weight_decay" and not fit[k])
        ):
            raise ValueError(f"Invalid {k}")
    if not isinstance(cfg["extra_sources"], list) or any(
        not isinstance(name, str)
        or not name
        or Path(name).is_absolute()
        or not (ROOT / name).resolve().is_relative_to(ROOT)
        or not (ROOT / name).is_file()
        for name in cfg["extra_sources"]
    ):
        raise ValueError("extra_sources must be a list of project-relative source files")
    models = {}
    for name, s in cfg["models"].items():
        if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError(f"Unsafe model name {name!r}")
        spec = models[name] = normalize(s)
        if "factory" not in spec and fit["width"] % 4:
            raise ValueError("Native models require width divisible by four")
        for t in cfg["tasks"]:
            validate_model(get_task(t), spec)
        if "checkpoint" in spec:
            path = spec["checkpoint"]
            if (
                not isinstance(path, str)
                or not path
                or re.search("[{}]", path.replace("{task}", "").replace("{seed}", ""))
            ):
                raise ValueError("Use a checkpoint path with optional {task} and {seed} fields")
    cfg["models"] = models
    if "parwh" in cfg["tasks"]:
        if cfg["eval_size"] % 4 or cfg["eval_size"] > 992:
            raise ValueError("parwh requires eval_size divisible by four and at most 992")
        if fit["batch_size"] * fit["steps"] > 3 * 16 * (16384 - 512 - 64 + 1) and any(
            "checkpoint" not in x for x in models.values()
        ):
            raise ValueError("Too many parwh training windows")
    digest(cfg)
    return cfg


def source_hashes(cfg):
    paths = {
        f
        for pkg in ("src", "study", "extension", "supplement", "harness")
        for f in (ROOT / pkg).rglob("*.py")
    }
    paths.update(
        ROOT / "scripts" / f
        for f in (
            "rewrites.py",
            "witnesses.py",
            "certify.py",
            "certcheck.py",
            "study_audit.py",
            "compare.py",
            "recover.py",
            "continue_grid.py",
        )
    )
    paths.update([ROOT / "requirements.txt", ROOT / "notes/benchmark_protocol.md"])
    paths.update((ROOT / name).resolve() for name in cfg["extra_sources"])
    for spec in cfg["models"].values():
        p = plugin_source(spec)
        if p:
            paths.add(p)
            if p.is_relative_to(ROOT) and p.parent != ROOT:
                package = ROOT / p.relative_to(ROOT).parts[0]
                paths.update(f for f in package.rglob("*.py") if not f.is_symlink())
    return {
        str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): file_hash(p)
        for p in sorted(paths)
    }


def jobs(cfg):
    for name in cfg["tasks"]:
        for seed in cfg["seeds"]:
            for model in cfg["models"]:
                yield f"{name}/{seed}/{model}", name, seed, model


def checkpoint(spec, t, seed):
    return Path(spec["checkpoint"].format(task=t, seed=seed))


def manifest(cfg):
    weights = {
        k: file_hash(checkpoint(cfg["models"][m], t, s))
        for k, t, s, m in jobs(cfg)
        if "checkpoint" in cfg["models"][m]
    }
    body = dict(
        schema=2,
        config=cfg,
        checkpoints=weights,
        sources=source_hashes(cfg),
        tasks={n: asdict(TASKS[n]) for n in cfg["tasks"]},
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        packages=sorted({f"{dist.name}=={dist.version}" for dist in distributions()}),
        measurement=SHA if "parwh" in cfg["tasks"] else None,
    )
    return body | {"identity": digest(body)}


def assignment(task, seed, shards):
    # The whole paired block stays on a single worker.
    return int(digest([task, seed])[:16], 16) % shards


def describe(cfg):
    trained = loaded = tokens = 0
    fit = cfg["training"]
    for _, t, _, m in jobs(cfg):
        if "checkpoint" in cfg["models"][m]:
            loaded += 1
        else:
            trained += 1
            tokens += TASKS[t].length * fit["steps"] * fit["batch_size"]
    return dict(
        fits=trained,
        checkpoints=loaded,
        train_tokens=tokens,
        pairs=len(cfg["tasks"]) * len(cfg["seeds"]),
        tasks=cfg["tasks"],
        models=list(cfg["models"]),
        eval_size=cfg["eval_size"],
        case_seed=cfg["case_seed"],
    )
