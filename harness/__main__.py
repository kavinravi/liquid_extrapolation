"""Run from the project root with python -m harness."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .models import available
from .plan import describe, load_config, manifest
from .runner import check, run
from .storage import audit
from .tasks import TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="Show development tasks, shapes and compatible built-in models")
    for name, desc in [
        ("plan", "Validate a trusted JSON study and count work"),
        ("check", "Check shapes, causality and gradients at the first seed without training"),
        ("run", "Fit or load, predict and log"),
    ]:
        p = sub.add_parser(name, help=desc)
        p.add_argument("config", type=Path)
        if name in ("check", "run"):
            p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
        if name == "run":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--shard", type=int, default=0, help="Zero-based worker number")
            p.add_argument("--shards", type=int, default=1)
            p.add_argument(
                "--minutes", type=float, default=30, help="Check the time budget between trials"
            )
            p.add_argument(
                "--resume",
                action="store_true",
                help="Verify recorded attempts and continue missing work",
            )
            p.add_argument(
                "--retry-failed",
                action="store_true",
                help="Resume and retry completed failures once, retaining all earlier attempts",
            )
    for name, desc in [
        ("audit", "Verify saved data, traces, predictions and every score"),
        ("report", "Audit, then export per-seed and paired CSVs"),
    ]:
        p = sub.add_parser(name, help=desc)
        p.add_argument("root", type=Path)
        if name == "report":
            p.add_argument("--out", type=Path)
    p = sub.add_parser(
        "replay", help="Reload and compare saved models from a study or legacy archive"
    )
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument(
        "--config",
        type=Path,
        help="Original trusted config for harness studies. Omit for legacy archives",
    )
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--out", type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop("action")
    if action == "list":
        for t in TASKS.values():
            print(
                f"{t.name:20} {t.input_dim} -> {t.output_dim}  {t.primary}/{t.metric}   {', '.join(available(t))}"
            )
    elif action in ("run", "plan", "check"):
        cfg = load_config(args.pop("config"))
        if action == "plan":
            print(json.dumps(describe(cfg) | {"identity": manifest(cfg)["identity"]}, indent=2))
        elif action == "check":
            check(cfg, **args)
        else:
            root = args.pop("out")
            if run(cfg, root, **args):
                return 1
    elif action == "audit":
        meta, records = audit(**args)
        print(meta["identity"], dict(Counter(r["status"] for r in records)))
        if any(r["status"] != "ok" for r in records):
            return 1
    elif action == "report":
        from .report import report

        if not report(**args):
            return 1
    else:
        from .replay import replay_all

        if replay_all(**args):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
