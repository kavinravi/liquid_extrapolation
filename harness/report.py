"""Paired development summaries. Positive contrasts favor the challenger for either metric direction."""

import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import t as student

from scripts.compare import effect, holm, write_csv
from study.run import file_hash, write_json
from .storage import audit, require
from .tasks import get_task


def paired(values):
    x = np.asarray(values, dtype=np.float64)
    if len(x) < 2:
        return {"n": len(x), "benefit": float(x.mean())} if len(x) else {"n": 0}
    if len(x) <= 16:
        return effect(x)
    # A fixed null draw keeps this tractable for large seed panels.
    rng = np.random.default_rng(41831)
    hits = 0
    for _ in range(100):
        flips = 2 * rng.integers(2, size=(1000, len(x)), dtype=np.int8) - 1
        hits += int((np.abs(flips @ x) + 1e-12 >= abs(x.sum())).sum())
    margin = student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return dict(
        n=len(x),
        benefit=x.mean(),
        low=x.mean() - margin,
        high=x.mean() + margin,
        wins=int((x > 0).sum()),
        ties=int((x == 0).sum()),
        p=(hits + 1) / 100001,
    )


def attempt_row(r):
    fields = (
        "primary",
        "id_ok",
        "degradation",
        "params",
        "forward_flops",
        "trainable",
        "train_s",
        "train_peak_bytes",
        "attempted",
        "updates",
        "observed_s",
        "tokens",
        "labels",
        "tok_s",
        "last_loss",
        "clips",
        "ms",
        "eval_s",
        "peak_bytes",
        "total_s",
        "trial",
        "attempt",
        "start",
        "end",
    )
    name, seed, model = r["key"].split("/")
    host = r.get("hardware", {})
    return dict(
        task=name,
        seed=int(seed),
        model=model,
        status=r["status"],
        shard=host.get("shard"),
        shards=host.get("shards"),
        device=host.get("device"),
        failure=r["error"].splitlines()[-1] if "error" in r else "",
        **{k: r[k] for k in fields if k in r},
    )


def reused_checkpoint(group):
    """Repeated evaluations of one supplied state dict are not independent training seeds."""
    loaded = [r for r in group.values() if r["status"] == "ok" and "input_checkpoint" in r]
    return len(loaded) > len({r["input_checkpoint"] for r in loaded}) or len(loaded) > len(
        {r["files"]["weights.pt"] for r in loaded}
    )


def summarize(meta, records):
    cfg = meta["config"]
    table = defaultdict(dict)
    trial_rows, attempts, metrics = [], [], []
    for r in records:
        name, seed, model = r["key"].split("/")
        table[name, model][int(seed)] = r
        tags = dict(task=name, seed=int(seed), model=model, status=r["status"])
        trial_rows.append(attempt_row(r))
        attempts.extend(attempt_row(v) for v in [*r.get("previous", []), r] if "attempt" in v)
        if r["status"] != "ok":
            continue
        for split, scores in r["metrics"].items():
            for k, v in scores.items():
                if k in ("correct_given_prefix", "prefix_count") and not split.startswith(
                    ("act", "end")
                ):
                    continue
                if k == "correct_given_prefix" and not scores["prefix_count"]:
                    continue
                metrics.append(tags | dict(split=split, metric=k, value=v))

    means, comparisons, pairs, curves = [], [], [], []
    for (task, arm), group in sorted(table.items()):
        t = get_task(task)
        ok = {s: r for s, r in group.items() if r["status"] == "ok"}
        vals = [r["primary"] for r in ok.values()]
        history = [v for r in group.values() for v in [*r.get("previous", []), r] if "attempt" in v]
        row = dict(
            task=task,
            model=arm,
            endpoint=f"{t.primary}/{t.metric}",
            direction="higher" if t.classification else "lower",
            planned=len(group),
            finished=len(ok),
            failed=sum(r["status"] == "failed" for r in group.values()),
            missing=sum(r["status"] == "missing" for r in group.values()),
            running=sum(r["status"] == "running" for r in group.values()),
            interrupted=sum(r["status"] == "interrupted" for r in group.values()),
            attempts=len(history),
            failed_attempts=sum(v["status"] == "failed" for v in history),
            interrupted_attempts=sum(v["status"] == "interrupted" for v in history),
            observed_tokens=sum(v.get("tokens", 0) for v in history),
            observed_updates=sum(v.get("updates", 0) for v in history),
            observed_train_s=sum(v.get("train_s", v.get("observed_s", 0)) for v in history),
            n_id=sum(r["id_ok"] for r in ok.values()),
        )
        reused = reused_checkpoint(group)
        if reused:
            row["reused_checkpoint"] = True
        if ok:
            row.update(
                id_mean=np.mean([r["metrics"]["id"][t.metric] for r in ok.values()]),
                mean=np.mean(vals),
                sd=np.std(vals, ddof=1) if len(vals) > 1 else None,
                degradation=np.mean([r["degradation"] for r in ok.values()]),
                ms=np.mean([r["ms"] for r in ok.values()]),
                params=np.mean([r["params"] for r in ok.values()]),
            )
            by_split = defaultdict(list)
            for r in ok.values():
                for split, values in r["metrics"].items():
                    if t.metric in values:
                        by_split[split].append(values[t.metric])
            for split, data in by_split.items():
                diff = np.mean(data) - row["id_mean"]
                curves.append(
                    dict(
                        task=task,
                        model=arm,
                        split=split,
                        metric=t.metric,
                        n=len(data),
                        planned=len(group),
                        n_id=row["n_id"],
                        mean=np.mean(data),
                        sd=np.std(data, ddof=1) if len(data) > 1 else None,
                        degradation=-diff if t.classification else diff,
                    )
                )
        means.append(row)
        baseline = cfg["baseline"]
        if not baseline or baseline == arm:
            continue
        ref = table[task, baseline]
        both = sorted(s for s in ok if ref[s]["status"] == "ok")
        signed = 1 if t.classification else -1
        diffs = [signed * (ok[s]["primary"] - ref[s]["primary"]) for s in both]
        complete = len(both) == len(group)
        qualified = [s for s in both if ok[s]["id_ok"] and ref[s]["id_ok"]]
        for s, benefit in zip(both, diffs, strict=True):
            pairs.append(
                dict(
                    task=task,
                    seed=s,
                    model=arm,
                    baseline=baseline,
                    joint_id=s in qualified,
                    model_primary=ok[s]["primary"],
                    baseline_primary=ref[s]["primary"],
                    benefit=benefit,
                    degradation_reduction=ref[s]["degradation"] - ok[s]["degradation"],
                )
            )
        retries = any(r.get("previous") for r in (*group.values(), *ref.values()))
        if reused or reused_checkpoint(ref):
            method = "descriptive"
            stats = {"n": len(both), "reused_checkpoint": True}
            if diffs:
                stats["benefit"] = float(np.mean(diffs))
        else:
            method = "exact" if len(both) <= 16 else "monte_carlo"
            stats = paired(diffs) if complete else {"n": len(both)}
        comparisons.append(
            dict(
                task=task,
                model=arm,
                baseline=baseline,
                complete=complete,
                all_id=complete and len(qualified) == len(both),
                joint_id=len(qualified),
                retried=retries,
                method=method,
                **stats,
            )
        )
    ready = all("p" in c and not c["retried"] for c in comparisons)
    if ready:
        holm(comparisons)
    for c in comparisons:
        c["family_complete"] = all(v["complete"] for v in comparisons)
        c["inference_ready"] = ready
        if not ready:
            c.pop("p", None)
    tables = {
        "trials": trial_rows,
        "attempts": attempts,
        "metrics": metrics,
        "summary": means,
        "paired": comparisons,
        "pairs": pairs,
        "curves": curves,
    }
    for rows in tables.values():
        for row in rows:
            row["study_id"] = meta["identity"]
    return tables


def shared_prefix(root, records, pairs):
    """Descriptive Act/End diagnostics on the identical rows both arms solved at token 24."""
    by_key = {r["key"]: r for r in records}

    def load(key):
        folder = Path(root) / "trials" / key / f"attempt-{by_key[key]['attempt']:03}"
        with np.load(folder / "cases.npz", allow_pickle=False) as data:
            return dict(data)

    rows = []
    for p in pairs:
        if get_task(p["task"]).family not in ("actions", "transfer"):
            continue
        base = f"{p['task']}/{p['seed']}/"
        a, b = load(base + p["model"]), load(base + p["baseline"])
        for key in a:
            if not key.endswith("_prefix"):
                continue
            split = key.removesuffix("_prefix")
            keep = a[key] & b[key]
            row = {k: p[k] for k in ("study_id", "task", "seed", "model", "baseline")}
            row.update(
                split=split,
                total=len(keep),
                model_n=int(a[key].sum()),
                baseline_n=int(b[key].sum()),
                joint_n=int(keep.sum()),
            )
            if keep.any():
                row.update(model_final=a[split][keep].mean(), baseline_final=b[split][keep].mean())
            rows.append(row)
    return rows


def report(root, out=None):
    meta, records = audit(root)
    tables = summarize(meta, records)
    tables["shared_prefix"] = shared_prefix(root, records, tables["pairs"])
    dest = Path(out or Path(root) / "report")
    dest.mkdir(exist_ok=True, parents=True)
    index = dest / "study.json"
    if index.exists():
        require(
            json.loads(index.read_text())["identity"] == meta["identity"],
            "Different report identity",
        )
    elif any(dest.iterdir()):
        raise ValueError("Choose an empty report directory")
    exported = {}
    with TemporaryDirectory(dir=dest) as tmp:
        for name, rows in tables.items():
            path = Path(tmp) / (name + ".csv")
            target = dest / path.name
            if rows:
                write_csv(path, rows)
            elif target.exists():
                # An incomplete rescan must not leave results from a previously complete report.
                with target.open() as old:
                    path.write_text(old.readline())
            else:
                continue
            exported[path.name] = dict(rows=len(rows), sha256=file_hash(path))
            path.replace(target)
    write_json(index, dict(identity=meta["identity"], config=meta["config"], files=exported))
    for r in tables["summary"]:
        counts = f"{r['finished']}/{r['planned']}"
        print(
            f"{r['task']:20} {r['model']:20} {r['endpoint']:16} {r.get('mean', float('nan')):.5g}  finished {counts}  ID pass {r['n_id']}"
        )
    return all(r["status"] == "ok" for r in records)
