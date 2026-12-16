"""Rebuild ML2 compute totals or read an in-progress ML2 study without inspecting losses."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import lzma
import math
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "telemetry"
SESSION = "2026-12-16T02:46:53+00:00"
CARD = "RTX PRO 6000 Blackwell"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def number(x):
    v = float(x)
    check(math.isfinite(v) and v >= 0, "Expected nonnegative finite telemetry")
    return v


def utc(s):
    q = datetime.fromisoformat(s)
    check(q.tzinfo is not None, "Timestamp without timezone")
    return q.astimezone(timezone.utc)


def load(p):
    raw = p.read_bytes()
    return lzma.decompress(raw) if p.suffix == ".xz" else raw


def read(p):
    return json.loads(load(p))


def write(name, rows):
    check(rows, "Missing telemetry")
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def times(records, shard="shard"):
    intervals = defaultdict(list)
    start, end = None, None
    total = train = evaluation = by_clock = 0.0
    missing = failures = trained = tokens = peak = 0
    for r in records:
        a, b = utc(r["start"]), utc(r["end"])
        interval = number((b - a).total_seconds())
        start = min(start or a, a)
        end = max(end or b, b)
        intervals[str(r.get(shard, 0))].append((a, b))
        t = number(r.get("train_s") or 0)
        e = number(r.get("eval_s") or 0)
        if r.get("total_s") in ("", None):
            missing += 1
            by_clock += interval
            duration = interval
        else:
            duration = number(r["total_s"])
        check(t + e <= duration + 0.001, "Overlapping trial phases")
        total += duration
        train += t
        evaluation += e
        if r.get("status", "ok") != "ok" or "error" in r:
            failures += 1
        else:
            if r.get("updates") not in ("", None):
                check((int(r["updates"]) > 0) == (t > 0), "Inconsistent training time")
            trained += int(t > 0)
        tokens += int(r.get("tokens") or 0)
        peak = max(
            peak, int(r.get("peak_bytes") or 0), int(r.get("train_peak_bytes") or 0)
        )
    check(start is not None, "No recorded trials")
    spans = 0.0
    for jobs in intervals.values():
        jobs.sort()
        check(
            all(x[1] <= y[0] for x, y in zip(jobs, jobs[1:])),
            "Repeated or overlapping trials",
        )
        spans += (jobs[-1][1] - jobs[0][0]).total_seconds()
    return dict(
        first=start.isoformat(),
        last=end.isoformat(),
        attempts=len(records),
        failed=failures,
        trained=trained,
        eval_only=len(records) - failures - trained,
        train_s=train,
        eval_s=evaluation,
        trial_s=total,
        timestamp_trials=missing,
        timestamp_s=by_clock,
        worker_span_s=spans,
        tokens=tokens,
        peak_mib=peak / 2**20,
    )


def replays(records):
    seconds = 0.0
    seen = set()
    count = 0
    for r in records:
        if r["device"] != "cuda":
            continue
        shard = r["shard"]
        check(shard not in seen and 0 <= shard < r["shards"], "Repeated replay worker")
        seen.add(shard)
        seconds += number(r["elapsed"])
        count += len(r["records"])
    return count, seconds


def study_times(source, study, trials, proofs, devices=None):
    t = times(trials)
    n, seconds = replays(proofs)
    groups = defaultdict(list)
    for trial in trials:
        label = trial["arm" if source == "original" else "model"]
        check(label, "Missing model label")
        groups[label].append(trial)
    models = []
    for label, jobs in sorted(groups.items()):
        m = times(jobs)
        params = [int(r["params"]) for r in jobs if r.get("params") not in ("", None)]
        ops = [
            int(r["forward_flops"])
            for r in jobs
            if r.get("forward_flops") not in ("", None)
        ]
        latency = [number(r["ms"]) for r in jobs if r.get("ms") not in ("", None)]
        check(all(x >= 0 for x in params + ops), "Negative cost")
        models.append(
            dict(
                source=source,
                study=study,
                model=label,
                attempts=m["attempts"],
                failed=m["failed"],
                trained=m["trained"],
                eval_only=m["eval_only"],
                train_s=m["train_s"],
                eval_s=m["eval_s"],
                trial_s=m["trial_s"],
                trial_h=m["trial_s"] / 3600,
                timestamp_trials=m["timestamp_trials"],
                tokens=m["tokens"],
                tokens_per_train_s=m["tokens"] / m["train_s"] if m["train_s"] else "",
                peak_mib=m["peak_mib"] or "",
                params_n=len(params),
                params_min=min(params, default=""),
                params_max=max(params, default=""),
                forward_flops_n=len(ops),
                forward_flops_min=min(ops, default=""),
                forward_flops_max=max(ops, default=""),
                latency_n=len(latency),
                median_forward_ms=median(latency) if latency else "",
            )
        )
    # Early studies could launch shard 0 on a different GPU or resume a shard.
    # Later launchers bind the CUDA index directly to the worker number.
    intervals = []
    for r in trials:
        shard = str(r.get("shard", 0))
        gpu = devices[shard]["gpu_index"] if devices else shard
        intervals.append((int(gpu), utc(r["start"]), utc(r["end"])))
    return dict(
        source=source,
        study=study,
        **t,
        models=models,
        intervals=intervals,
        replayed=n,
        replay_s=seconds,
        worker_h=(t["trial_s"] + seconds) / 3600,
    )


def old_records(folder):
    replay = read(folder / "replay.json.xz")
    for p in sorted(folder.glob("*.json.xz")):
        if p.name == "replay.json.xz":
            continue
        d = read(p)
        devices = d.get("devices", {"0": d.get("device")})
        for hw in devices.values():
            check(
                hw["device"] == "cuda"
                and CARD in hw["gpu"]
                and hw["host"] == "fowler-lpw-ml-2",
                "Wrong host",
            )
        name = p.name.removesuffix(".json.xz")
        yield study_times("original", name, d["runs"], [], devices)
    for name, r in replay.items():
        n, secs = replays(r)
        yield dict(
            source="verification",
            study=name,
            first="",
            last="",
            attempts=0,
            failed=0,
            trained=0,
            eval_only=0,
            train_s=0,
            eval_s=0,
            trial_s=0,
            timestamp_trials=0,
            timestamp_s=0,
            worker_span_s=0,
            tokens=0,
            peak_mib=0,
            replayed=n,
            replay_s=secs,
            worker_h=secs / 3600,
        )


def harness_times(folder, catalog=False):
    prefix = "catalog-" if catalog else ""
    study = read(folder / (prefix + "study.json"))
    suffix = ".xz" if catalog else ""
    file = (
        "attempts.csv"
        if (folder / (prefix + "attempts.csv" + suffix)).is_file()
        else "trials.csv"
    )
    data = load(folder / (prefix + file + suffix))
    if catalog and "v4" in folder.parts:
        # The first integration report predates per-table digests.
        expected = "acf3861bc89ec36e7f443e022e365bdbf83197bde1f8b0244ba06a68ff1c45d9"
    else:
        expected = study["files"][file]["sha256"]
    check(hashlib.sha256(data).hexdigest() == expected, "Changed trials")
    records = list(csv.DictReader(io.StringIO(data.decode())))
    check(
        all(
            r["device"] == "cuda" and r["study_id"] == study["identity"]
            for r in records
        ),
        "Mixed devices or studies",
    )
    if catalog:
        label = "catalog_v4" if "v4" in folder.parts else "catalog_v5"
        source = "integration"
        files = sorted(folder.glob("catalog-verify-*.json.xz"))
    else:
        receipt = read(folder.parent / "ml2.json")
        check(receipt["study"] == study["identity"], "Wrong study receipt")
        label = folder.parent.name
        source = "sweep"
        files = sorted(folder.parent.glob("replay-*.json"))
        for path in files:
            check(
                hashlib.sha256(load(path)).hexdigest()
                == receipt["verified_files"][path.name],
                "Changed replay",
            )
    result = study_times(source, label, records, [read(f) for f in files])
    check(
        result["attempts"] - result["failed"] == result["replayed"],
        "Incomplete replay coverage",
    )
    return result


def check_assignments(intervals):
    previous = {}
    for gpu, start, end in sorted(intervals):
        check(gpu in range(4), "Unexpected ML2 card")
        check(previous.get(gpu, start) <= start <= end, "Overlapping ML2 trials")
        previous[gpu] = end


def runs():
    folder = RESULTS / "study"
    rows = list(old_records(folder))
    rows.extend(
        harness_times(p.parent, True)
        for p in sorted((folder / "harness").rglob("catalog-study.json"))
        if p.parent.name == "ml2"
    )
    for p in sorted((RESULTS / "sweeps").glob("*/report/study.json")):
        if (p.parents[1] / "ml2.json").is_file():
            rows.append(harness_times(p.parent))
        else:
            with p.with_name("trials.csv").open() as f:
                check(
                    all(r["device"] == "cpu" for r in csv.DictReader(f)),
                    f"Missing ML2 receipt for {p}",
                )
    check(len({r["study"] for r in rows}) == len(rows), "Duplicate study")
    check_assignments(x for r in rows for x in r.get("intervals", []))
    return sorted(rows, key=lambda r: (r["first"], r["study"]))


def auxiliary(path):
    with path.open() as f:
        records = list(csv.DictReader(f))
    check(len(set(r["file"] for r in records)) == len(records), "Duplicate log")
    for r in records:
        check(re.fullmatch(r"[a-f0-9]{64}", r["sha256"]), "Bad log hash")
        r["seconds"] = number(
            (utc(r["last_write_utc"]) - utc(r["created_utc"])).total_seconds()
        )
    return records


def samples(path):
    cards = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            check(set((r["active"], r["shared"])) <= {"0", "1"}, "Bad ownership flag")
            gpu = int(r["gpu"])
            for key in (
                "elapsed_s",
                "power_w",
                "temp_c",
                "used_mib",
                "gpu_pct",
                "memory_pct",
                "sm_mhz",
            ):
                r[key] = number(r[key])
            r["energy_mj"] = int(r["energy_mj"])
            check(
                0 <= r["energy_mj"] and r["gpu_pct"] <= 100 and r["memory_pct"] <= 100,
                "Bad counters",
            )
            r["mine"] = r["active"] == "1" and r["shared"] == "0"
            cards[gpu].append(r)
    check(
        set(cards) == set(range(4)) and len({len(v) for v in cards.values()}) == 1,
        "Incomplete GPU snapshot",
    )
    rows = []
    for gpu, x in sorted(cards.items()):
        check(
            [r["utc"] for r in x] == [r["utc"] for r in cards[0]], "Unaligned samples"
        )
        seconds = busy = energy = 0
        gaps = 0
        windows = []
        for a, b in zip(x, x[1:]):
            dt = b["elapsed_s"] - a["elapsed_s"]
            de = b["energy_mj"] - a["energy_mj"]
            check(dt > 0 and de >= 0, "Timer or energy counter reset")
            left, right = utc(a["utc"]), utc(b["utc"])
            check(
                right > left and abs((right - left).total_seconds() - dt) < 0.01,
                "Board timestamps disagree with monotonic clock",
            )
            if dt > 25:
                gaps += 1
            elif a["mine"] and b["mine"]:
                windows.append((left, right))
                seconds += dt
                busy += dt * (a["gpu_pct"] + b["gpu_pct"]) / 2
                energy += de
        active = [r for r in x if r["mine"]]
        rows.append(
            dict(
                gpu=gpu,
                first=x[0]["utc"],
                last=x[-1]["utc"],
                samples=len(x),
                active=len(active),
                shared=sum(r["shared"] == "1" for r in x),
                gaps=gaps,
                windows=windows,
                covered_s=round(seconds, 3),
                board_kwh=energy / 3.6e9,
                mean_w=energy / 1000 / seconds if seconds else "",
                mean_gpu_pct=busy / seconds if seconds else "",
                peak_mib=max((r["used_mib"] for r in active), default=""),
                max_temp_c=max((r["temp_c"] for r in active), default=""),
            )
        )
    return rows


def live(path):
    manifest = read(path / "manifest.json")
    records = []
    trials = set()
    for p in sorted((path / "trials").glob("*/*/*/attempt-*/record.json")):
        content = p.read_bytes()
        r = json.loads(content)
        sha = r.pop("sha256")
        actual = hashlib.sha256(
            json.dumps(
                r, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        check(
            r["study"] == manifest["identity"]
            and sha == actual
            and r["hardware"]["device"] == "cuda",
            "Invalid live record",
        )
        records.append(r | {"shard": r["hardware"]["shard"]})
        trials.add(hashlib.sha256(content).hexdigest())
    if records:
        summary = times(records)
        proofs = [read(p) for p in sorted(path.glob("replay-*.json"))]
        seen = set()
        for proof in proofs:
            check(proof["device"] == "cuda", "Non-GPU replay")
            for entry in proof["records"]:
                key = entry["record"]
                check(key in trials and key not in seen, "Mismatched replay input")
                seen.add(key)
        replayed, elapsed = replays(proofs)
        summary.update(
            trial_h=summary["trial_s"] / 3600,
            replayed=replayed,
            replay_s=elapsed,
            worker_h=(summary["trial_s"] + elapsed) / 3600,
        )
        print(json.dumps(summary, indent=2))
    for phase in ("fit", "replay"):
        file = path.parents[1] / "logs" / f"{path.name}-{phase}.gpu.csv"
        if file.exists():
            x = samples(file)
            sec = sum(a["covered_s"] for a in x)
            kwh = sum(a["board_kwh"] for a in x)
            print(
                phase,
                x[0]["first"],
                x[0]["last"],
                round(sec / 3600, 4),
                "sampled GPU-h",
                round(kwh, 5),
                "board kWh",
            )


def hardware(studies):
    remaining = set((OUT / "samples").glob("*.csv"))
    for receipt in sorted((RESULTS / "sweeps").glob("*_telemetry_references.json")):
        name = receipt.name.removesuffix("_telemetry_references.json")
        check(name in studies, "Unknown hardware study")
        hashes = read(receipt)["public"]
        # No replay worker was launched for the all-failed validation attempt.
        for phase in ("fit",) if name == "early_serialization" else ("fit", "replay"):
            file = OUT / "samples" / f"{name}-{phase}.csv"
            check(
                file in remaining
                and hashlib.sha256(file.read_bytes()).hexdigest()
                == hashes.get(str(file.relative_to(ROOT))),
                "Missing or changed hardware data",
            )
            remaining.remove(file)
            for r in samples(file):
                yield dict(study=name, phase=phase, **r)
    check(not remaining, "Unverified hardware samples")


def reconcile(studies, usage):
    """Intersect exclusive board samples with attempts, without prorating energy."""
    trials = defaultdict(list)
    for study in studies:
        for gpu, a, b in study.pop("intervals", []):
            trials[gpu].append((a, b, study["study"]))
    check_assignments((r["gpu"], a, b) for r in usage for a, b in r["windows"])
    windows = defaultdict(list)
    for r in usage:
        r["trial_utc_s"] = r["overlap_utc_s"] = ""
        if r["phase"] == "fit":
            r["trial_utc_s"] = sum(
                (b - a).total_seconds()
                for a, b, name in trials[r["gpu"]]
                if name == r["study"]
            )
            r["overlap_utc_s"] = 0.0
        for a, b in r.pop("windows"):
            windows[r["gpu"]].append((a, b, r))
    for gpu, spans in windows.items():
        jobs = sorted(trials[gpu])
        i = 0
        for a, b, r in sorted(spans):
            while i < len(jobs) and jobs[i][1] <= a:
                i += 1
            j = i
            while j < len(jobs) and jobs[j][0] < b:
                start, end, study = jobs[j]
                check(
                    study == r["study"] and r["phase"] == "fit",
                    "Board window overlaps a different job",
                )
                r["overlap_utc_s"] += (min(end, b) - max(start, a)).total_seconds()
                j += 1


def report():
    raw = runs()
    extra = auxiliary(OUT / "auxiliary.csv")
    usage = list(hardware({r["study"] for r in raw}))
    reconcile(raw, usage)
    check(usage or not (OUT / "hardware.csv").exists(), "Missing telemetry history")
    models = [m for r in raw for m in r.pop("models", [])]
    for field in ("attempts", "failed", "trained", "eval_only"):
        check(
            sum(m[field] for m in models) == sum(r[field] for r in raw),
            f"Model and study counts differ for {field}",
        )
    check(
        math.isclose(
            math.fsum(m["trial_s"] for m in models),
            math.fsum(r["trial_s"] for r in raw),
        ),
        "Model times do not match study times",
    )
    write("studies.csv", raw)
    write("models.csv", models)
    if usage:
        write("hardware.csv", usage)
    aux = math.fsum(r["seconds"] for r in extra) / 3600
    recent_aux = (
        math.fsum(r["seconds"] for r in extra if utc(r["created_utc"]) >= utc(SESSION))
        / 3600
    )
    other_logs = {
        "Earlier sweeps": aux - recent_aux,
        "Current sweeps": recent_aux,
        "Total": aux,
    }
    groups = []
    for label, x in [
        ("Original experiments", [r for r in raw if r["source"] == "original"]),
        ("Original replays", [r for r in raw if r["source"] == "verification"]),
        ("Integration checks", [r for r in raw if r["source"] == "integration"]),
        (
            "Earlier sweeps",
            [r for r in raw if r["source"] == "sweep" and r["first"] < SESSION],
        ),
        (
            "Current sweeps",
            [r for r in raw if r["source"] == "sweep" and r["first"] >= SESSION],
        ),
        ("Total", raw),
    ]:

        def hours(field):
            return math.fsum(r[field] for r in x) / 3600

        names = {r["study"] for r in x}
        samples_in_group = [r for r in usage if r["study"] in names]
        covered = math.fsum(r["covered_s"] for r in samples_in_group)
        worker = hours("trial_s") + hours("replay_s")
        logs = other_logs.get(label, 0.0)
        groups.append(
            dict(
                scope=label,
                attempts=sum(r["attempts"] for r in x),
                failed=sum(r["failed"] for r in x),
                trained=sum(r["trained"] for r in x),
                eval_only=sum(r["eval_only"] for r in x),
                train_h=hours("train_s"),
                explicit_eval_h=hours("eval_s"),
                other_trial_h=hours("trial_s") - hours("train_s") - hours("eval_s"),
                replay_h=hours("replay_s"),
                worker_h=worker,
                span_with_replays_h=hours("worker_span_s") + hours("replay_s"),
                auxiliary_h=logs,
                estimate_h=worker + logs,
                covered_h=covered / 3600,
                board_kwh=(
                    math.fsum(r["board_kwh"] for r in samples_in_group)
                    if covered
                    else ""
                ),
            )
        )
    recent = groups[-2]
    last = max(raw, key=lambda r: r["last"])
    total = groups[-1]
    for field, value in total.items():
        if field != "scope":
            check(
                math.isclose(math.fsum(r[field] or 0 for r in groups[:-1]), value or 0),
                f"Unreconciled total for {field}",
            )
    write("totals.csv", groups)
    lines = [
        "# ML2 GPU usage",
        "",
        f"**{total['worker_h']:.3f} GPU-hours** recorded across {total['attempts']:,} attempts and their verification jobs. The latest checked export is `{last['study']}`. Its last trial ended {utc(last['last']).strftime('%Y-%m-%d %H:%M:%S UTC')}. Replay time is included.",
        "",
        f"Another {aux:.3f} GPU-hours are estimated from {len(extra)} separate benchmark and preflight logs. The combined estimate is **{total['estimate_h']:.3f} GPU-hours**. Active studies enter this table after their exports are checked.",
        "",
        f"Since {utc(SESSION).strftime('%Y-%m-%d %H:%M:%S UTC')}, the current sweeps account for **{recent['estimate_h']:.3f} GPU-hours** including {recent_aux:.3f} auxiliary hours. All trial intervals were checked for overlaps on each GPU.",
        "",
        "| Scope | Attempts | Trained | Eval only | Failed | Training h | Explicit eval h | Other trial h | Replay h | GPU-hours |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in groups:
        lines.append(
            "| {scope} | {attempts:,} | {trained:,} | {eval_only:,} | {failed:,} | {train_h:.3f} | {explicit_eval_h:.3f} | {other_trial_h:.3f} | {replay_h:.3f} | {worker_h:.3f} |".format(
                **r
            )
        )
    lines.extend(
        [
            "",
            "Trained and Eval only count successful trials with and without training, respectively. A failed attempt counts once even if it finished training. Phase hours include all attempts. Replays have their own timers.",
            "",
            "[Explore the ledger offline](usage.html) to compare costs or [find matching source versions](revisions.csv). The [version guide](../../notes/gpu_usage.md#which-version-produced-each-result) distinguishes earlier and later checkpoints from archive-only matches.",
            "",
            f"Counting each worker from first attempt start to last attempt end, including gaps within a shard, gives {total['span_with_replays_h']:.3f} GPU-hours with replay. This alternative excludes the separate benchmark logs. Never add it to the totals above.",
            "",
            f"[Model costs within each study](models.csv) cover {sum(r['tokens'] for r in models):,} reported training tokens. Replay and auxiliary time are separate. The model rows include failures and give training throughput and peak allocated memory where recorded. Forwards have {sum(r['latency_n'] for r in models):,} trial medians and {sum(r['forward_flops_n'] for r in models):,} counts of supported operations on a single ordinary example.",
            "",
        ]
    )
    if usage:
        covered = total["covered_h"] * 3600
        fitting = [r for r in usage if r["phase"] == "fit"]
        overlap = math.fsum(r["overlap_utc_s"] for r in fitting)
        elapsed = math.fsum(r["trial_utc_s"] for r in fitting)
        check(0 <= overlap <= elapsed + 1e-6 and elapsed > 0, "Missing fit intervals")
        power = total["board_kwh"]
        busy = math.fsum(
            r["covered_s"] * r["mean_gpu_pct"] for r in usage if r["covered_s"]
        )
        check(covered > 0, "No valid counter intervals")
        lines.extend(
            [
                "## Hardware samples",
                "",
                f"From {min(r['first'] for r in usage)[:19]} UTC, the checked samples cover **{covered / 3600:.3f} GPU-hours** with **{power:.3f} kWh** of board energy. Mean GPU utilization was {busy / covered:.1f}% and mean board power was {power * 3.6e6 / covered:.1f} W over those intervals. These windows overlap the jobs above.",
                "",
                f"The last sample was at {max(r['last'] for r in usage)[:19]} UTC. Across {sum(r['samples'] for r in usage):,} card readings, {sum(r['shared'] for r in usage):,} had another compute process present. There were {sum(r['gaps'] for r in usage):,} per-card gaps over 25 seconds. Shared intervals, intervals without our process and interrupted intervals are excluded from energy and utilization.",
                "",
                f"In studies with a board log, **{overlap / 3600:.3f} of {elapsed / 3600:.3f} GPU-hours** inside trial timestamps ({overlap / elapsed:.1%}) overlapped valid meter intervals on the same card. This includes evaluation within each trial. Meter windows also cover gaps between attempts and separate replays.",
                "",
                "| Study | Phase | Covered GPU-h | Board kWh | Mean GPU % | Mean W | Peak MiB | Max °C |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for study, phase in sorted({(r["study"], r["phase"]) for r in usage}):
            rows = [
                r
                for r in usage
                if r["study"] == study and r["phase"] == phase and r["covered_s"] > 0
            ]
            if rows:
                sec = sum(r["covered_s"] for r in rows)
                kwh = sum(r["board_kwh"] for r in rows)
                util = sum(r["covered_s"] * r["mean_gpu_pct"] for r in rows) / sec
                lines.append(
                    f"| {study} | {phase} | {sec / 3600:.3f} | {kwh:.3f} | {util:.1f} | {kwh * 3.6e6 / sec:.1f} | {max(r['peak_mib'] for r in rows):.0f} | {max(r['max_temp_c'] for r in rows):.0f} |"
                )
        lines.extend(
            ["", "[Per-card readings](hardware.csv) · [Raw samples](samples/)", ""]
        )
    lines.extend(
        [
            "[Accounting method and exclusions](../../notes/gpu_usage.md) · [Per study](studies.csv) · [Unrounded totals](totals.csv) · [Auxiliary log timestamps](auxiliary.csv)",
            "",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines))
    page = Path(__file__).with_name("usage_view.html").read_text()
    check(page.count("%%LEDGER%%") == 1, "Invalid usage template")
    data = dict(
        start=SESSION, totals=groups, studies=raw, models=models, hardware=usage
    )
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (OUT / "usage.html").write_text(page.replace("%%LEDGER%%", payload))
    print(lines[2], lines[4])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path)
    args = parser.parse_args()
    if args.live:
        live(args.live.resolve())
        return
    report()


if __name__ == "__main__":
    main()
