"""CPU-only telemetry checks. GPU and process discovery use fakes."""

import csv
import json

import pytest

from scripts import gpu_usage as g
from scripts import ml2_telemetry as meter


def test_totals_include_auxiliary_once_and_leave_unmetered_energy_blank(
    monkeypatch, tmp_path
):
    trial = dict(
        model="feed",
        start=g.SESSION,
        end="2026-12-16T02:47:03+00:00",
        total_s=10,
        train_s=6,
        eval_s=3,
        shard=0,
    )
    proofs = [dict(device="cuda", shard=0, shards=1, elapsed=2, records=[{}])]
    row = g.study_times("sweep", "test", [trial], proofs)
    logs = [
        dict(created_utc="2026-12-15T00:01:02+00:00", seconds=3),
        dict(created_utc=g.SESSION, seconds=5),
    ]
    samples = [
        dict(
            study="test",
            phase="fit",
            gpu=0,
            windows=[(g.utc(trial["start"]), g.utc("2026-12-16T02:47:00+00:00"))],
            covered_s=7,
            board_kwh=0.0002,
            mean_gpu_pct=25,
            first=trial["start"],
            last=trial["end"],
            samples=2,
            shared=0,
            gaps=0,
            peak_mib=2,
            max_temp_c=41,
        )
    ]
    monkeypatch.setattr(g, "OUT", tmp_path)
    monkeypatch.setattr(g, "runs", lambda: [row])
    monkeypatch.setattr(g, "auxiliary", lambda path: logs)
    monkeypatch.setattr(g, "hardware", lambda studies: samples)
    g.report()
    with (tmp_path / "totals.csv").open() as f:
        t = {r["scope"]: r for r in csv.DictReader(f)}
    assert t["Earlier sweeps"]["board_kwh"] == ""
    assert float(t["Current sweeps"]["estimate_h"]) == pytest.approx(17 / 3600)
    assert float(t["Total"]["estimate_h"]) == pytest.approx(20 / 3600)
    assert float(t["Total"]["covered_h"]) == pytest.approx(7 / 3600)
    assert float(t["Total"]["board_kwh"]) == 0.0002
    html = (tmp_path / "usage.html").read_text()
    payload = html.split('id="data">')[1].split("</script>")[0]
    data = json.loads(payload)
    assert data["totals"][-1]["estimate_h"] == float(t["Total"]["estimate_h"])
    assert data["studies"][0]["study"] == data["hardware"][0]["study"] == "test"
    assert data["hardware"][0]["trial_utc_s"] == 10
    assert data["hardware"][0]["overlap_utc_s"] == 7
    assert data["models"][0]["model"] == "feed"
    for key in ("totals", "studies", "models"):
        assert data[key][-1]["trained"] == 1 and data[key][-1]["eval_only"] == 0


def test_inference_and_failures_are_separate_from_successful_fits():
    row = dict(model="m", start=g.SESSION, end="2026-12-16T02:47:03+00:00", total_s=10)
    fit = dict(row, updates=2, train_s=8)
    result = g.study_times(
        "sweep",
        "mixed",
        [fit, dict(fit, status="failed", shard=1), dict(row, updates="0", shard=2)],
        [],
    )
    for item in (result, result["models"][0]):
        assert item["attempts"] == 3 and item["train_s"] == 16
        assert item["trained"] == item["eval_only"] == item["failed"] == 1
    with pytest.raises(ValueError, match="Inconsistent training time"):
        g.times([dict(fit, updates=0)])


def test_meter_overlap_handles_boundaries_gaps_and_wrong_jobs():
    def jobs():
        return [
            dict(
                study="one",
                intervals=[(0, t(2), t(12)), (0, t(16), t(19)), (1, t(1), t(2))],
            )
        ]

    def t(s):
        return g.utc(f"2026-12-16T01:00:{s:02d}+00:00")

    def part(phase="fit", name="one", gpu=0):
        return dict(
            phase=phase, study=name, gpu=gpu, windows=[(t(4), t(8)), (t(8), t(18))]
        )

    rows = [part(), part("replay", gpu=1)]
    g.reconcile(jobs(), rows)
    assert rows[0]["trial_utc_s"] == 13 and rows[0]["overlap_utc_s"] == 10
    assert rows[1]["overlap_utc_s"] == ""
    assert all("windows" not in r for r in rows)
    for other in [part("replay"), part(name="other")]:
        with pytest.raises(ValueError, match="different job"):
            g.reconcile(jobs(), [other])
    with pytest.raises(ValueError, match="Overlapping"):
        g.reconcile(jobs(), [part(), part()])


def test_rendered_worker_time_does_not_double_count_eval_or_repeated_wall_times():
    row = dict(
        model="feedback",
        start="2026-12-16T03:00:00+00:00",
        end="2026-12-16T03:00:10+00:00",
        total_s="9",
        train_s="7",
        eval_s="1",
        tokens="600",
        params="250",
        forward_flops="400",
        ms="0.5",
        shard=0,
        status="ok",
        peak_bytes=20 * 2**20,
    )
    second = row | dict(shard=1, params="260", forward_flops="420", ms=1.5)
    failed = dict(
        model="base",
        start="2026-12-16T03:00:15+00:00",
        end="2026-12-16T03:00:18+00:00",
        shard=1,
        status="failed",
        tokens="40",
    )
    replay = dict(shard=0, shards=1, elapsed=4, device="cuda", records=[{}, {}])
    d = g.study_times(
        "test", "sample", [row, second, failed], [replay, replay | dict(device="cpu")]
    )
    assert d["attempts"] == 3 and d["failed"] == 1
    assert d["worker_h"] == pytest.approx(25 / 3600)
    assert d["worker_span_s"] == 28
    assert d["tokens"] == 1240 and d["peak_mib"] == 20
    assert d["train_s"] == 14 and d["eval_s"] == 2 and d["timestamp_s"] == 3
    base, feedback = d["models"]
    assert base["failed"] == base["timestamp_trials"] == 1
    assert base["tokens_per_train_s"] == "" and base["peak_mib"] == ""
    assert feedback["trial_s"] == 18 and feedback["tokens_per_train_s"] == 1200 / 14
    assert feedback["model"] == "feedback" and feedback["peak_mib"] == 20
    assert feedback["latency_n"] == 2 and feedback["median_forward_ms"] == 1
    assert feedback["params_min"] == 250 and feedback["params_max"] == 260
    assert feedback["forward_flops_min"] == 400 and feedback["forward_flops_max"] == 420
    assert base["latency_n"] == base["forward_flops_n"] == base["params_n"] == 0
    assert (
        base["median_forward_ms"]
        == base["params_min"]
        == base["forward_flops_max"]
        == ""
    )
    with pytest.raises(ValueError, match="Negative cost"):
        g.study_times("sweep", "sample", [row | dict(params=-1)], [])
    assert sum(m["trial_s"] for m in d["models"]) == d["trial_s"]
    orig = g.study_times("original", "orig", [row | {"arm": "original-name"}], [])
    assert orig["models"][0]["model"] == "original-name"
    with pytest.raises(ValueError, match="overlap"):
        g.times([row, row])
    with pytest.raises(ValueError, match="Overlapping trial"):
        g.times([row | {"train_s": 9}])
    with pytest.raises(ValueError, match="Repeated replay"):
        g.replays([replay, replay])


def test_different_shard_names_can_refer_to_the_same_board():
    row = dict(
        arm="base",
        shard="0-resumed",
        start="2026-12-14T03:00:00+00:00",
        end="2026-12-14T03:00:10+00:00",
        total_s=9,
    )
    a = g.study_times("original", "a", [row], [], {"0-resumed": {"gpu_index": "3"}})
    b = g.study_times("sweep", "b", [dict(row, model="base", shard=3)], [])
    with pytest.raises(ValueError, match="Overlapping ML2"):
        g.check_assignments(a["intervals"] + b["intervals"])
    _, start, end = a["intervals"][0]
    g.check_assignments([(2, start, end), (3, end, end), (3, start, end)])
    with pytest.raises(ValueError, match="Unexpected ML2"):
        g.check_assignments([(4, start, end)])


def test_meter_tracks_descendants_without_logging_identifiers(monkeypatch):
    cards = [
        [
            str(i),
            f"UID-{i}",
            "NVIDIA RTX PRO 6000 Blackwell",
            "40",
            "3",
            "989",
            "140",
            "45",
            "2300",
        ]
        for i in range(4)
    ]
    owners = [["UID-0", "10"], ["UID-1", "10"], ["UID-1", "20"], ["UID-2", "20"]]
    monkeypatch.setattr(
        meter, "query", lambda q: cards if q.startswith("gpu=") else owners
    )
    monkeypatch.setattr(meter, "counter", lambda lib, u: 10000)
    monkeypatch.setattr(meter, "family", lambda pid: {pid, 10})
    sample = list(meter.snapshot(1, None, meter.time.monotonic(), {}))
    assert [(r[3], r[4]) for r in sample] == [(1, 0), (1, 1), (0, 1), (0, 0)]
    assert all(
        len(r) == len(meter.FIELDS) and r[-1] == 0 and "UID" not in str(r)
        for r in sample
    )
    cards[0][2] = "different hardware"
    with pytest.raises(RuntimeError):
        list(meter.snapshot(1, None, meter.time.monotonic(), {}))


def test_only_exclusive_contiguous_samples_count_and_energy_is_not_filled(tmp_path):
    path = tmp_path / "meter.csv"
    with path.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(meter.FIELDS)
        for j, t in enumerate([0, 10, 20, 30, 60]):
            for i in range(4):
                writer.writerow(
                    [
                        f"2026-12-16T03:0{t // 60}:{t % 60:02d}+00:00",
                        t,
                        i,
                        int(j != 2),
                        int(i == 1),
                        30 + 10 * j,
                        4,
                        300,
                        125,
                        45,
                        2100,
                        t * 120000,
                    ]
                )
    a, b, *_ = g.samples(path)
    assert a["covered_s"] == 10 and a["mean_gpu_pct"] == 35
    assert a["mean_w"] == 120 and a["board_kwh"] == pytest.approx(1.2e6 / 3.6e9)
    assert a["gaps"] == 1 and b["covered_s"] == 0 and b["mean_gpu_pct"] == ""
    original = path.read_text()
    path.write_text(original.replace("03:00:10", "03:00:11"))
    with pytest.raises(ValueError, match="monotonic"):
        g.samples(path)
    path.write_text(original.replace("1200000", "40000000"))
    with pytest.raises(ValueError, match="reset"):
        g.samples(path)


def test_live_validates_trial_without_exporting_model_results(tmp_path, capsys):
    d = tmp_path / "trials/t/s/m/attempt-001"
    d.mkdir(parents=True)
    (tmp_path / "manifest.json").write_text(json.dumps(dict(identity="i")))
    data = dict(
        hardware=dict(shard=0, device="cuda"),
        start="2026-12-16T01:00:00+00:00",
        end="2026-12-16T01:00:02+00:00",
        study="i",
        private_output="secret",
        total_s=2,
    )
    source = d / "record.json"
    sha = g.hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    source.write_text(json.dumps(data | dict(sha256=sha)))
    g.live(tmp_path)
    value = capsys.readouterr().out
    assert "secret" not in value and json.loads(value)["trial_s"] == 2
    entry = dict(record=g.hashlib.sha256(source.read_bytes()).hexdigest())
    proof = dict(device="cuda", shards=4, shard=1, elapsed=3, records=[entry])
    proof_file = tmp_path / "replay-1.json"
    proof_file.write_text(json.dumps(proof))
    g.live(tmp_path)
    v = json.loads(capsys.readouterr().out)
    assert v["replayed"] == 1 and v["replay_s"] == 3 and v["worker_h"] == 5 / 3600
    proof_file.write_text(json.dumps(proof | dict(records=[entry, entry])))
    with pytest.raises(ValueError, match="Mismatched replay"):
        g.live(tmp_path)
    source.write_text(json.dumps(data | dict(sha256=sha, total_s=3)))
    with pytest.raises(ValueError, match="Invalid live"):
        g.live(tmp_path)


def test_ledger_checks_both_phase_hashes_and_rejects_orphans(monkeypatch, tmp_path):
    root = tmp_path / "results"
    out = root / "telemetry"
    (out / "samples").mkdir(parents=True)
    (root / "sweeps").mkdir()
    monkeypatch.setattr(g, "ROOT", tmp_path)
    monkeypatch.setattr(g, "RESULTS", root)
    monkeypatch.setattr(g, "OUT", out)
    monkeypatch.setattr(g, "samples", lambda f: [dict(gpu=0)])
    hashes = {}
    for phase in ("fit", "replay"):
        p = out / "samples" / f"trial-{phase}.csv"
        p.write_text(phase)
        hashes[str(p.relative_to(tmp_path))] = g.hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
    with pytest.raises(ValueError, match="Unverified"):
        list(g.hardware({"trial"}))
    path = root / "sweeps/trial_telemetry_references.json"
    path.write_text(json.dumps(dict(public=hashes)))
    assert [r["phase"] for r in g.hardware({"trial"})] == ["fit", "replay"]
    p.write_text("changed")
    with pytest.raises(ValueError, match="changed hardware"):
        list(g.hardware({"trial"}))


def test_primary_time_and_replay_are_verified_separately(tmp_path):
    report = tmp_path / "report"
    report.mkdir()
    csv_input = b"study_id,device,status,start,end,total_s,train_s,eval_s,shard,model\nx,cuda,ok,2026-12-16T01:00:00+00:00,2026-12-16T01:00:04+00:00,4,3,1,0,base\n"
    (report / "attempts.csv").write_bytes(csv_input)
    (report / "study.json").write_text(
        json.dumps(
            dict(
                identity="x",
                files={
                    "attempts.csv": {"sha256": g.hashlib.sha256(csv_input).hexdigest()}
                },
            )
        )
    )
    replay = tmp_path / "replay-0.json"
    replay.write_text(
        json.dumps(dict(device="cuda", shard=0, shards=1, elapsed=5, records=[{}]))
    )
    (tmp_path / "ml2.json").write_text(
        json.dumps(
            dict(
                study="x",
                verified_files={
                    replay.name: g.hashlib.sha256(replay.read_bytes()).hexdigest()
                },
            )
        )
    )
    assert g.harness_times(report)["worker_h"] == 9 / 3600
    replay.write_text("{}")
    with pytest.raises(ValueError, match="Changed replay"):
        g.harness_times(report)
    (report / "attempts.csv").write_bytes(csv_input * 2)
    with pytest.raises(ValueError, match="Changed trials"):
        g.harness_times(report)


@pytest.mark.parametrize("flags,delay", [([], 10), (["--replay"], 2)])
def test_meter_cadence_and_stop(monkeypatch, tmp_path, flags, delay):
    import sys
    from types import SimpleNamespace

    out = tmp_path / "meter.csv"
    monkeypatch.setattr(sys, "argv", ["meter", "123", str(out), *flags])
    monkeypatch.setattr(meter.socket, "gethostname", lambda: "fowler-lpw-ml-2")
    fake = SimpleNamespace(nvmlInit_v2=lambda: 0, nvmlShutdown=lambda: 0)
    monkeypatch.setattr(meter.ctypes, "CDLL", lambda _: fake)
    starts = iter(["a", "a", "b"])
    monkeypatch.setattr(meter, "process", lambda pid: next(starts))
    monkeypatch.setattr(meter, "snapshot", lambda *args: [])
    sleeps = []
    monkeypatch.setattr(
        meter, "time", SimpleNamespace(monotonic=lambda: 0, sleep=sleeps.append)
    )
    meter.main()
    assert sleeps == [delay]
    assert out.read_text().splitlines() == [",".join(meter.FIELDS)]
