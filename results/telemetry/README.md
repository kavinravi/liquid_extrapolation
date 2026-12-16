# ML2 GPU usage

**54.594 GPU-hours** recorded across 34,767 attempts and their verification jobs. The most recent complete study is `schedule_confirm_b`. Its last trial ended 2026-12-16 08:50:06 UTC. Replay time is included.

Another 0.386 GPU-hours are estimated from 25 separate benchmark and preflight logs. The combined estimate is **54.981 GPU-hours**. Active studies enter this table after their exports are checked.

Since 2026-12-16 02:46:53 UTC, the current sweeps account for **21.664 GPU-hours** including 0.055 auxiliary hours. All trial intervals were checked for overlaps on each GPU.

| Scope | Attempts | Failed | Training h | Explicit eval h | Other trial h | Replay h | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original experiments | 4,995 | 6 | 6.692 | 0.000 | 0.244 | 0.000 | 6.936 |
| Original replays | 0 | 0 | 0.000 | 0.000 | 0.000 | 1.934 | 1.934 |
| Integration checks | 736 | 0 | 0.005 | 0.033 | 0.016 | 0.051 | 0.105 |
| Earlier sweeps | 16,604 | 5 | 20.681 | 1.056 | 0.409 | 1.864 | 24.010 |
| Current sweeps | 12,432 | 0 | 17.488 | 1.503 | 0.353 | 2.265 | 21.609 |
| Total | 34,767 | 11 | 44.866 | 2.592 | 1.022 | 6.114 | 54.594 |

Counting each worker from first attempt start to last attempt end, including gaps within a shard, gives 55.119 GPU-hours with replay. This alternative excludes the separate benchmark logs. Never add it to the totals above.

[Model costs within each study](models.csv) cover 27,744,317,440 reported training tokens. Replay and auxiliary time are separate. The model rows include failures and give training throughput and peak allocated memory where recorded.

## Hardware samples

From 2026-12-16T07:36:22 UTC, the checked samples cover **5.097 GPU-hours** with **0.602 kWh** of board energy. Mean GPU utilization was 41.0% and mean board power was 118.0 W over those intervals. These windows overlap the jobs above.

The last sample was at 2026-12-16T09:00:44 UTC. Across 2,024 card readings, 0 had another compute process present. There were 0 per-card gaps over 25 seconds. Shared intervals, intervals without our process and interrupted intervals are excluded from energy and utilization.

| Study | Phase | Covered GPU-h | Board kWh | Mean GPU % | Mean W | Peak MiB | Max °C |
|---|---|---:|---:|---:|---:|---:|---:|
| schedule_confirm_b | fit | 4.564 | 0.537 | 40.4 | 117.6 | 930 | 45 |
| schedule_confirm_b | replay | 0.533 | 0.065 | 46.2 | 122.2 | 852 | 45 |

[Per-card readings](hardware.csv) · [Raw samples](samples/)

[Accounting method and exclusions](../../notes/gpu_usage.md) · [Per study](studies.csv) · [Unrounded totals](totals.csv) · [Auxiliary log timestamps](auxiliary.csv)
