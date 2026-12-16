# ML2 GPU usage

**61.248 GPU-hours** recorded across 39,375 attempts and their verification jobs. The most recent complete study is `chain_b`. Its last trial ended 2026-12-16 10:44:34 UTC. Replay time is included.

Another 0.386 GPU-hours are estimated from 25 separate benchmark and preflight logs. The combined estimate is **61.635 GPU-hours**. Active studies enter this table after their exports are checked.

Since 2026-12-16 02:46:53 UTC, the current sweeps account for **28.318 GPU-hours** including 0.055 auxiliary hours. All trial intervals were checked for overlaps on each GPU.

| Scope | Attempts | Failed | Training h | Explicit eval h | Other trial h | Replay h | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original experiments | 4,995 | 6 | 6.692 | 0.000 | 0.244 | 0.000 | 6.936 |
| Original replays | 0 | 0 | 0.000 | 0.000 | 0.000 | 1.934 | 1.934 |
| Integration checks | 736 | 0 | 0.005 | 0.033 | 0.016 | 0.051 | 0.105 |
| Earlier sweeps | 16,604 | 5 | 20.681 | 1.056 | 0.409 | 1.864 | 24.010 |
| Current sweeps | 17,040 | 0 | 23.209 | 1.834 | 0.468 | 2.752 | 28.263 |
| Total | 39,375 | 11 | 50.587 | 2.923 | 1.138 | 6.601 | 61.248 |

[Explore the ledger offline](usage.html) to filter studies and compare model costs.

Counting each worker from first attempt start to last attempt end, including gaps within a shard, gives 61.832 GPU-hours with replay. This alternative excludes the separate benchmark logs. Never add it to the totals above.

[Model costs within each study](models.csv) cover 30,462,226,432 reported training tokens. Replay and auxiliary time are separate. The model rows include failures and give training throughput and peak allocated memory where recorded. Forwards have 38,898 trial medians and 34,231 counts of supported operations on a single ordinary example.

## Hardware samples

From 2026-12-16T07:36:22 UTC, the checked samples cover **11.692 GPU-hours** with **1.378 kWh** of board energy. Mean GPU utilization was 39.9% and mean board power was 117.9 W over those intervals. These windows overlap the jobs above.

The last sample was at 2026-12-16T10:49:39 UTC. Across 4,636 card readings, 0 had another compute process present. There were 0 per-card gaps over 25 seconds. Shared intervals, intervals without our process and interrupted intervals are excluded from energy and utilization.

| Study | Phase | Covered GPU-h | Board kWh | Mean GPU % | Mean W | Peak MiB | Max °C |
|---|---|---:|---:|---:|---:|---:|---:|
| chain_a | fit | 3.095 | 0.366 | 39.2 | 118.1 | 926 | 45 |
| chain_a | replay | 0.197 | 0.023 | 39.3 | 118.2 | 846 | 42 |
| chain_b | fit | 3.111 | 0.365 | 38.9 | 117.3 | 926 | 45 |
| chain_b | replay | 0.192 | 0.023 | 39.6 | 117.6 | 846 | 42 |
| schedule_confirm_b | fit | 4.564 | 0.537 | 40.4 | 117.6 | 930 | 45 |
| schedule_confirm_b | replay | 0.533 | 0.065 | 46.2 | 122.2 | 852 | 45 |

[Per-card readings](hardware.csv) · [Raw samples](samples/)

[Accounting method and exclusions](../../notes/gpu_usage.md) · [Per study](studies.csv) · [Unrounded totals](totals.csv) · [Auxiliary log timestamps](auxiliary.csv)
