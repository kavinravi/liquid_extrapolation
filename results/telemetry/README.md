# ML2 GPU usage

**69.247 GPU-hours** recorded across 41,711 attempts and their verification jobs. The most recent complete study is `erlang_a`. Its last trial ended 2026-12-16 13:04:26 UTC. Replay time is included.

Another 0.387 GPU-hours are estimated from 26 separate benchmark and preflight logs. The combined estimate is **69.634 GPU-hours**. Active studies enter this table after their exports are checked.

Since 2026-12-16 02:46:53 UTC, the current sweeps account for **36.317 GPU-hours** including 0.056 auxiliary hours. All trial intervals were checked for overlaps on each GPU.

| Scope | Attempts | Failed | Training h | Explicit eval h | Other trial h | Replay h | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original experiments | 4,995 | 6 | 6.692 | 0.000 | 0.244 | 0.000 | 6.936 |
| Original replays | 0 | 0 | 0.000 | 0.000 | 0.000 | 1.934 | 1.934 |
| Integration checks | 736 | 0 | 0.005 | 0.033 | 0.016 | 0.051 | 0.105 |
| Earlier sweeps | 16,604 | 5 | 20.681 | 1.056 | 0.409 | 1.864 | 24.010 |
| Current sweeps | 19,376 | 0 | 30.213 | 2.004 | 0.536 | 3.508 | 36.261 |
| Total | 41,711 | 11 | 57.591 | 3.094 | 1.205 | 7.356 | 69.247 |

[Explore the ledger offline](usage.html) to filter studies and compare model costs.

Counting each worker from first attempt start to last attempt end, including gaps within a shard, gives 69.862 GPU-hours with replay. This alternative excludes the separate benchmark logs. Never add it to the totals above.

[Model costs within each study](models.csv) cover 32,186,085,376 reported training tokens. Replay and auxiliary time are separate. The model rows include failures and give training throughput and peak allocated memory where recorded. Forwards have 41,234 trial medians and 36,567 counts of supported operations on a single ordinary example.

## Hardware samples

From 2026-12-16T07:36:22 UTC, the checked samples cover **19.218 GPU-hours** with **2.243 kWh** of board energy. Mean GPU utilization was 36.9% and mean board power was 116.7 W over those intervals. These windows overlap the jobs above.

The last sample was at 2026-12-16T13:06:57 UTC. Across 8,608 card readings, 1 had another compute process present. There were 0 per-card gaps over 25 seconds. Shared intervals, intervals without our process and interrupted intervals are excluded from energy and utilization.

| Study | Phase | Covered GPU-h | Board kWh | Mean GPU % | Mean W | Peak MiB | Max °C |
|---|---|---:|---:|---:|---:|---:|---:|
| chain_a | fit | 3.095 | 0.366 | 39.2 | 118.1 | 926 | 45 |
| chain_a | replay | 0.197 | 0.023 | 39.3 | 118.2 | 846 | 42 |
| chain_b | fit | 3.111 | 0.365 | 38.9 | 117.3 | 926 | 45 |
| chain_b | replay | 0.192 | 0.023 | 39.6 | 117.6 | 846 | 42 |
| commission_a | fit | 1.695 | 0.198 | 32.4 | 116.9 | 1100 | 45 |
| commission_a | replay | 0.098 | 0.010 | 14.8 | 101.1 | 998 | 38 |
| commission_b | fit | 1.625 | 0.190 | 34.0 | 116.7 | 1116 | 45 |
| commission_b | replay | 0.098 | 0.010 | 13.6 | 101.0 | 998 | 38 |
| commission_dev_high | fit | 0.397 | 0.046 | 33.1 | 114.7 | 1092 | 44 |
| commission_dev_high | replay | 0.011 | 0.001 | 1.0 | 89.8 | 980 | 35 |
| commission_dev_low | fit | 0.400 | 0.046 | 32.8 | 114.6 | 1092 | 45 |
| commission_dev_low | replay | 0.011 | 0.001 | 3.8 | 90.2 | 980 | 36 |
| context_time | fit | 1.481 | 0.172 | 32.3 | 115.9 | 930 | 45 |
| context_time | replay | 0.061 | 0.006 | 10.8 | 92.2 | 864 | 35 |
| erlang_a | fit | 0.981 | 0.113 | 32.8 | 114.9 | 2152 | 45 |
| erlang_a | replay | 0.054 | 0.006 | 16.0 | 103.3 | 2084 | 38 |
| pulse_cal_high | fit | 0.303 | 0.034 | 37.0 | 112.6 | 964 | 44 |
| pulse_cal_high | replay | 0.011 | 0.001 | 3.9 | 93.6 | 888 | 37 |
| pulse_cal_low | fit | 0.300 | 0.033 | 37.3 | 111.5 | 964 | 43 |
| schedule_confirm_b | fit | 4.564 | 0.537 | 40.4 | 117.6 | 930 | 45 |
| schedule_confirm_b | replay | 0.533 | 0.065 | 46.2 | 122.2 | 852 | 45 |

[Per-card readings](hardware.csv) · [Raw samples](samples/)

[Accounting method and exclusions](../../notes/gpu_usage.md) · [Per study](studies.csv) · [Unrounded totals](totals.csv) · [Auxiliary log timestamps](auxiliary.csv)
