# ML2 GPU usage

**49.110 GPU-hours** recorded across 31,887 attempts and their verification jobs. The most recent complete study is `schedule_confirm_a`. Its last trial ended 2026-12-16 07:20:24 UTC. Replay time is included.

Another 0.386 GPU-hours are estimated from 25 separate benchmark and preflight logs. The combined estimate is **49.496 GPU-hours**. Active studies enter this table after their exports are checked.

| Scope | Attempts | Failed | Training h | Explicit eval h | Other trial h | Replay h | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original experiments | 4,995 | 6 | 6.692 | 0.000 | 0.244 | 0.000 | 6.936 |
| Original replays | 0 | 0 | 0.000 | 0.000 | 0.000 | 1.934 | 1.934 |
| Integration checks | 736 | 0 | 0.005 | 0.033 | 0.016 | 0.051 | 0.105 |
| Earlier sweeps | 16,604 | 5 | 20.681 | 1.056 | 0.409 | 1.864 | 24.010 |
| Current sweeps | 9,552 | 0 | 13.188 | 1.007 | 0.267 | 1.663 | 16.124 |
| Total | 31,887 | 11 | 40.565 | 2.096 | 0.936 | 5.511 | 49.110 |

Counting each worker from first attempt start to last attempt end, including gaps within a shard, gives 49.599 GPU-hours with replay. This alternative excludes the separate benchmark logs. Never add it to the totals above.

[Model costs within each study](models.csv) cover 26,045,624,320 reported training tokens. Replay and auxiliary time are separate. The model rows include failures and give training throughput and peak allocated memory where recorded.

[Accounting method and exclusions](../../notes/gpu_usage.md) · [Per study](studies.csv) · [Unrounded totals](totals.csv) · [Auxiliary log timestamps](auxiliary.csv)
