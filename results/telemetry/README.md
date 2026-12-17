# ML2 GPU usage

**115.186 GPU-hours** recorded across 72,739 attempts and their verification jobs. The latest checked export is `ring_pilot`. Its last trial ended 2026-12-17 02:11:26 UTC. Replay time is included.

Another 0.387 GPU-hours are estimated from 26 separate benchmark and preflight logs. The combined estimate is **115.573 GPU-hours**. Active studies enter this table after their exports are checked.

Since 2026-12-16 02:46:53 UTC, the current sweeps account for **82.257 GPU-hours** including 0.056 auxiliary hours. All trial intervals were checked for overlaps on each GPU.

| Scope | Attempts | Trained | Eval only | Failed | Training h | Explicit eval h | Other trial h | Replay h | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original experiments | 4,995 | 4,521 | 468 | 6 | 6.692 | 0.000 | 0.244 | 0.000 | 6.936 |
| Original replays | 0 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 | 1.934 | 1.934 |
| Integration checks | 736 | 736 | 0 | 0 | 0.005 | 0.033 | 0.016 | 0.051 | 0.105 |
| Earlier sweeps | 16,604 | 16,599 | 0 | 5 | 20.681 | 1.056 | 0.409 | 1.864 | 24.010 |
| Current sweeps | 50,404 | 40,996 | 9,344 | 64 | 68.500 | 3.644 | 1.366 | 8.691 | 82.201 |
| Total | 72,739 | 62,852 | 9,812 | 75 | 95.878 | 4.733 | 2.036 | 12.539 | 115.186 |

Trained and Eval only count successful trials with and without training, respectively. A failed attempt counts once even if it finished training. Phase hours include all attempts. Replays have their own timers.

[Explore the ledger offline](usage.html) to compare costs or [find matching source versions](revisions.csv). The [version guide](../../notes/gpu_usage.md#which-version-produced-each-result) distinguishes earlier and later checkpoints from archive-only matches.

Counting each worker from first attempt start to last attempt end, including gaps within a shard, gives 116.250 GPU-hours with replay. This alternative excludes the separate benchmark logs. Never add it to the totals above.

[Model costs within each study](models.csv) cover 48,173,592,576 reported training tokens. Replay and auxiliary time are separate. The model rows include failures and give training throughput and peak allocated memory where recorded. Forwards have 72,262 trial medians and 67,531 counts of supported operations on a single ordinary example.

## Hardware samples

From 2026-12-16T07:36:22 UTC, the checked samples cover **62.999 GPU-hours** with **7.315 kWh** of board energy. Mean GPU utilization was 34.8% and mean board power was 116.1 W over those intervals. These windows overlap the jobs above.

The last sample was at 2026-12-17T02:12:15 UTC. Across 35,000 card readings, 4 had another compute process present. There were 0 per-card gaps over 25 seconds. Shared intervals, intervals without our process and interrupted intervals are excluded from energy and utilization.

In studies with a board log, **58.102 of 59.050 GPU-hours** inside trial timestamps (98.4%) overlapped valid meter intervals on the same card. This includes evaluation within each trial. Meter windows also cover gaps between attempts and separate replays.

| Study | Phase | Covered GPU-h | Board kWh | Mean GPU % | Mean W | Peak MiB | Max °C |
|---|---|---:|---:|---:|---:|---:|---:|
| blend_a | fit | 4.325 | 0.508 | 35.3 | 117.6 | 1072 | 45 |
| blend_a | replay | 0.228 | 0.021 | 6.4 | 93.1 | 976 | 38 |
| blend_b | fit | 4.314 | 0.508 | 35.5 | 117.7 | 1072 | 45 |
| blend_b | replay | 0.229 | 0.021 | 6.1 | 93.2 | 976 | 38 |
| chain_a | fit | 3.095 | 0.366 | 39.2 | 118.1 | 926 | 45 |
| chain_a | replay | 0.197 | 0.023 | 39.3 | 118.2 | 846 | 42 |
| chain_b | fit | 3.111 | 0.365 | 38.9 | 117.3 | 926 | 45 |
| chain_b | replay | 0.192 | 0.023 | 39.6 | 117.6 | 846 | 42 |
| cohort_a | fit | 0.014 | 0.002 | 37.2 | 144.4 | 814 | 40 |
| cohort_a | replay | 0.023 | 0.003 | 30.2 | 141.2 | 814 | 42 |
| cohort_b | fit | 0.011 | 0.002 | 29.1 | 147.6 | 814 | 40 |
| cohort_b | replay | 0.023 | 0.003 | 33.0 | 141.8 | 814 | 44 |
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
| early_a | fit | 0.189 | 0.021 | 29.8 | 111.7 | 874 | 43 |
| early_a | replay | 0.010 | 0.001 | 26.3 | 131.8 | 800 | 41 |
| early_b | fit | 0.175 | 0.020 | 31.7 | 116.1 | 874 | 45 |
| early_b | replay | 0.010 | 0.001 | 19.5 | 134.9 | 800 | 43 |
| early_dev_high | fit | 0.042 | 0.004 | 28.9 | 107.6 | 874 | 38 |
| early_dev_high | replay | 0.000 | 0.000 | 6.0 | 95.3 | 768 | 35 |
| early_dev_low | fit | 0.042 | 0.005 | 26.8 | 108.6 | 874 | 41 |
| early_dev_low | replay | 0.001 | 0.000 | 4.9 | 100.8 | 800 | 38 |
| early_serialization | fit | 0.039 | 0.004 | 28.7 | 106.2 | 870 | 38 |
| erlang_a | fit | 0.981 | 0.113 | 32.8 | 114.9 | 2152 | 45 |
| erlang_a | replay | 0.054 | 0.006 | 16.0 | 103.3 | 2084 | 38 |
| erlang_b | fit | 0.953 | 0.110 | 33.9 | 115.9 | 2152 | 45 |
| erlang_b | replay | 0.054 | 0.006 | 16.7 | 102.3 | 2084 | 37 |
| flux_confirm_a | fit | 1.856 | 0.221 | 34.9 | 119.1 | 1082 | 45 |
| flux_confirm_a | replay | 0.126 | 0.012 | 7.1 | 92.4 | 950 | 37 |
| flux_confirm_b | fit | 1.855 | 0.221 | 35.3 | 119.0 | 1082 | 45 |
| flux_confirm_b | replay | 0.139 | 0.013 | 5.6 | 92.1 | 950 | 37 |
| flux_confirm_c | fit | 1.897 | 0.226 | 34.5 | 119.1 | 1082 | 45 |
| flux_confirm_c | replay | 0.116 | 0.011 | 8.4 | 92.5 | 950 | 36 |
| flux_confirm_d | fit | 1.842 | 0.220 | 35.2 | 119.4 | 1082 | 45 |
| flux_confirm_d | replay | 0.126 | 0.012 | 7.7 | 92.3 | 950 | 37 |
| flux_field | fit | 0.542 | 0.063 | 35.4 | 116.4 | 978 | 45 |
| flux_field | replay | 0.027 | 0.002 | 9.3 | 93.4 | 904 | 36 |
| flux_pilot_high | fit | 0.444 | 0.051 | 37.3 | 115.8 | 986 | 45 |
| flux_pilot_high | replay | 0.024 | 0.002 | 6.8 | 92.7 | 868 | 36 |
| flux_pilot_low | fit | 0.439 | 0.052 | 37.4 | 117.4 | 986 | 45 |
| flux_pilot_low | replay | 0.026 | 0.002 | 7.7 | 92.6 | 868 | 36 |
| fold_a | fit | 0.050 | 0.006 | 32.0 | 113.9 | 914 | 39 |
| fold_a | replay | 0.058 | 0.006 | 21.9 | 108.8 | 894 | 39 |
| fold_b | fit | 0.047 | 0.005 | 31.6 | 113.6 | 914 | 40 |
| fold_b | replay | 0.057 | 0.006 | 21.6 | 109.0 | 894 | 39 |
| gap_a | fit | 0.853 | 0.099 | 36.0 | 115.8 | 1078 | 45 |
| gap_a | replay | 0.058 | 0.006 | 16.9 | 109.6 | 994 | 39 |
| gap_b | fit | 0.839 | 0.097 | 36.4 | 116.0 | 1098 | 45 |
| gap_b | replay | 0.059 | 0.006 | 20.2 | 109.5 | 994 | 40 |
| gap_cal_high | fit | 0.267 | 0.030 | 35.5 | 113.6 | 1064 | 44 |
| gap_cal_high | replay | 0.009 | 0.001 | 6.0 | 94.6 | 988 | 38 |
| gap_cal_low | fit | 0.286 | 0.032 | 33.8 | 111.3 | 1064 | 44 |
| gap_cal_low | replay | 0.009 | 0.001 | 6.1 | 94.4 | 988 | 38 |
| hold_a | fit | 0.128 | 0.015 | 42.8 | 113.7 | 2098 | 42 |
| hold_a | replay | 0.129 | 0.014 | 36.2 | 110.9 | 2100 | 41 |
| hold_b | fit | 0.272 | 0.031 | 38.8 | 115.3 | 2158 | 43 |
| hold_b | replay | 0.261 | 0.029 | 34.1 | 111.2 | 2100 | 42 |
| hold_pilot | fit | 0.106 | 0.011 | 40.3 | 108.5 | 2130 | 39 |
| hold_pilot | replay | 0.097 | 0.010 | 32.6 | 107.6 | 2100 | 40 |
| joint_a | fit | 0.369 | 0.043 | 30.1 | 115.3 | 874 | 45 |
| joint_a | replay | 0.014 | 0.002 | 24.4 | 124.3 | 800 | 42 |
| joint_b | fit | 0.375 | 0.043 | 29.6 | 115.8 | 874 | 45 |
| joint_b | replay | 0.016 | 0.002 | 24.0 | 123.2 | 800 | 44 |
| pulse_cal_high | fit | 0.303 | 0.034 | 37.0 | 112.6 | 964 | 44 |
| pulse_cal_high | replay | 0.011 | 0.001 | 3.9 | 93.6 | 888 | 37 |
| pulse_cal_low | fit | 0.300 | 0.033 | 37.3 | 111.5 | 964 | 43 |
| pulse_transfer | fit | 1.981 | 0.227 | 36.0 | 114.9 | 968 | 45 |
| pulse_transfer | replay | 0.121 | 0.013 | 17.5 | 104.3 | 892 | 39 |
| ranking_a | fit | 0.519 | 0.059 | 30.0 | 113.4 | 872 | 45 |
| ranking_a | replay | 0.019 | 0.002 | 22.3 | 113.9 | 810 | 39 |
| ranking_b | fit | 0.520 | 0.059 | 30.1 | 113.9 | 872 | 45 |
| ranking_b | replay | 0.019 | 0.002 | 20.8 | 117.3 | 810 | 42 |
| regrid_pulse | fit | 0.622 | 0.072 | 33.8 | 115.7 | 996 | 45 |
| regrid_pulse | replay | 0.080 | 0.008 | 16.2 | 105.9 | 918 | 40 |
| retro_a | fit | 0.297 | 0.034 | 34.3 | 113.0 | 1072 | 44 |
| retro_a | replay | 0.083 | 0.009 | 27.7 | 104.9 | 998 | 39 |
| retro_b | fit | 0.605 | 0.069 | 33.7 | 114.4 | 1072 | 45 |
| retro_b | replay | 0.169 | 0.018 | 28.6 | 105.0 | 998 | 39 |
| retro_pilot | fit | 0.372 | 0.042 | 33.9 | 113.0 | 1072 | 45 |
| retro_pilot | replay | 0.086 | 0.009 | 24.1 | 102.4 | 1000 | 39 |
| ring_pilot | fit | 2.672 | 0.291 | 37.7 | 109.1 | 924 | 42 |
| ring_pilot | replay | 0.026 | 0.003 | 30.2 | 100.5 | 818 | 39 |
| schedule_budget_feedback | fit | 2.353 | 0.289 | 33.5 | 123.0 | 926 | 45 |
| schedule_budget_feedback | replay | 0.131 | 0.016 | 30.9 | 121.4 | 850 | 43 |
| schedule_budget_stage | fit | 1.750 | 0.216 | 33.2 | 123.4 | 926 | 45 |
| schedule_budget_stage | replay | 0.118 | 0.015 | 32.8 | 124.5 | 850 | 42 |
| schedule_confirm_b | fit | 4.564 | 0.537 | 40.4 | 117.6 | 930 | 45 |
| schedule_confirm_b | replay | 0.533 | 0.065 | 46.2 | 122.2 | 852 | 45 |
| settle_pilot | fit | 3.064 | 0.360 | 35.4 | 117.5 | 1108 | 45 |
| settle_pilot | replay | 0.149 | 0.015 | 18.8 | 98.4 | 1028 | 38 |
| share_a | fit | 0.514 | 0.059 | 30.7 | 115.5 | 874 | 45 |
| share_a | replay | 0.027 | 0.003 | 23.1 | 121.7 | 788 | 39 |
| share_b | fit | 0.517 | 0.060 | 30.5 | 115.4 | 874 | 45 |
| share_b | replay | 0.028 | 0.003 | 22.0 | 120.2 | 788 | 41 |
| span_pilot | fit | 0.122 | 0.013 | 35.3 | 107.8 | 1002 | 40 |
| span_pilot | replay | 0.059 | 0.006 | 26.7 | 109.5 | 1002 | 39 |
| stick_pilot | fit | 2.231 | 0.248 | 37.7 | 111.4 | 896 | 45 |
| stick_pilot | replay | 0.030 | 0.003 | 23.2 | 100.6 | 822 | 38 |

[Per-card readings](hardware.csv) · [Raw samples](samples/)

[Accounting method and exclusions](../../notes/gpu_usage.md) · [Per study](studies.csv) · [Unrounded totals](totals.csv) · [Auxiliary log timestamps](auxiliary.csv)
