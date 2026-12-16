# Which excursions are separate from development across materials?

16 December 2026 UTC · [Evaluation design](flux_pilot.md) · [Grouped row list](../results/sweeps/flux_groups.csv) · [Code](../scripts/flux_groups.py)

Before inspecting the four other materials' field strengths or running the neural screen, we looked for shared excitation patterns across the five materials. The original within-material partition removes close relatives of evaluation inputs from each fit. A separate concern is that the same experiments may recur on different materials. Our architectural choices and any later rate selection could depend on 3C92.

Concatenate all 5,643 complete flux density traces in the [original order](../results/sweeps/flux_split.csv). Use the same absolute correlation threshold .97 for the signal or its first differences, including all indirect connections. With the response reader disabled, screen **only** for connectivity. The 4,898 connected components include one with 328 recordings. Exclude any component containing any row from 3C92 or any training row from any material in either band. The original training sets stay fixed. The smaller test is a subset of the same observations. It cannot be counted as new replication.

| Material | All regular | Separate | Groups | All returns | Separate | Groups |
|---|---:|---:|---:|---:|---:|---:|
| 3C95 | 135 | 114 | 111 | 115 | 98 | 96 |
| FEC007 | 72 | 42 | 41 | 57 | 34 | 33 |
| FEC014 | 114 | 95 | 90 | 67 | 62 | 59 |
| T37 | 60 | 45 | 45 | 49 | 37 | 37 |
| Pooled | 381 | 296 | 282 | 288 | 231 | 221 |

A group can occur on multiple materials. No retained group contains more than four test rows. When checking confirmation, report regular and return scores on the original panel and recheck them on these separate groups, weighting each retained group equally within each material and each row equally within its group. Keep inference conditional on these recordings. The rule cannot exclude time-shifted matches, common hardware, shared operating conditions or waveform similarities below threshold. Preprocessing used every input trace, including evaluation traces. Features for a prediction remain restricted to its observations.

With FLUX_DIR pointing at the five pinned Parquet files, run python -m scripts.flux_groups. The program checks against the existing table. Two passes gave SHA-256 99d3597f3e127f383c366324e275fc8993eeff71d05405a7d7d1c715f2646367.
