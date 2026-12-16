# Forecasting a new cell under an unfamiliar current schedule

16 December 2026 UTC · [Reader](../voltages/record.py) · [Task](../voltages/__init__.py) · [Checks](../tests/test_voltages.py)

Can one fixed Transformer use a short voltage history from an unseen cell to simulate a sequence of known commands? We ask for an open-loop numerical forecast. There is no retraining on the new cell and no advice about operating a battery. An outcome on this dataset does not demonstrate health diagnosis, safe use or closed-loop control.

## Provenance

P. Gasper and colleagues, [Searching for a Pulse](https://doi.org/10.1149/1945-7111/addd50), *Journal of The Electrochemical Society*. The [data archive](https://doi.org/10.5281/zenodo.14597394) is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We use a different prediction problem on the authors' [processed sequences](https://github.com/NatLabRockies/battery_pulse_diagnostics/blob/main/README.md). The [source code](https://github.com/NatLabRockies/battery_pulse_diagnostics/blob/main/utils/data_utils.py) takes one reading before the pulse, identifies direction from the segment description and calculates temperature over the whole pulse. We omit temperature, state of charge, identity, individual measured currents, file position and all other diagnostic features from model inputs.

Use exactly the four files with names matching features_pulse_psrp{1,2}_{1C,Cb2}.csv in the data directory of battery_pulse_diagnostics.zip. All four contain the published seconds 0 through 120, with a setting sequence specified for each file and direction. To reproduce from the [original archive](https://zenodo.org/records/14597394/files/battery_pulse_diagnostics.zip?download=1), take bytes 2178507280 through 2182321722 inclusive. The 3,814,443-byte slice includes the four adjacent deflated CSVs. Set PULSE_FILE to this slice. SHA-256 must be d8ede84654777fd3e72c98f97b644ae62f47f44f2a20dba0a15df203a245456e. The reader checks the slice before decoding and the CSV contents after decoding. Keep original measurements and individual predictions in private storage.

## Which cells count?

The split is by the complete cell ID, including region. Within each letter, sort by SHA-256 of the UTF-8 text formed by prepending the string “pulse-01/” to the ID. Assign the first group to training, second to validation, last to testing. A cell stays on one side of all splits across both pulse families, temperatures, directions, rates and measurements. Use all traces from the selected device and pulse groups.

| Type | Train | Validate | Test |
|---|---:|---:|---:|
| A | 8 | 3 | 5 |
| B | 4 | 1 | 3 |
| C | 11 | 3 | 7 |
| D | 16 | 5 | 9 |
| Total | 39 | 12 | 24 |

Train only on the 5,032 PsRP 1 records from the 39 training cells. Choose any hyperparameters only on the 1,180 PsRP 1 validation records. The 24 test cells have 2,595 PsRP 1 records and 2,512 PsRP 2 records. PsRP 2 readings on training and validation cells are excluded too. No target-dependent filtering. Before locking the task we inspected names, hashes, file structure, counts, time grids, cell and measurement IDs, directions and current waveforms. The only allowed checks of the voltages before model selection are shape, integrity and finiteness. Freeze methods and contrasts before scoring either test group.

## What is known when the forecast starts?

For each of the eight file and direction pairs, construct a single nominal current template using the 39 training cells. Normalize each published current series by its peak absolute value, take the pointwise median and round to the nearest half. Use positions 1 through 120. This treats the control schedule as known in advance, including the new designs. The PsRP 2 templates use only currents. We inspected commands for the full dataset and checked that the same templates arise from the training cells alone. Neither model nor control gets an individual device's achieved future current. If a trace deviates from its nominal schedule, the error stands.

Give twelve one-second readings and the corresponding nominal controls ending at the forecast start $t$. The last voltage $V(t)$, centered at 3.5 V, accompanies every token. Express each earlier reading as its difference from $V(t)$ in units of 0.1 V. Indicate which tokens are observed. The near-blind control gets $V(t)$ and exactly the same commands and intervals but zeroes out earlier voltage differences. Predict $[V(t+h)-V(t)]/0.1$ at every query endpoint using only the commands up to that endpoint. The published row at time zero is never used. The duration in the network is the number of seconds divided by eight. One average training query step has clock value .25.

## Matching and changing the question

Sample training traces uniformly, then sample $t$ uniformly from 12, 16, …, 104. Each of the four following four-second slots has constant nominal current. Independently choose one subdivision per slot uniformly from 1+3, 2+2 or 3+1. Present all eight query tokens and supervise every endpoint. There are twenty model tokens including the past. No query reading enters any later prediction.

In validation and both test groups use four windows on **every** trace. In PsRP 1 take the 24 possible starts above. In PsRP 2 merge adjacent identical nominal commands and take every end of a hold at or after 12 seconds with at least four more full holds. This gives eleven possible starts in the 1C file and nine in the Cb2 file. In both designs select indices $\lfloor(j+1/2) n/4\rfloor$ for $j=0,1,2,3$ in these sorted lists of $n$ starts. Each PsRP 1 query covers the next four slots. Each PsRP 2 query covers the next four complete holds. The resulting four endpoints are the same for both ways of computing a forecast on a given window.

* **Ordinary** takes two equal steps in each four-second slot of PsRP 1. This is the validation gate and a test on fresh cells.
* **Coarse** makes one four-second update per slot of the same PsRP 1 windows. The mean training interval doubles. Neither the physical horizon nor the set of observations changes.
* **Novel** makes one update per hold on PsRP 2. These schedules vary durations, input levels, command combinations, preceding observations and physical horizons together. Effects here cannot be attributed to interval alone.
* **Divided** takes two steps at each of the same PsRP 2 holds. Use the floor of half the duration first and the remainder second. No additional measurement. Several substeps are still outside training support.

At every grid score just the four common endpoints per window. For each cell take the root mean squared voltage error pooled over all its records, windows and four endpoints. Average those RMSEs equally over cells and report millivolts. Keep the pooled score, terminal error, individual cell scores in stable group order and both definitions of persistence as well. The ordinary gate uses mean per-cell RMSE below half of the corresponding mean for carrying the last voltage forward. Full paths at all supervised positions remain available. The windows and repeated traces can overlap or be correlated. The 24 IDs, eight nominal schedules and training seeds represent different kinds of variation. Do not treat endpoints or training seeds as new devices.
