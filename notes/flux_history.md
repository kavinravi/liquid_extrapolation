# Predicting where an architecture will help from nine flux readings

16 December 2026 UTC · [Main held-out test](flux_confirmation.md) · [Waveform groups](flux_groups.md) · [Input screen](../scripts/flux_regions.py) · [Pilot search](../results/sweeps/flux_history_pilot.csv) · [Fixed assignments](../results/sweeps/flux_history.csv)

This separate, secondary test asks a practical question. Before predicting the change in field strength on a magnetic core, could the recent excitation tell us which Transformer to run? We have inspected the 3C92 development outcomes and the fixed numerical controls on the four remaining materials. Training on the remaining materials is already under way. At the time of this definition we have **not** opened the reserved neural per-waveform results for inspection. Only integrity, timing, completion, replay and count checks have been made. This screen cannot change the primary family of tests.

## Selection on the development material

For each of 120 regular 3C92 windows, use the nine available readings of flux density $B$ up to the start of the forecast and the known interval $d$ in ticks. The eight recent intervals are each $d/4$ ticks. No later value of $B$ and no value of $H$ enters a rule. We explored twelve history features, quartiles and eight model pairs in each training band. We also considered choosing a different method among all 24 on either side of each cut. The [pilot search](../results/sweeps/flux_history_pilot.csv) records all 544 valid pair screens, 68 selection screens and four empty splits. Empty splits arise from ties. We then examined the four contrasts below and related comparisons on the development material. Pilot percentages use geometric means of RMSE ratios over four training seeds.

| Rule | Training | Choose this model | Otherwise | Pilot reduction in group | Outside |
|---|---|---|---|---:|---:|
| Outward | Dense | Lag in both FFNs | Path SwiGLU | 30.93% | 5.27% |
| Slow | Dense | Lag in both FFNs | Path SwiGLU without earlier H changes | 22.81% | −10.27% |
| Short | Fast | Lag in both FFNs | Path SwiGLU without earlier H changes | 39.78% | −9.43% |
| Narrow | Fast | Positive feedback with ridge | Linear state with ridge | 15.07% | 0.46% |

* **Outward.** $|B_8|-|B_0|\ge .015$ T. A fixed increase of 15 mT in magnitude over eight observed intervals, including any intermediate reversals. The initial discovery used the top quarter on 3C92, with cutoff 14.39 mT and a 27.1% reduction. Rounding to 15 mT leaves 23 of the original 120 windows. This is the primary localization hypothesis in this secondary screen.
* **Slow.** Total absolute travel $\sum_{i=1}^8 |B_i-B_{i-1}|$ divided by elapsed time $2d$ is at or below the material median.
* **Short.** The total travel itself is at or below the first quartile.
* **Narrow.** The observed range $\max_i B_i-\min_i B_i$ is at or below the first quartile.

The three relative cuts use the entire unlabeled excitation panel per material, before excluding waveforms connected to training. This assumes an available collection of reference inputs. On 3C95 none of the histories would be selected by the numerical speed, travel or range cutoffs from 3C92. Only Outward uses a common fixed physical threshold. A change in model and access to earlier H occur together for Slow and Short. To isolate a benefit from the graft, require superiority in the same region against the corresponding Path SwiGLU with the same observations.

## Fixed sample before opening the neural results

The assignment table has SHA-256 106e5e102df6aff405d424f4e4f1b90c54ffa9c2ff253f680f75900e89f22df7. It contains group membership and binary choices only. Each cell below gives selected counts in all regular windows and then in the smaller set of separate waveform groups.

| Material | Total | Outward | Slow | Short | Narrow |
|---|---:|---:|---:|---:|---:|
| 3C95 | 135 / 114 | 62 / 50 | 68 / 58 | 34 / 29 | 34 / 29 |
| FEC007 | 72 / 42 | 18 / 8 | 36 / 19 | 18 / 9 | 18 / 11 |
| FEC014 | 114 / 95 | 23 / 22 | 57 / 45 | 29 / 21 | 29 / 20 |
| T37 | 60 / 45 | 6 / 5 | 30 / 21 | 15 / 10 | 15 / 9 |

## What would count

Use trajectory RMSE at 16 long steps, all 24 trained methods plus Bank, Adapt, Boost and the positive feedback basis with its fixed 32-tick leak. For each rule compute the log ratio of reference RMSE to chosen model RMSE **inside**, **outside**, and the difference **inside minus outside**, relative to each of the other 27 models. Also compute full-set error after selecting a single model by the rule, and compare against each of the 28 fixed alternatives. Use equal weight per row on the complete panel. Repeat with the separate panel, with equal weight per group and equal weight within a group in each subset. For the rule's overall cost retain the global weights and actually combine predictions by the mask. A weighted average of two RMSEs does not give the policy RMSE.

These are $4\times2\times(27\times3+28)=872$ two-sided paired tests. Use the [main decision rule](flux_decisions.md#decisions), including all qualifications, exact sign tests over 24 draws, the Student interval, 10% threshold and leave-one-material checks, with a single Holm family over the 872. A selection comparison requires both components and comparator to qualify. Report failures and opposite signs too.

* For localization require both an improvement inside and a larger advantage inside than outside against the named comparator. Both tests must pass on the full and separate panels. This does not require a reversal outside.
* For a reversal require the opposite direction outside, passing the same criteria.
* For choosing between two models to help, require the rule to beat **both** always using the first and always using the second on both panels.
* For an advantage over all tested comparators, require passing against every fixed alternative in the relevant group or policy test, including the numerical methods. A win over one specific architecture cannot establish this claim.

Interpret these as comparisons over training draws for the recorded materials. Five separate Outward examples on T37 are especially fragile. They do not establish a law about all magnetic materials or an effect of intervening on the excitation. No extra GPU training or post-selection tuning of the 24 models is part of this screen.
