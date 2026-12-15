# Architecture experiments after the harness release

The [released evaluator](harness.md) is ready. This page covers the new studies only. The [earlier 4,296 attempts](study_results.md) and their original locked comparisons remain separate. All new evidence on this page uses development data except where an independent test is explicitly identified.

[Experiment index](../results/sweeps/index.csv) · [Design and budget](sweep_protocol.md) · [Run log](sweep_log.md)

| Question | Jump to the evidence |
| --- | --- |
| Did the four-GPU sweep reproduce the original results? | [Eight-task screen](#the-first-240-fits-on-four-gpus) · [14 replacements](#fourteen-replacements-in-the-same-transformer) · [Block placement](#where-to-place-the-recurrence) |
| Which part of the recurrent layer helps? | [Changing a GRU gate](#changing-one-gru-gate-closes-much-of-the-coarse-time-gap) · [Refinement and spacing](#more-steps-and-different-spacing-answer-different-questions) · [Two cascaded states](#hidden-states-within-a-time-step) |
| Is the answer determined by training data? | [Discrete machines](boundary.md) · [Timing aliases](#when-training-cannot-identify-the-clock) · [Rounding and active measurements](#when-precision-of-the-data-sets-the-limit) |
| What can we recover from saved models? | [Teacher queries](#what-did-the-transformer-learn) · [Model reduction](#reducing-the-fitted-model-before-changing-the-clock) · [Different dimensions and noise](#varying-the-hidden-dimension-with-and-without-noise) |
| Can a discrete model predict between steps? | [Composed maps](#compose-the-observed-maps-instead) · [Changing fractional time](#changing-fractional-time-without-retraining) · [Related work](time_related.md) |
| Which results survive measured tests? | [Silverbox](#results-on-the-two-published-silverbox-test-records) · [Coupled Electric Drives](#held-commands-on-a-measured-motor-system) · [Two temperature records](#fast-commands-and-sparse-temperatures) |
| When is stability a liability? | [Bounded responses](#bounded-outputs-that-require-exponential-sensitivity) · [Block compression](#what-a-block-of-commands-must-remember) · [Cancellation](#cancellation-after-ordinary-size-commands) |
| What can a stable map do at a new duration? | [Explicit stages](staged.md) · [Implicit bound](implicit.md) · [Root accuracy floor](root_floor.md) · [One extra coordinate](#when-one-extra-memory-coordinate-changes-the-answer) · [Learned radial cells](#stable-interpolation-on-learned-radial-cells) |
| Can active measurements help? | [A noisy sign](#what-changes-if-the-sensor-gives-only-a-noisy-sign) · [One measured bit](lifting.md) |
| Which past command should be read? | [Fixed transport time](#faster-switching-with-a-fixed-transport-time) · [Moving signal](volume.md) · [Learning a transport clock](#learning-a-transport-clock) |
| What can we prove about trained models? | [All-word tests](#a-correct-rule-can-fail-on-an-eight-token-sequence) · [Shortest failures](#what-random-tests-miss) · [Transfer](#errors-transfer-between-training-seeds) · [Erasure](erasure_rank.md) |
| Can a parallel scan emulate continuous feedback? | [Order test](order_reversal.md) · [Matrix construction](#parallel-prediction-under-nonlinear-feedback) · [Sharp dimension bounds](galerkin.md) |
| What did the elapsed time input contribute? | [Single-duration training](#the-timer-in-the-input) · [Reconstruction from the same records](#recovering-the-field-from-operator-data) · [Reordering](#reversing-the-ranks-in-a-single-column) · [Variable durations](#when-the-training-durations-vary) |
| Can a model transfer across durations? | [Fresh-seed replication](#what-replicated-on-long-commands) · [Training from a preceding mean](#parallel-training-from-the-preceding-mean) |
| How well do tests predict correctness at any length? | [Targeted tests](#eight-short-tests-versus-128-ordinary-examples) · [Full verification](#every-finite-sequence-for-every-structured-fit) · [Stationary law](stationary.md) |
| What sets the horizon of a learned rotation? | [Phase and width](#when-a-model-loses-the-phase) · [Rate intervention](#how-much-would-correct-frequency-repair) · [Identification](phase_identify.md) · [Sample size](#how-many-short-observations-buy-a-long-forecast) · [Data coverage](#filling-a-gap-without-collecting-more-data) |
| Can attention reliably select a command? | [Memory reads](#when-the-command-comes-from-attention) · [Training sparse attention](#what-changes-when-the-read-can-be-exact-during-training) |
| Can correct attention still lose the phase? | [Optimal error](#how-accurate-must-an-attention-read-be) · [Gradient descent](#learning-the-right-key-from-short-pulses) · [Joint training](#joint-training-with-unknown-motion) · [More commands](#a-third-displacement-after-training-on-two) |
| Will the learned motion survive additional events? | [48 systems](#what-transferred-to-48-new-systems) · [Precision](#a-sign-error-and-a-precision-limit) · [Accumulated sensitivity](linked.md) · [Dimension and a parallel solution](shears.md) |
| Can changing one column outperform a new layer? | [Training order, objectives and layers](#training-order-and-the-same-neural-architectures) |
| Does learning the correct read fix the forecast? | [Sign interventions](#repairing-a-sign-without-repairing-long-forecasts) · [Accumulated roundoff](#a-bit-lost-before-the-first-rotation) |
| Can short training support longer predictions? | [A 480 to 576 test](#training-on-480-letters-to-predict-576) · [Sharp asymptotic limits](shear_limit.md) · [Timing information](#when-to-measure-a-small-timing-change) |
| Did the training data really select feedback? | [Three compatible continuations](#the-same-fitted-weights-support-three-incompatible-clocks) · [Estimation control](#an-estimation-control-and-an-ambiguity-floor) · [Identification](exchange_identification.md) |
| Can two training designs match local inputs but teach different rules? | [Window bound](interference.md) · [Pulse replication](#replication-of-the-pulse-experiment) · [A sign ambiguity](pulse_symmetry.md) |
| How many scans does nonlinear motion require? | [A Gaussian transition](#when-fixed-depth-iteration-fails-can-two-different-scans-succeed) · [Variable timings](#changing-every-duration) · [Using learned coefficients](#how-far-the-fitted-phase-model-transfers) |
| Is exact key retrieval enough? | [Seven laws and 16 seeds](#learning-to-retrieve-and-predict-a-second-pulse) · [Changing attention at deployment](#why-hardening-attention-after-training-can-hurt) |
| How far can a parallel correction go? | [Sharp boundary](#moving-the-forecast-boundary-by-one-round) · [Fitted comparisons](#matched-scans-on-96-fitted-controllers) · [Projection and stopping](#which-coordinates-should-newton-update) |
| Will more labels help? | [Three limits](#when-to-spend-on-labels-and-when-to-add-a-round) · [Joint lower bound](phase_tradeoff.md) · [Finite-length constants](phase_constants_test.md) |
| Can the model infer a new system from a noisy calibration? | [Precision and support](settings.md) · [Choosing the settings](calibration_design.md) · [Replication](#changing-the-system-and-the-duration-together) |
| What if a longer history means weaker observations? | [Linear measurement theorem](evidence.md) · [Attention and averaging](weak_signals.md) · [Two measurements per block](#compressing-evidence-of-a-changing-sign) · [Learning the filter](#from-noisy-signs-to-a-learned-filter) |
| Which affine states can retain a weak signal? | [Polygons and disks](#can-a-bounded-affine-recurrence-retain-the-evidence) · [Polynomial heads](polytopes.md) |
| How many readings does the filter need? | [Irregular durations](#when-to-spend-more-measurements-on-the-end) · [Reusing two measurements](#how-much-can-the-decoder-improve-at-a-fixed-measurement-budget) · [Signed pairing](#what-adaptive-measurements-buy) |
| What if we have to learn the duration law? | [Calibration data and measurement budgets](#more-calibration-examples-or-more-test-measurements) · [Smooth spacing](#changing-the-spacing-continuously) |
| What replicated when measurements get weak? | [Training and statistical controls](#independent-sign-filter-replication) · [Costs on four GPUs](#does-the-update-need-a-sequential-implementation) · [One change per block](#averaging-over-possible-change-times) |

## The first 240 fits on four GPUs

The [unmodified screen](../configs/harness_screen.json) ran on four RTX PRO 6000 Blackwells after the SSH session was restored. Each of eight tasks used six arms and five fitting seeds with the same evaluation cases. All 240 completed. Replaying the saved weights reproduced all 173,165,520 scalar predictions exactly. **182 of 240** fits cleared the in-distribution criterion. This is a descriptive check. With five paired seeds the smallest two-sided sign-flip probability is 0.0625.

| Primary development endpoint | SwiGLU | GRU | CfC | Affine | Feedback | Example decay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Register accuracy | .8422 | .9688 | .9953 | .9914 | .9813 | .8172 |
| Dihedral accuracy | .2664† | 1 | 1 | .2445† | 1 | .2492† |
| Permutation accuracy | .2000† | 1 | 1 | .1914† | 1 | .1867† |
| Eight-state square accuracy | .1352† | 1 | 1 | .1297† | 1 | .1352† |
| Pendulum rollout RMSE | .1682 | .1693 | .1796 | .1816 | .1792 | .1856 |
| Switching rollout RMSE | .0784 | .1075 | .0983 | .0471 | .0480 | .0633 |
| Oscillator RMSE | .7873† | .7794 | .7101 | .7653 | .7293 | .8520‡ |
| Duffing RMSE | .6348† | .5502 | .5333 | .5477 | .5116 | .5823 |

† None of the five fits met ID. ‡ Two of five met ID. All other entries have five of five. Means include every fit. The example decay uses a single learned input-independent rate. The affine arm predicts rates and targets from the input, the feedback arm also uses hidden state, and CfC is a separate architecture.

Two controls change the interpretation. First, **three cells were perfect on all three random action tests at length 192**. Holding the length fixed and appending identity commands after the short prefix gave very different results. In dihedral, permutation and square order, mean final accuracy was 42.5%, 34.8% and 30.0% for GRU, 55.2%, 79.5% and 45.6% for feedback, and 81.9%, 88.3% and 60.1% for CfC. All short prefixes in those three arms were classified correctly.

Second, both affine and feedback more than halved the coarse switching error of GRU. Giving each network three updates under the same command reduced GRU to .0223, feedback to .0205 and affine to .0244. On the oscillator the coarse feedback error .7293 was close to the zero predictor's .7333. Eight subdivisions reduced it to .1262, compared with .1043 for GRU. On Duffing these fine scores were .0655 and .0739, respectively. A different number of model calls and attention positions changes the inference cost. These data do not establish a general advantage for state-dependent rates.

[Model means and ID counts](../results/sweeps/screen/report/summary.csv) · [All seeds and costs](../results/sweeps/screen/report/trials.csv) · [Detailed metrics](../results/sweeps/screen/report/metrics.csv) · [Common prefixes](../results/sweeps/screen/report/shared_prefix.csv) · [Archive and replay digests](../results/sweeps/screen/ml2.json)

## On switching, the strongest explanation is the clock

The apparent winner in a [one-seed Transformer pilot](../results/sweeps/hybrid_pilot/report/summary.csv) was a [two-stage exponential recurrence](hybrid_sweep.md). In a [fresh 12-seed check](stage_check.md) the benefit over ordinary GRU on the coarse grid reproduced, but the pilot did not establish a need for extra memory. Removing the first stage's carry made mean error slightly lower. With the same model sizes and physical input, a three-step GRU beat one two-stage update.

![Seed means on coarse and refined grids and seven prespecified contrasts with paired intervals](../results/sweeps/switching.png)

All 96 fits passed both ID tests. Each used 384 updates at width 32. Each evaluation seed shared the same 192 switching paths with the other seeds. The interval shift changes the duration of a command from 0.15–0.35 in training to 0.55–0.65 at evaluation. The score is free-running RMSE over 24 physical endpoints. The refined model receives only the same inputs, including the true initial state, and predicts its own intermediate observations.

| Comparator | Mean RMSE | Reduction from switching to two stage | 95% paired interval | Holm p |
| --- | ---: | ---: | ---: | ---: |
| Two-stage reference | 0.0592 | | | |
| No first-stage carry | 0.0548 | −0.0044 | [−0.0102, 0.0013] | 0.3662 |
| Constant gate time | 0.1392 | 0.0800 | [0.0506, 0.1094] | 0.0034 |
| Two stacked GRUs | 0.1710 | 0.1118 | [0.0823, 0.1414] | 0.0034 |
| Low-rank feedback | 0.0576 | −0.0016 | [−0.0065, 0.0033] | 0.4771 |
| Full feedback | 0.0706 | 0.0114 | [−0.0003, 0.0231] | 0.2207 |
| Input-only affine | 0.0653 | 0.0061 | [−0.0019, 0.0142] | 0.3662 |
| GRU, three updates | 0.0471 | −0.0121 | [−0.0198, −0.0044] | 0.0342 |

For context, one ordinary GRU update averaged 0.1833. With three updates the two-stage model averaged 0.0301, low-rank feedback 0.0304, and no carry 0.0322. These additional numbers are descriptive. The seven paired sign-flip tests above share one Holm family. Ordinary coarse GRU contrasts form a separate family. Intervals measure fitting variation conditional on this single physical law and case bank. There is no evidence here that an extra recurrent state is the unique source of improvement.

[Seed pairs](../results/sweeps/stage_check/contrast_seeds.csv) · [Seven contrasts](../results/sweeps/stage_check/contrasts.csv) · [Ordinary GRU comparisons](../results/sweeps/stage_check/report/paired.csv) · [Every metric](../results/sweeps/stage_check/report/metrics.csv)

## Stress testing state tracking

The sparse-label pilot is a separate kind of extrapolation. Only three of 24 fits passed ID. Five of the 16 structured fits recovered every discrete transition and color, including two with poor short accuracy. Each has a proven failure on a clean word of length at most 37. For these five models a correction computed from the weights suffices for all lengths under the stated arithmetic and perturbation assumptions. A simple discrete table is also exact. A training-only suffix lookup succeeded on three of four schedules. The evidence supports separating learning from execution, with no general advantage over symbolic inference.

[Proof, comparison figure and executable counterexamples](sharpening.md) · [Design for the multi-seed test](action_protocol.md)

We can also ask what the **labels alone** determine. On the eight-state pilot, 9,104 unique labeled prefixes suffice to identify all future outputs among machines through 11 states. A 12-state machine matches every training label and disagrees at token seven. On [twelve more samples](boundary.md#replication-on-twelve-more-training-draws), a uniform schedule always gave the same boundary, and a mixed short-prefix schedule gave a lower boundary twice. In contrast, late labels alone admit a nine-state machine that is wrong after arbitrarily many waits. These results assume noiseless, deterministic, finite-state dynamics with binary outputs.

With the explicit prior that some operation is an identity, [training-only recovery](identification.md) succeeded on all 48 late-label draws across four systems. Direct matching of suffixes abstained on all 48. When the identity was removed, all 48 identity-assisted fits were rejected. The [integer correction](integer_execution.md) can execute all five correctly recovered neural rules using five-bit state coordinates under its stated rounding assumptions.

## Physical models at long intervals

These are single-seed results from [ten models on each of four systems](../results/sweeps/clock_pilot/report/summary.csv). Each gets 384 updates. Training durations are 0.18–0.30 and x8 durations are 1.44–2.40. A coarse prediction sees the long interval once. A refined prediction receives eight identical commands with one eighth the duration, without observing any response. Read the table by row.

| System | Linear change of basis | Nonlinear change | Damped | GRU, eight updates | Feedback midpoint, eight updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two filters in cascade | 0.0439 | 0.0464 | 0.0491 | 0.0689 | 0.0641 |
| Linear oscillator | 0.0715 | 0.0736 | 0.0263 | 0.1456 | 0.0763 |
| Duffing | 0.1380 | 0.1060 | 0.1594 | 0.1094 | 0.0665 |
| Bistable relay | 0.1777 | 0.1842 | 0.1740 | 0.0915 | 0.0761 |

All first three columns are one update. The [paired dynamics](clock_sweep.md) use the same context and parameter counts in the linear and nonlinear changes of basis. Nonlinearity helped on Duffing in this seed, yet a subdivided feedback predictor was substantially better. Exact duration composition cannot rescue an unsuitable vector field. The [separate two-coordinate neural field control](../results/sweeps/field_pilot/report/metrics.csv) illustrates a different risk. A bilinear-in-controls field on the oscillator went from 6.16 RMSE with one RK4 step to 0.0545 with eight. The [field](../fields/controls.py) uses learned derivatives, no target equations, a two-dimensional latent state, and four function evaluations per RK4 step. Its smaller width in state and stronger structural assumptions preclude a matched-parameter interpretation.

## More steps and different spacing answer different questions

![Free rollout at several resolutions and a fixed-count comparison across interval spreads](../results/sweeps/timing.png)

In the [post-hoc refinement experiment](refinement.md), two steps per command gave the lowest mean error for **each of the eight architectures**. The 32 shared cases come from the preceding dt2 study. Both two and three substeps bring every duration back into the training range. Six push every duration below it. Recomputed one- and three-step predictions matched the stored paths exactly.

| RMSE | 1 step | 2 steps | 3 steps | 4 steps | 6 steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRU | 0.1882 | 0.0392 | 0.0465 | 0.0725 | 0.1013 |
| Two stage | 0.0595 | 0.0249 | 0.0308 | 0.0369 | 0.0445 |

In the trained two-stage model, setting the first gate's clock to one at inference raised mean RMSE from 0.0595 to 0.0752. Doing this to the second gate alone raised it to 0.1660. Both together gave 0.1895. Removing first-stage carry acutely gave 0.0816. The separately retrained no-carry version compensated well in the main study. A trained network can rely on a pathway that another network can learn to do without.

The [equal-count experiment](partition.md) used 48 fresh eight-command paths, 24 updates, identical controls and identical physical endpoints. Each command lasted 0.72. Narrow spans were permutations of (0.20, 0.24, 0.28), wide spans of (0.04, 0.24, 0.44). Both orders contributed to each RMSE. The narrow schedule stayed within training support. The wide one included both shorter and longer durations. Numbers describe the same 12 training seeds as the main switching study.

| Model | Narrow | Wide | Change | Holm p |
| --- | ---: | ---: | ---: | ---: |
| GRU | 0.0329 | 0.0596 | +81% | 0.0039 |
| Two stacked GRUs | 0.0317 | 0.0563 | +77% | 0.0039 |
| Fixed gate clock | 0.0271 | 0.0555 | +105% | 0.0039 |
| Full feedback | 0.0276 | 0.0322 | +17% | 0.0039 |
| Low rank | 0.0266 | 0.0304 | +14% | 0.0039 |
| Two stage | 0.0253 | 0.0270 | +7% | 0.3457 |
| No carry | 0.0280 | 0.0296 | +6% | 0.2329 |
| Affine | 0.0278 | 0.0286 | +3% | 0.3457 |

These eight tests measure sensitivity within each model. They do not establish differences between models or prove insensitivity. The [follow-up](time_gates.md) tests differences in penalties directly. A single case bank limits these estimates.

[Raw refinement scores](../results/sweeps/refinement/scores.csv) · [Equal-count scores](../results/sweeps/partition/stage_check/scores.csv) · [Paired penalties and intervals](../results/sweeps/partition/stage_check/penalties.csv)

## Hidden states within a time step

The [integrated model](integral.md) averages an evolving filter when setting a second state's rate or target. Its exact versions had tiny subdivision discrepancies in the [held-command check](../results/sweeps/partition/integral_clock/summary.csv). All eight [event variants](../results/sweeps/integral_clock/report/summary.csv) failed the oscillator ID gate. On the filter cascade, the exact target route gave x8 RMSE 0.1029 compared with 0.1217 using the new endpoint, yet the paired linear change of basis reached 0.0439. In the [residual experiment](../results/sweeps/integral_hybrid/report/summary.csv) integrated rate and target got 0.0591 and 0.0587 respectively on switching. A version resetting the target filter every step got 0.0576. These results share the pilot training and case bytes. There is little support from this seed for the necessity of the extra history.

## Measured oscillator and the cost of resetting state

The [second circuit](silverbox.md) is a real electronic oscillator sampled on a fixed grid. It can probe amplitude and sequence length, without the time variation used in the switching study. In the initial 60-window phase check, the 23-coefficient nonlinear autoregression (NARX) scored **12.59 mV**, followed by the strongest neural pilot at **12.99 mV** (nonlinear paired dynamics). Eleven of 15 neural fits passed the ID check. The references used six complete fitting phases. They use previous response measurements as features only during fitting for ARX and NARX. At evaluation, each model sees only the excitation and its own state.

For a [longer check](../results/sweeps/silver_history/scores.csv) we reused these frozen fits on the full seventh development phase, omitted its first 50 samples from scoring and kept the same remaining 8,142 targets for every column. Each finite window uses 32 input samples for warmup. Streaming uses all preceding excitations without resetting. This is a single training seed, a known development phase and a new way to group samples. All scores are mV RMSE.

| Model | 64 | 256 | 1,024 | Full |
| --- | ---: | ---: | ---: | ---: |
| NARX, 23 coefficients | 11.87 | 4.27 | 1.91 | 0.73 |
| Point GRU | 12.60 | 6.44 | 5.35 | 4.93 |
| Nonlinear pair | 12.05 | 6.27 | 5.18 | 4.97 |
| Linear ARX | 12.36 | 6.78 | 5.78 | 5.54 |
| Transformer with feedback | 12.63 | 6.87 | 5.98 | 5.58 |
| Transformer with GRU | 12.62 | 6.84 | 5.94 | 5.60 |
| TCN | 12.47 | 9.03 | 8.63 | 8.52 |
| Delay MLP | 18.89 | 18.89 | 18.89 | 18.89 |

The NARX advantage grows sharply when its state is allowed to settle. The delay MLP uses 32 excitation taps, so it has full context on every scored example and its error is unchanged. The [replication protocol](silver_lock.md) therefore includes both fixed resets and streaming, with the high-amplitude tail of the arrow as primary.

[Development neural scores](../results/sweeps/silver_pilot/report/summary.csv) · [Development reference scores](../results/sweeps/silver_pilot/references.csv) · [Evaluation code](../scripts/silver_transfer.py)

### Results on the two published Silverbox test records

![High-amplitude tail RMSE by reset window and an uninterrupted comparison on the published arrow record](../results/sweeps/silver.png)

The [locked evaluation](silver_lock.md) covered 13 neural models, 12 training seeds each, and four deterministic regressions. The [published split](https://github.com/MaartenSchoukens/nonlinear_benchmarks/blob/master/nonlinear_benchmarks/benchmarks.py#L204-L220) separates the training multisine data from the multisine test and the arrow. The primary measure is uninterrupted prediction on the last 8,475 samples of the arrow. Predictions start at the beginning of the record with zero history, so the tail uses all earlier excitations. The first 50 predictions of each record are excluded. The prefix and tail partition the scored arrow record. The tail is a high-amplitude region, with no claim that every input exceeds the training range.

All scores below are mV RMSE. Neural entries average 12 seeds. The ID column counts how many fits passed the training-region qualification check. All 156 fits produced finite full predictions on both records. The two unqualified model families remain visible.

| Model | ID | Multisine | Arrow | Prefix | Tail |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIR | — | 8.89 | 20.79 | 13.90 | 36.52 |
| Polynomial in excitation lags | — | 8.67 | 16.75 | 10.75 | 30.03 |
| ARX | — | 6.96 | 14.04 | 6.59 | 27.86 |
| NARX | — | **0.38** | **0.53** | **0.35** | **0.93** |
| Temporal convolution | 12 | 9.16 | 13.54 | 7.64 | 25.57 |
| Point GRU | 12 | 7.61 | 13.06 | 6.43 | 25.50 |
| Transformer GRU | 12 | 7.68 | 12.70 | 6.33 | 24.72 |
| CfC | 12 | 9.01 | 13.13 | 7.93 | 24.13 |
| Full feedback | 12 | 7.82 | 11.84 | 6.59 | 22.38 |
| SwiGLU | 0 | 47.81 | 47.19 | 37.85 | 72.27 |
| Two stage | 0 | 43.81 | 43.60 | 34.73 | 67.21 |
| Paired | 12 | 6.88 | 12.01 | 5.94 | 23.56 |
| Nonlinear pair | 12 | 6.39 | 11.27 | 5.54 | 22.12 |
| Damped pair | 12 | 8.54 | 12.99 | 7.22 | 24.56 |
| Integrated mean | 12 | 7.05 | 11.59 | 5.92 | 22.54 |
| Integrated square | 12 | 6.89 | 11.61 | 5.84 | 22.67 |
| Local square | 12 | 7.00 | 11.60 | 5.92 | 22.57 |

Only two of the [nine comparisons](../results/sweeps/silver_official/contrasts.csv) passed all criteria. The nonlinear pair improved on point GRU by **3.38 mV** [1.75, 5.00], Holm p = 0.0171. The integrated square model improved on temporal convolution by **2.89 mV** [1.79, 3.99], adjusted p = 0.00586. Its comparison to local square went the other way by 0.10 mV. The nonlinear pair improved on its simpler paired control by 6.1%, below the 10% threshold.

Full feedback beat the Transformer GRU on the tail in all 12 paired seeds, by **2.34 mV** [1.61, 3.07], adjusted p = 0.00439. The mean reduction of 9.46% fell short of the threshold. It also cost 0.27 mV on the prefix. These comparisons give no general evidence for a liquid advantage. With a complete history, NARX had roughly **24 times lower RMSE** than the best neural entry. Its fit used the past seven measured responses and their cubes as regressors. It used only its own predicted responses at test. Neural training used 64-sample windows with no response inputs. Different assumptions and fitting procedures matter on this single circuit.

**Verification.** A process interruption left 123 finished prediction archives. All were hashed, checked and retained. The remaining 37 were computed by the same [frozen prediction routines](../scripts/silver_transfer.py) during [recovery](../scripts/resume_silver.py). All 2,560 metric records were rederived from saved predictions. The [independent NARX check](../scripts/silver_verify.py) reconstructed the design from the original file, solved ridge regression using an augmented least-squares system, and used scalar predicted-output feedback. Its largest absolute deviation from the uninterrupted prediction was [1.33e−12 V](../results/sweeps/silver_official/independent.json). These records have now been examined. Any subsequent changes using them are development work.

[All 156 training trials](../results/sweeps/silver_replication/report/trials.csv) · [Every test score](../results/sweeps/silver_official/scores.csv) · [All reset conditions](../results/sweeps/silver_official/summary.csv) · [Per-seed contrasts](../results/sweeps/silver_official/pairs.csv)

## Changing one GRU gate closes much of the coarse-time gap

![The twelve paired seed errors and a two-by-two swap of the GRU retention law](../results/sweeps/gates.png)

The [direct comparison](time_gates.md) uses 12 new paired training seeds and 192 new evaluation cases. All 108 fits passed both ID checks. The four GRUs have the same 21,601 parameters, initialization, attention, proposal, reset, elapsed-time embedding and residual readout. At the reference duration 0.25 they have the same update and weight derivatives. They differ in how the proposal weight responds to elapsed time. [Derivation and prior work](gate_interpretation.md).

| Model | ID | dt1 | dt2 | dt2, three updates | Longer dwell | Long path |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard GRU | 0.0263 | 0.0893 | 0.1601 | 0.0415 | 0.0267 | 0.0313 |
| GRU, retention raised to time | 0.0162 | 0.0373 | 0.0683 | 0.0300 | 0.0187 | 0.0207 |
| GRU, scaled odds | 0.0182 | 0.0488 | 0.0885 | 0.0311 | 0.0200 | 0.0224 |
| GRU, linear weight | 0.0198 | 0.1014 | 0.5530 | 0.0402 | 0.0245 | 0.0254 |
| Input-only affine | 0.0155 | 0.0350 | 0.0572 | 0.0346 | 0.0188 | 0.0214 |
| Full feedback | 0.0140 | 0.0348 | 0.0653 | 0.0278 | 0.0176 | 0.0174 |
| Two stage | 0.0144 | 0.0362 | 0.0619 | 0.0345 | 0.0182 | 0.0203 |
| No carry | 0.0146 | 0.0337 | 0.0580 | 0.0346 | 0.0184 | 0.0210 |
| Fixed gate clock | 0.0239 | 0.0711 | 0.1273 | 0.0367 | 0.0254 | 0.0301 |

Raising retention to elapsed time reduced dt2 RMSE by **57.3%**. The paired gain was 0.0918 [0.0689, 0.1147], 12/12 wins, Holm p = 0.00391 over the eight unit-GRU comparisons. Scaling proposal odds also helped in all seeds. Directly multiplying proposal weight by time can overshoot and hurt in every seed on dt2. The ordinary GRU had higher ID error too. The next comparison isolates sensitivity to a change in timing on the same underlying paths.

### Holding elapsed time and compute fixed

A separate, new set of 192 trajectories uses the [same three-span test](partition.md). The primary statistic subtracts the candidate's wide-minus-narrow penalty from the comparator's, pairing within seed. Positive favors the candidate. Intervals are unadjusted paired 95% Student intervals. Holm correction covers nine comparisons. Passing also requires 0.005 absolute benefit, a positive lower bound, all pairs ID-qualified and better absolute wide error.

| Comparator → candidate | Penalty reduction | 95% interval | Holm p | Passed |
| --- | ---: | ---: | ---: | --- |
| GRU → power | 0.01380 | [0.00917, 0.01842] | 0.0044 | Yes |
| GRU → odds | 0.01234 | [0.00840, 0.01628] | 0.0044 | Yes |
| GRU → linear | 0.00484 | [−0.00185, 0.01153] | 0.2861 | No |
| Linear → power | 0.00895 | [0.00524, 0.01267] | 0.0073 | Yes |
| Odds → power | 0.00145 | [0.00025, 0.00266] | 0.0615 | No |
| Fixed gate clock → two stage | 0.02251 | [0.01855, 0.02646] | 0.0044 | Yes |
| Power → two stage | 0.00572 | [0.00343, 0.00801] | 0.0059 | Yes |
| Two stage → no carry | −0.00080 | [−0.00203, 0.00044] | 0.2861 | No |
| Feedback → affine | 0.00209 | [0.00062, 0.00357] | 0.0449 | No |

The standard GRU went from 0.03142 on narrow spans to 0.05205 on wide ones. Power went from 0.02766 to 0.03449, two stage from 0.02754 to 0.02866. Odds and power have different subdivision behavior with fixed coefficients. Their difference in sensitivity missed the decision rule. Two stage retained some advantage over power, yet the first-stage history comparison remained inconclusive. The small affine penalty came with slightly *higher* absolute wide error than full feedback.

**Switching the law after training recovered little.** With the standard weights, replacing only the gate at evaluation changed wide error from 0.05205 to 0.05009. With weights trained on power updates, reverting to standard at evaluation raised it from 0.03449 to 0.05838. This implicates the interaction of the gate and fitting. These swaps are descriptive. All findings in this section concern one synthetic process at width 32 and 384 updates. Many different time rules could still work.

[Every standard score](../results/sweeps/time_gates/report/metrics.csv) · [Standard paired tests](../results/sweeps/time_gates/report/paired.csv) · [Paired timing contrasts](../results/sweeps/gate_intervals/contrasts.csv) · [Every seed pair](../results/sweeps/gate_intervals/pairs.csv) · [Clock swaps](../results/sweeps/gate_intervals/summary.csv)

## Do the new clocks help on a different system?

The [clocked pair](paced.md) adds an evolving filter to control the speed of each two-coordinate mode. All [24 event fits](../results/sweeps/paced_clock/report/summary.csv) passed ID with the same input and target digests as the previous four-system pilot. All [six pointwise Silverbox variants](../results/sweeps/paced_silver/report/summary.csv) passed as well. For the fixed-duration test, the largest [RMS discrepancy from equal subdivision](../results/sweeps/partition/paced_clock/summary.csv) across all systems was below 2.7e−7 for the integrated and local rules. Freezing speed at the new endpoint gave discrepancies up to 0.0681.

| x8 endpoint RMSE, single seed | Integrated mean | Local mean | Integrated square | Local square |
| --- | ---: | ---: | ---: | ---: |
| Cascade | 0.0632 | 0.0548 | 0.0656 | 0.0569 |
| Oscillator | 0.0583 | 0.0537 | 0.0698 | 0.0547 |
| Duffing | 0.1538 | 0.1246 | 0.1279 | 0.1221 |
| Relay | 0.1684 | 0.1651 | 0.1499 | 0.1664 |

The event model can now fit the oscillator. It still loses on x8 to a task-informed damped model at 0.0263. The local alternative discards the clock's history and has lower mean error in seven out of eight within-power comparisons. The one exception on the relay is an exploratory lead. Every variant includes the main recurrent pair.

## When training cannot identify the clock

![Error floors for two systems differing by a whole turn or by 32 turns per nominal interval](../results/sweeps/alias_floor.png)

On the [paired oscillators](aliasing.md) the difference between laws is one extra revolution per nominal time unit. Every possible control sequence on a regular grid yields the same observations in both systems. The fitted, frequency-informed models with the two different branch assumptions have the same ID RMSE of 0.04261. Yet on the slow branch alone at 1.5 times the nominal interval, they score 0.0498 and 0.8619. This ranking depends on which world is tested. During free rollout the branch is hidden. The learner sees only the initial state and commands.

**What is unavoidable?** For two equally weighted laws, the best common prediction is their pointwise midpoint. The minimum joint RMSE is half the RMS separation. This bounds the maximum of the two errors too. We can calculate the population version analytically. For the complex states in the two laws let $C_{ij,n}=\mathbb{E}[z_{i,n}\overline{z_{j,n}}]$, starting at zero. The command multipliers $a_i,a_j$ depend on the same new random mode. The new random center is independent of both the past and the mode, with mean zero and variance $1/3$. Thus

$$
C_{ij,n+1} = \mathbb{E}[a_i\overline{a_j}] C_{ij,n}
+ \mathbb{E}[(1-a_i)\overline{(1-a_j)}]/3 .
$$

Average $C_{00,n}+C_{11,n}-2\operatorname{Re}C_{01,n}$ over the 24 endpoints, divide by eight, and take the square root. The eight accounts for two real coordinates and the squared half-distance. This is the root of the average MSE. The population calculation assumes ideal continuous uniform draws and equal branch probabilities. A separate [quadrature test](../tests/test_alias_bound.py) integrates the short-horizon generator directly.

| Interval | 192 common trajectories | Exact population |
| ---: | ---: | ---: |
| 1.125 | 0.35610 | 0.34701 |
| 1.500 | 0.43330 | 0.42537 |
| 2.000 | 0 | 0 |

Changing the two observed times to 31/32 and 33/32 lets the two original laws be distinguished. A second pair with **32 extra turns** still agrees at both times, and the population bound is **0.52073** at 65/64, *between* the training times. The [signed-duration argument](transport.md) explains which times exact injective maps determine and how approximate inverses can amplify error. A finite sample only constrains the map at sampled states and commands.

[Population curves](../results/sweeps/alias_population.csv) · [Calculation](../scripts/alias_bound.py) · [All regular fits](../results/sweeps/alias_regular/report/metrics.csv)

### What happens when we vary the training time?

The [new fits](../results/sweeps/alias_varied/report/metrics.csv) saw durations just 3.125% above or below nominal. For each method, two separate models learn from observations of the slow and fast worlds respectively. Each produces trajectories for both tests, using only the command history and the initial state. For the same model the two stored rollout predictions matched bit for bit. One-step predictions see the current true state and need not match. The 12 seeds share evaluation inputs. Values are means of per-seed **joint RMSE**, the square root of the average of the two correctly assigned world MSEs. Lower is better. The 0.43330 reference concerns a single shared prediction when training observations cannot distinguish the laws. It is possible to beat it with varied observations.

| Model or decision rule | 1.125× | 1.5× | 2× |
| --- | ---: | ---: | ---: |
| Regular-grid midpoint bound | 0.35610 | 0.43330 | 0 |
| SwiGLU | 0.51915 | 0.83119 | 0.99670 |
| GRU | 0.52001 | 0.82235 | 1.00132 |
| Time-scaled GRU | 0.51357 | 0.79617 | 0.86667 |
| GRU with scaled odds | 0.51637 | 0.80520 | 0.91898 |
| Affine relaxation | 0.51576 | 0.79796 | 0.88956 |
| Full feedback | 0.51326 | 0.79476 | 0.85686 |
| Two stage | 0.51453 | 0.78691 | 0.83703 |
| Always assume slow frequency | 0.49119 | 0.59542 | 0.05455 |
| Always assume fast frequency | 0.46572 | 0.59817 | 0.05599 |
| Choose the lower training loss | 0.05802 | 0.05579 | 0.05022 |
| Informed complex least squares | <1e−7 | <1e−7 | <1e−7 |

All 216 paired fits passed ID. The seven Transformer variants still had substantially higher ID error on the fast oscillator (0.132–0.134) than on the slow one (0.025–0.027). Their predictions differed between fitted worlds, with separations ranging from 0.292 to 0.393 at 1.5×. The true separation was 0.867. The [timestamp intervention](time_input.md) targets this limitation. Failing to beat the midpoint cannot establish that no timing information was learned.

The two informed, four-parameter controls learned identical weights and had exactly equal training loss traces in the regular cohort. Averaging their outputs then gave 0.43494 at 1.5×. With variation, training loss [selected the right branch](../results/sweeps/alias_scores/selection.csv) for all 24 world–seed pairs. This was the only positive decision in the [family of ten tests](../results/sweeps/alias_scores/contrasts.csv), with a paired improvement over the midpoint bound of 0.37751 [0.37692, 0.37810] and Holm p = 0.00488. The controls are given the exact form, the center and two candidate frequency bands. Their success says little about general-purpose sequence learning.

### Compose the observed maps instead

![Same number of forward and reverse steps, different errors depending on their order](../results/sweeps/ordering.png)

The [follow-up](transport.md) uses the same training and test arrays. It assumes a fully observed two-dimensional state and a held drive with binary mode. It learns two maps per mode, with or without a shared nonlinear change of coordinates. It receives neither the center nor the rotational law. Integer combinations of observed intervals give new times. A negative coefficient means applying an inverse. The whole matrix calculation can be combined into one update on the state. This procedure supports a specific grid of evaluation times.

| Model | Parameters | Slow ID | Fast ID | Joint 1.125× | Joint 1.5× | Joint 2× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Affine updates | 32 | 0.00026 | 0.00031 | 0.00454 | 0.00174 | 0.00035 |
| Nonlinear coordinates | 354 | 0.00707 | 0.00736 | 0.03479 | 0.01937 | 0.00965 |
| Affine least squares | 32 | | | 2.23e−8 | 2.27e−8 | 2.00e−8 |

The 48 new fits passed ID and both [joint comparisons](../results/sweeps/transport_scores/contrasts.csv) cleared the regular-grid bound, Holm p = 0.00098. Recomputing the paths from combined matrices and the frozen coordinate transforms gave exactly the stored predictions. Keeping intermediate times small helped in all [four order comparisons](../results/sweeps/transport_scores/orders.csv), adjusted p = 0.00195 each. On the double interval no inverse is needed and the orders agree. Least squares on the full labeled training set already fits a correct model class, so the direct affine solution is the best choice on this system.

[All paired oscillator scores](../results/sweeps/alias_scores/scores.csv) · [48 signed map fits](../results/sweeps/transport/report/summary.csv) · [Every order comparison](../results/sweeps/transport_scores/scores.csv) · [Per-fit numerical checks](../results/sweeps/transport_scores/differences.csv)

### How much does the known coordinate system matter?

The [next pilot](deformations.md) drew a fresh pair of oscillators, then changed the observed coordinates or made angular speed depend on the state. All 36 fits passed ID. These joint 1.5× errors describe a **single sampled law** in each condition.

| Condition | Least squares | Fitted affine | Learned coordinates | Feedback | Two stage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 2.10e−8 | 0.0015 | 0.0215 | 0.8743 | 0.8313 |
| Distorted sensor | 0.2582 | 0.2626 | 0.1706 | 0.9662 | 0.9301 |
| State-dependent speed | 0.2111 | 0.2079 | 0.1826 | 1.2483 | 1.2638 |

The two nonlinear examples motivate the [replication over systems](coordinates.md). This time grouping positive steps first was slightly better on the plain example, whereas interleaving was better on both nonlinear examples. The analytical bound on error growth does not guarantee the ordering of actual errors. The [pilot report](../results/sweeps/deformation_pilot_scores/summary.csv) also includes the combined input amplitude and timing shift.

## What did the Transformer learn?

![Teacher errors before and after rescaling time and a comparison of five ways of collecting the same number of examples](../results/sweeps/queries.png)

The same five Transformers can give **worse direct predictions yet teach a much better timing rule**. The first two columns below use ID rollout error on the fast oscillator alone. Each remaining column gives joint RMSE at 1.5×, averaged over 12 training seeds. Both branches get separate fits throughout. All 120 new fits pass ID.

| Last sublayer | Raw ID | Scaled ID | Raw direct | Scaled direct | Clipped direct | Training inputs | Own trajectories |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | 0.1324 | 0.0235 | 0.8312 | 2.2047 | 0.8667 | 0.0534 | 0.0383 |
| GRU | 0.1343 | 0.0255 | 0.8224 | 1.9519 | 0.8627 | 0.0682 | 0.0612 |
| Timed GRU | 0.1330 | 0.0255 | 0.7962 | 1.9454 | 0.8363 | 0.0684 | 0.0613 |
| Full feedback | 0.1333 | 0.0265 | 0.7948 | 1.8099 | 0.8307 | 0.0703 | 0.0586 |
| Two stage | 0.1334 | 0.0263 | 0.7869 | 1.9412 | 0.8242 | 0.0683 | 0.0603 |

**Timestamp encoding.** The [only fitting change](time_input.md) rescaled the two observed durations to −1 and +1 at the input embedding. The weights at initialization, command arrays, training recipe and physical duration in the rest of the model are fixed. At 1.5× the new feature equals 16. [Clamping](calibration.md) it to the training range repaired much of the direct error. Clipped predictions still exceeded the regular-grid bound of 0.4333. At **twice** the interval, asking for the two observed steps in succession instead gave 0.0344–0.0382. All intermediate states came from the model itself. One direct scaled prediction gave 3.0975–3.6165 there.

**A smaller predictor.** The last two columns replace the teacher at inference with four affine maps fitted to its outputs. The first fit uses the inputs of 2,048 training sequences, including original previous states. The second uses only [synthetic commands and the teacher's predictions](queries.md), for 32 trajectories of 24 steps. Each student gets an explicit signed composition rule, knows the two training times and the mode alphabet, and assumes a fully observed affine state. The code has no access to true intermediate states during test prediction. With raw-time teachers the same synthetic procedure gave 0.5555–0.5601. The strongest teacher for this purpose was SwiGLU. With original response labels available, ordinary least squares on the same 2,048 training examples gave **2.37e−8**.

All five ID improvements and all five training-input projections against the reference passed their [respective comparisons](../results/sweeps/input_scores/contrasts.csv). All five direct tests failed in the opposite direction. The [five synthetic estimates](../results/sweeps/clock_queries/contrasts.csv) passed as well. Each family gave adjusted two-sided p = 0.00244 per model. These are post-hoc diagnostics on the same laws. They show recoverable information under an additional structural assumption. They do not establish that a teacher uses the signed rule internally.

**Matched probe counts.** Changing the order of exactly the same synthetic input vectors increased mean error for every teacher. All 12 paired differences per teacher favored intact histories. At just two complete trajectories, the five students had mean errors of 0.113–0.141. A single trajectory was unreliable, with mean error as high as 5.67. One-token responses to the original states, fresh feedback using a single token at a time, and random-state queries all fared worse at 768 transitions. [Seventeen of twenty contrasts](../results/sweeps/query_context/contrasts.csv) passed, each with adjusted p = 0.00977. The remaining three involved full feedback and had wide confidence intervals spanning zero. Matching the number of fitted transitions does not match the cost of generating the queries.

**Checkpoint verification.** The [export](../scripts/export_calibration.py) recreated all 120 double-precision matrices exactly and wrote standard PyTorch weights. All 240 new [checkpoint evaluations](../results/sweeps/calibration/report/trials.csv) passed ID and all 30,965,760 replayed outputs were identical. The maximum absolute deviation from the archived double-precision paths was 1.04e−5 in float32. Every matched student beat its [clipped teacher](../results/sweeps/calibration_scores/contrasts.csv) on 1.5×. One timed-GRU evaluation was interrupted and resumed. Treat its paired statistic as descriptive. The native report withholds inference when a pair includes a restart.

[Every fitted model and shift](../results/sweeps/input_scores/scores.csv) · [Every synthetic probe comparison](../results/sweeps/clock_queries/scores.csv) · [Context controls](../results/sweeps/query_context/summary.csv) · [Precision checks](../results/sweeps/calibration_scores/precision.csv)

## Replication over twelve new systems

All 432 [new fits](../results/sweeps/coordinates/report/trials.csv) qualified on ID. Each seed draws fresh dynamics, training examples, paths and weights. Every model trains separately on each law. These are **replications over systems**, with no claim that a single model infers unseen coefficients without retraining. The main table shows mean joint error at 1.5×. Each cell averages the 12 independent blocks.

| Predictor | Plain oscillator | Distorted sensor | Speed depends on state |
| --- | ---: | ---: | ---: |
| Least squares on true labels | 2.26e−8 | 0.447 | 0.266 |
| Fitted affine maps | 0.0016 | 0.485 | 0.272 |
| Linear change of coordinates | 0.0019 | 0.461 | 0.270 |
| Shared nonlinear coordinates | 0.0081 | 0.278 | 0.269 |
| Command-dependent nonlinear coordinates | 0.0219 | 0.275 | 0.257 |
| Scaled SwiGLU | 2.400 | 2.483 | 2.368 |
| Projection of SwiGLU | 0.0623 | 0.440 | 0.293 |
| Scaled feedback | 2.147 | 2.015 | 2.273 |
| Projection of feedback | 0.0701 | 0.471 | 0.294 |

For the **distorted sensor**, the command-dependent model improved on least squares by 0.1721 [0.0992, 0.2450], Holm p = 0.00586. It also beat the linearized version. The shared nonlinear version was close, difference 0.0030 [−0.0134, 0.0195], adjusted p = 0.689. A fixed distortion is exactly the case where shared nonlinear coordinates make sense. With the drive also enlarged, joint errors rose to 0.479 and 0.496 for the two nonlinear models and 0.833 for least squares.

For **state-dependent speed**, the mean improvement over least squares was only 0.0089 [0.0043, 0.0135], adjusted p = 0.00586. It missed the 10% practical threshold and reversed at 1.125×. Combining larger drive and longer intervals produced 0.888 vs 0.896. The shared mechanism is insufficient here. Overall seven of the [twelve planned comparisons](../results/sweeps/coordinates_scores/contrasts.csv) passed the custom decision criteria. One of the affine sensor fits was interrupted after 59 completed optimizer updates and restarted on its original seed. Treat the corresponding contrast as exploratory. Other contrasts did not require that fit.

[All 12 system draws](../results/sweeps/coordinates_scores/laws.json) · [Seed pairs](../results/sweeps/coordinates_scores/pairs.csv) · [All seven shifts and order controls](../results/sweeps/coordinates_scores/summary.csv)

## How much state survives a reverse step?

The [scalar-only study](latent_replication.md) removes all state observations. Starting at zero, the model gets only commands and durations. It sees one output channel during training. The two oscillator branches differ by a full turn per nominal interval. Modes can change both damping and the axes of the rotation. The cascade has a different physical law. Each true state has dimension two. Training intervals are 31 and 33 ticks, so a new command lasting 32 ticks is **inside the range**, yet difficult to construct. Two nominal intervals are easy to compose as 31 plus 33.

| Predictor | Oscillator ID | 1× | 1.5× | 2× | Cascade ID | 1× | 1.5× | 2× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short-response regression | 2.17e−8 | 3.14e−7 | 1.57e−7 | 2.91e−8 | 2.32e−8 | 6.11e−7 | 3.04e−7 | 3.33e−8 |
| Two learned coordinates | 0.000055 | 0.000335 | 0.000136 | 0.000075 | 0.000058 | 0.00130 | 0.000526 | 0.000089 |
| Three learned coordinates | 0.000672 | 28,410 | 0.0693 | 0.000767 | 0.000496 | 6,897 | 0.0803 | 0.000702 |
| Transformer GRU | 0.0218 | 0.0767 | 0.800 | 0.797 | 0.0185 | 0.0529 | 0.404 | 0.449 |
| Transformer feedback | 0.0199 | 0.0644 | 0.763 | 0.766 | 0.0224 | 0.0531 | 0.371 | 0.421 |

Each entry is a mean across 12 blocks. The oscillator metric pools both branches within each block. The [regression](realization.md) uses the first three time points of each labeled training path to estimate the impulse response, then recovers the modes in a common basis. Its estimated rank was two in all [36 cases](../results/sweeps/latent_replication_scores/diagnostics.csv). The **known linear class and near-noiseless labels** make it a particularly strong baseline. Deriving the same small matrices from synthetic pulses to a Transformer proved unreliable. For example, the warmed GRU estimates qualified on oscillator ID in all twelve blocks yet averaged 790,000 error at 1.5×.

Of 324 fits, 306 produced finite predictions, 298 passed ID and [18 produced nonfinite predictions](../results/sweeps/latent_replication/report/attempts.csv). Replaying the weights reproduced all 18 failures. Twelve were one-dimensional models on the fast oscillator. Four were larger models on that oscillator and two were eight-dimensional models on the cascade. All two- and three-dimensional models qualified. At 1.5× the two-dimensional model beat the three-dimensional model, GRU, feedback and a simple reuse of the longer learned step in every block on each endpoint. Those eight [contrasts](../results/sweeps/latent_replication_scores/contrasts.csv) cleared the criteria. The remaining four did not. The four-state cascade had an especially wide interval and the other three comparisons had incomplete pairs.

### Reducing the fitted model before changing the clock

![Failure counts and errors before and after projecting away weakly expressed state directions](../results/sweeps/balancing.png)

We then [reused the weights](balance.md) of all 144 two-, three-, four- and eight-dimensional models, including six that produced nonfinite values. A finite-horizon version of balanced truncation estimates which directions the commands can excite and the output can reveal. Keeping singular values at least 1% of the largest retained exactly two directions in every fit. This calculation uses no new measurements. The 5% rule made identical choices. The 0.1% rule retained extra directions in 85 fits.

At 1×, 73 of the original 144 path banks had nonfinite predictions or RMSE exceeding ten times that of the zero predictor. Switching to float64 removed nonfinite values but left **all 73** above the threshold. After the 1% reduction there were zero such cases on any grid. At 1.5× the median error dropped from 0.0769 to 0.000520. This is an exploratory diagnosis on systems with a common true dimension. Our [counterexamples](conditioning.md) show why the failure can be severe even for commuting contractions. They also show a limitation for genuine continuous systems whose state is only partly visible.

[All bank errors](../results/sweeps/balancing/scores.csv) · [Singular spectra](../results/sweeps/balancing/ranks.csv) · [All thresholds and precisions](../results/sweeps/balancing/summary.csv) · [Test on other dimensions](orders.md)

## Changing fractional time without retraining

The [12-seed replication](fractional_replication.md) trained **336 models** with every command lasting one unit. Of those 301 qualified on ID. All 96 GRU and feedback models with event attention qualified. Every model completed and the harness reproduced 13,934,592 predictions exactly. We then evaluated different [continuations of each frozen cell](fractional.md). Across 240 recurrent models, all seven rules that should reproduce training-grid outputs matched exactly. The largest RMSE discrepancy from explicit repetition at two units was 1.59e−7 for the five rules with that property. All [13,536 score rows](../results/sweeps/fractional_replication_scores/scores.csv) were finite.

![Two evaluations per command at fixed training accuracy, with an informed damped system for context](../results/sweeps/fractional.png)

A quadratic through the current hidden state and the next two states beat **both** linear interpolation and a full step followed by a fractional gate on the cascade, oscillator and Duffing system. This held for GRU and feedback, with twelve wins in every one of those twelve comparisons and Holm p = 0.00781. On the relay no matched comparison cleared the criteria. At 1.5 steps the remainder rule beat quadratic for the feedback cell by 0.00127 [0.00049, 0.00205]. On the mixed grid the direction changed.

| System and cell | ID | 1.5× linear | 1.5× remainder | 1.5× quadratic | 1.5× cubic | 96 mixed, quadratic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cascade GRU | 0.0096 | 0.0240 | 0.0196 | 0.0168 | 0.0171 | 0.0203 |
| Cascade feedback | 0.0091 | 0.0252 | 0.0204 | 0.0176 | 0.0182 | 0.0232 |
| Oscillator GRU | 0.0311 | 0.2516 | 0.3439 | 0.1505 | 0.1040 | 0.0961 |
| Oscillator feedback | 0.0282 | 0.2522 | 0.2787 | 0.1383 | 0.0956 | 0.0889 |
| Duffing GRU | 0.0321 | 0.1554 | 0.1841 | 0.1136 | 0.0931 | 0.1162 |
| Duffing feedback | 0.0247 | 0.1585 | 0.1483 | 0.0990 | 0.0760 | 0.1070 |
| Relay GRU | 0.0371 | 0.0719 | 0.0713 | 0.0711 | 0.0712 | 0.2204 |
| Relay feedback | 0.0333 | 0.0608 | 0.0593 | 0.0605 | 0.0605 | 0.1745 |

These are full-path RMSE means. ID and the 1.5× paths have 24 commands. The last column uses 96 commands at durations between 0.25 and 1.75 units. Quadratic and its two matched controls each use two cell evaluations per command. Median times to score the **entire six-split bank** for linear, remainder, quadratic and cubic were 101, 113, 102 and 119 ms for GRU and 114, 112, 115 and 138 ms for feedback. These are CPU observations during concurrent work. Cubic uses a third evaluation. Its advantage over quadratic cleared the criteria for the oscillator and Duffing system in both cells.

**How much depends on the architecture?** With quadratic continuation, feedback beat GRU on Duffing by 0.0146 [0.0056, 0.0236] and on relay by 0.0105 [0.0066, 0.0145], both adjusted p = 0.00439. The oscillator benefit of 0.0122 missed the 10% threshold. On cascade the estimate favored GRU with an interval crossing zero. These comparisons involve different training accuracy. Pointwise encoding without attention was competitive on all four systems. On relay, for example, the 96-command feedback error fell to 0.0582 without attention. The informed damped pair remained stronger on the oscillator at 1.5× with RMSE 0.0215. It was much weaker on Duffing at 0.2413. Ordinary SwiGLU failed the ID criterion on every oscillator and Duffing seed. Its errors on those cases cannot support attribution.

The strong evidence here concerns **the inference rule on a fixed fitted recurrence**. It assumes a smoothly varying hidden trajectory during a held command. At test time, the model sees no intermediate measurements. Integer-time supervision alone cannot rule out [different dynamics between observations](aliasing.md).

[All three families](../results/sweeps/fractional_replication_scores/contrasts.csv) · [Every pair and shift](../results/sweeps/fractional_replication_scores/pairs.csv) · [Including pointwise and physical controls](../results/sweeps/fractional_replication_scores/summary.csv)

## Varying the hidden dimension with and without noise

The [next 576 fits](orders.md) test the same rule on 48 new systems, each with clean and noisy labels. Each of the twelve blocks has four different laws with dimensions 1, 3, 4 and 6. The controls and the noise-free test labels match across the two training conditions. Two of the six architectures learned unconstrained switched matrices. **Four** of the models given the correct dimension and **fourteen** of the models with eight states produced nonfinite predictions. All other fits completed. The [replays](../results/sweeps/latent_orders/replay.json) include all 18 failures, with new predictions at every endpoint from their last saved weights.

The 1% rule found the dimension of **all 48 systems under both conditions**. The 0.1% and 5% thresholds recovered 10 and 41, respectively, in each condition. This is a result for a well-excited family of damped systems. An arbitrarily weak or unobserved mode could invalidate the choice. At 1×, using signed powers directly gave 44 unusable path banks out of 48 in each condition. Forcing two states left 17 unusable. The 1% rule left two. Giving the training procedure the true dimension left eight. All six architectures see the same commands, and the projection uses only the learned discrete system.

**Fitting a common clock.** For each physical mode, diagonalize the mean of the two estimated transitions in the reduced coordinates. Pair the two complex multipliers of each direction in this basis. Estimate how many whole turns the observed angles missed, then fit a common angular speed and decay rate. The [derivation](modal.md) gives the exact branch criterion under phase noise for correctly paired eigenvectors. In this family one rotation in the second mode makes an extra turn per nominal interval. Training a stable continuous generator from slow initialization did not reliably discover it.

![Error distribution on all 48 systems with measurement noise, comparing phase estimates and regression](../results/sweeps/orders.png)

The figure uses ordinary RMSE on the 1.5× paths after training with Gaussian measurement noise of standard deviation 0.01. The two-duration fit after reduction avoided unusable banks on every grid. Its median RMSE fell to 0.000717 from 0.00616 using signed powers and 0.149 without the integer-turn correction. However, counting rotations faster than half a turn identified the wrong number in a mode of **two six-state systems**, seeds 6311 and 6343, with or without label noise. The largest errors matter. In the noisy condition the [five-point regression](modal.md#a-training-data-control) with the true order and the same phase fit had a worse median of 0.00325 yet a better **mean** of 0.00415 versus 0.00854. Its largest error was 0.0161 versus 0.128. On clean training labels it was accurate to a mean RMSE of 1.56e−8.

For the [prespecified comparisons](../results/sweeps/latent_orders_scores/contrasts.csv), errors are normalized by the RMS of the target and capped at one, charging nonfinite outcomes one as well. The four dimensions are averaged **within each seed**. Both projection comparisons at 1× passed on both clean and noisy labels. At 1.5× the phase correction passed against the slow version and the continuous fit in both conditions. Against signed powers after the same projection, the mean noisy benefit was 0.0198 [0.0062, 0.0333], adjusted p = 0.00293. The clean benefit was 0.0182 [−0.0033, 0.0396], also p = 0.00293, missing the interval condition. This makes nine of ten decisions positive on the bounded score. The general same-grid accuracy of the regression baseline and its far better worst case remain important qualifications.

[Learned orders](../results/sweeps/latent_orders_scores/ranks.csv) · [Estimated modes](../results/sweeps/latent_orders_scores/modes.csv) · [All 11,424 scores](../results/sweeps/latent_orders_scores/scores.csv) · [Raw, bounded and worst-case summaries](../results/sweeps/latent_orders_scores/summary.csv)

## Held commands on a measured motor system

The [Coupled Electric Drives](https://www.nonlinearbenchmark.org/benchmarks/coupled-electric-drives) experiment tested another part of the fractional-time question. The physical system recorded a speed every 20 ms. On the included regions, the applied voltage was constant in 100 ms blocks. All 132 fits used only **250 distinct coarse labels** across five short records. We fixed the [split, rules and tests](drive.md), trained the models and saved [all forecasts](../results/sweeps/drive_forecast/inventory.csv) before exposing the intermediate test measurements. This is a custom test using data from Wigren and Schoukens (2017). It differs from the standard benchmark protocol.

Each prediction starts from the same coarse history. To obtain the next two model states, repeat the current voltage, without reading any later command. Interpolate and query four intermediate times. This tests within-step output. The synthetic study above additionally carried interpolated states from one command to the next. For the four main models use an odd signed response followed by an absolute value, mimicking the unsigned speed sensor. The signed rule interpolates **before** taking magnitude, the other rule **after** taking magnitude.

![Differences from signed linear and signed centered cubic predictions on the held drive records](../results/sweeps/drive.png)

**None of the 16 directional comparisons passed.** On the 160 intermediate test measurements of the two amplitude-modulated records, signed quadratic won only one of 48 comparisons to signed linear and six of 48 to signed centered cubic. Those are four models on the same twelve seed labels, all applied to the same device. Moving the target earlier by one sample and switching to the three related binary-voltage records gave no mean win for signed quadratic against either control. The measured system provides a real counterexample to treating the synthetic gain as universal.

| Signed model | Coarse ID passes | Coarse test | Magnitude linear | Signed linear | Signed quadratic | Signed centered cubic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Attention GRU | 12/12 | 0.3956 | 0.3930 | 0.3998 | 0.4074 | 0.3991 |
| Attention feedback | 11/12 | 0.3961 | 0.3923 | 0.4011 | 0.4109 | 0.4013 |
| Point GRU | 12/12 | 0.4246 | 0.4063 | 0.4385 | 0.4464 | 0.4382 |
| Point feedback | 12/12 | 0.3885 | 0.3643 | 0.3916 | 0.4024 | 0.3934 |

The coarse test has 38 observations. The other columns use the intermediate points and report mean RMSE over the 12 training seeds. No sign measurements are available to check what the networks assigned to the latent coordinate. With only magnitude supervision, there is no general guarantee that this coordinate tracks signed physical velocity. The GRU with a plain magnitude readout and no forced odd symmetry gave 0.3395 using linear interpolation of magnitudes. Its coarse test error was already 0.3171. The physical three-pole control gave 0.7555 with direct continuous simulation and the rectified finite impulse response gave 0.6699 with signed linear interpolation. Both references failed the coarse ID condition. These are descriptive context, with no superiority conclusion.

[Independent verification](../scripts/drive_verify.py) cross-checked all five CSV and MAT records at the CSV precision, recalculated held continuations from 2,640 separately truncated inputs, evaluated the continuous filter with a state-space simulator, and recomputed every score using a different polynomial solver. The largest absolute discrepancy in the signed prefixes was 1.32e−5 and the largest RMSE difference was 1.12e−15. The alignment is an explicit convention, with no claim of known analog delay.

[All 20,006 score rows](../results/sweeps/drive_scores/scores.csv) · [Per-model summary](../results/sweeps/drive_scores/summary.csv) · [Prespecified contrasts](../results/sweeps/drive_scores/contrasts.csv) · [Verification](../results/sweeps/drive_scores/independent.json)

## How much stability is too much?

On the four fixed-clock systems we compared recurrent cells whose hidden distances cannot expand under a common sequence of contexts. The [exact solution](contractive.md) and implicit midpoint both give this guarantee. The optional basis change is orthogonal. The nonlinear version adds state-dependent damping above a learned threshold.

All 32 fits passed the ID condition. The table gives free rollout RMSE at 1.5 times the training interval. This is one seed from the earlier fixed-clock study. The [paired input and target hashes](../results/sweeps/contractive_pilot/paired_banks.json) verify the common data. The last column uses a different, nonorthogonal transformation and allows transient amplification.

| System | Exact mixed linear | Exact mixed nonlinear | Midpoint mixed nonlinear | Nonlinear shear |
| --- | ---: | ---: | ---: | ---: |
| Cascade | 0.0223 | 0.0165 | 0.0194 | 0.0165 |
| Oscillator | 0.1633 | 0.1775 | 0.2725 | 0.0375 |
| Duffing | 0.1909 | 0.1839 | 0.2298 | 0.1813 |
| Relay | 0.0792 | 0.0838 | 0.0819 | 0.0790 |

This cannot isolate the cost of stability because several other properties of the transition also differ. To ask whether stability *can* prevent extrapolation, consider a new case in which the effect of a tiny early input must grow.

[Every stable model variant](../results/sweeps/contractive_pilot/report/summary.csv) · [Metrics](../results/sweeps/contractive_pilot/report/metrics.csv)

## Bounded outputs that require exponential sensitivity

A damped oscillator alternates between two coordinate systems. A single pulse of size $\pm H G^{-n}$ followed by $n$ cycles of switching, with both modes individually stable, leaves two output magnitudes bounded below by a positive constant. All displayed positions stay within $[-0.55,0.55]$ on this test. In the nonlinear version even arbitrary sequences of bounded input pulses yield bounded state. Yet tracking the sign **and magnitude** requires a response sensitivity growing as $G^n$. [Derivation and precise scope](resonance.md).

A fixed Lipschitz model or a model whose terminal sensitivity grows only polynomially must eventually miss. This applies to the specific bounded-depth attention model under the fixed mask pattern and to the common contraction hybrid described above. A learned GRU or feedback model may have large derivatives. Its failure, if observed, needs a separate explanation.

### Exploratory check

On the first system draw, a two-state model with free matrices and learned quadratic damping fit the nonlinear system to a 32-cycle terminal error of 0.308, close to predicting zero (0.316). Squaring the learned damping parameters and changing their learning scale brought this to 0.037 in a [ten-way search](gain.md). Training labels, initial functions up to rounding, and optimizer budgets agreed. Re-executing the same weights in double precision made little difference. A regression that knows the equations and observes only the first three commands and the third scalar response per training sequence got below $1.2\times10^{-8}$ in both systems. This checks information sufficiency under the exact noiseless law. Its strong prior matters.

[Initial pilot](../results/sweeps/resonance_pilot/report/summary.csv) · [Damping pilot](../results/sweeps/gain_pilot/report/summary.csv) · [Double-precision checks](../results/sweeps/resonance_pilot_scores/scores.csv) · [Parameter estimates](../results/sweeps/gain_pilot_scores/parameters.csv)

### Replication across 12 new draws

All 384 fits finished. All 30,179,328 saved output values replayed exactly. The paired tests compare systems and training seeds, with one system draw per seed. On the nonlinear problem the strongest development setting of the two-state free matrices passed the comparison against all seven selected alternatives, including the same matrices with the old damping parameterization. The reparameterized three-coefficient oscillator also passed its own comparison. On the linear problem, the reparameterized matrices failed to establish a lead over linear matrices or the reparameterized three-coefficient model. In total 14 of 16 [tests](resonance_replication.md) passed.

Here are means on the nonlinear systems. ID and long use all-step RMSE on independent random sequences of lengths 24 and 97. The pulse columns use only terminal RMSE on alternating schedules, with 33, 65 and 97 commands respectively. All listed learned models passed the ID condition on every seed.

| Model | ID | Long | 16 cycles | 32 cycles | 48 cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRU hybrid | 0.0145 | 0.0156 | 0.184 | 0.713 | 0.727 |
| Feedback hybrid | 0.0146 | 0.0156 | 0.210 | 0.624 | 0.741 |
| Common contraction | 0.0337 | 0.0389 | 0.319 | 0.319 | 0.319 |
| Two linear matrices | 0.0368 | 0.0424 | 0.314 | 0.319 | 0.319 |
| Matrices with exponential damping weights | 0.00681 | 0.00760 | 0.165 | 0.242 | 0.278 |
| Matrices with squared damping weights, scale 16 | 0.00114 | 0.00128 | **0.00728** | **0.01449** | **0.02164** |
| Structured turn with squared damping, scale 16 | 0.00171 | 0.00188 | 0.0532 | 0.0952 | 0.127 |

At 32 cycles the same-size matrix comparison produced a mean reduction of 0.228 [0.200, 0.256], 12/12 wins and Holm-adjusted $p=0.0078125$. The change to the damping weights also improves ID. The model knows the input convention and has 12 free scalars. This comparison shows that the optimizer and parameterization matter substantially in this family. It does not isolate a causal effect of a liquid FFN replacement. The [training-only regression](gain.md) that knows the equations gets a mean terminal error of $1.4\times 10^{-8}$.

Opposite pulses let us split the error into two components. If the forecasts are $a,b$ and the targets are $z,-z$, paired MSE equals $((a+b)/2)^2+((a-b)/2-z)^2$. The first term is the common drift. In the nonlinear test the mean RMS drift was 0.637 for GRU, 0.537 for feedback, and 0.00225 for the contractive hybrid. The latter hardly responded to either pulse. None of the three got both signs right on a single 32-cycle pair. All three passed ID across all 12 systems. Recomputing every saved model in binary64 retained essentially the same errors. This diagnoses failures of these trained models. It does not give a lower bound for GRUs.

[All models and ID counts](../results/sweeps/resonance_replication/report/summary.csv) · [16 comparisons](../results/sweeps/resonance_replication/contrasts.csv) · [192 seed pairs](../results/sweeps/resonance_replication/contrast_seeds.csv) · [Signed response diagnostics](../results/sweeps/resonance_replication_scores/scores.csv) · [Learned gains](../results/sweeps/resonance_replication_scores/parameters.csv)

## What a block of commands must remember

A single pulse followed by many switches is easy to compress once the equations are known. With no pulses, the normalized matrix maps compose by multiplying matrices and accumulating a quadratic form. With pulses **inside the block**, a different phenomenon appears. A two-state serial model can still give the exact response, but a vector computed from the block alone must also work for inputs that arrived earlier and for commands that arrive later.

- The [continuous proof](pulse_blocks.md) constructs a fixed family where any such continuous summary guaranteeing uniform terminal error at most one third needs dimension linear in the horizon. The hard sequences can require exponentially fine input resolution. This doesn't apply to a network that can look back into the block, or a serial model that knows the incoming state while processing it.
- The [finite input proof](pulse_bits.md) uses 189 commands and binary32 pulse amplitudes to exclude **any 32-bit code** for a particular four-command block, even without a continuity assumption. The longer statement needs a growing input alphabet. Neither proof says a typical neural network is short on storage for a fixed benchmark.
- In the [explicit example](../results/sweeps/pulse_blocks/examples.csv), two blocks match the value and slope of the response at rest in real arithmetic. Changing only the prefix creates a gap of 0.032 to 0.069 at block exit across 13 systems. A common suffix then gives opposite signs with magnitudes at least 0.463 to three decimals. Rounding the example commands to binary32 leaves a small residual at rest, up to $4.3\times10^{-9}$. The exact value collision is a real-arithmetic statement.

Numerical rank tells a different story from exact rank. In the [sampled Jacobians](../results/sweeps/pulse_blocks/jacobians.csv), the 64-pulse pilot matrix had numerical rank just four by the default binary64 SVD threshold. The basis functions are almost dependent on the short prefix interval. A low-dimensional approximation can be excellent until a suitable suffix amplifies its residual. [Recorded trajectories](../results/sweeps/pulse_blocks/paths.csv) · [Calculations](../scripts/pulse_blocks.py)

### Cancellation after ordinary-size commands

![Paired pulse errors and loss of both-sign recovery when a common continuation cancels most of the displacement](../results/sweeps/pulse.png)

In a [post-hoc test of the 12 saved nonlinear systems](pulse_stress.md), the two sequences differ only in one or two early pulse amplitudes. A common continuation subtracts the mean response and then amplifies the small difference. The prefix and recentering commands are chosen with the physical law. Each pair has distinct inputs and opposite final signs. The table reports the fraction where **both** signs are correct after 90 growth cycles. Each column uses 32 pairs for each of 12 systems. The primary independent units are the systems.

| Model | $2^{-4}$ | $2^{-9}$ | $2^{-14}$ | $2^{-19}$ |
| --- | ---: | ---: | ---: | ---: |
| GRU | 93.5% | 12.2% | 0.26% | 0% |
| Feedback | 93.2% | 13.3% | 0.52% | 0.26% |
| Matrices, exponential damping weights | 94.3% | 22.9% | 1.30% | 0% |
| Matrices, squared damping weights, scale 16 | 100% | 90.1% | 15.6% | **1.30%** |
| Third-response regression | 100% | 100% | 100% | 100% |

The last column changes a command by about $1.91\times10^{-6}$. The 12-parameter model that performed well on the original test went from 384 correct pairs to 5. Its mean terminal RMSE rose from 0.000645 to 0.874. Using binary64 weights converted from the checkpoint and binary64 arithmetic still gave 5. Here preserving an exact zero state is insufficient. The learned model must locate a cancellation point accurately after several nonzero inputs. All three fits that used the correct equations passed all the paired signs, including the original regression. This is deliberately adversarial and uses noiseless synthetic measurements.

[Every error and sign score](../results/sweeps/resonance_replication_stress/scores.csv) · [Coefficient fits](../results/sweeps/resonance_replication_stress/parameters.csv)

## When precision of the data sets the limit

![Growth of the conditional error floor on twelve pairs and interval narrowing with active measurements](../results/sweeps/rounding.png)

Consider a predictor that knows the equations and observes the entire training bank. Can it be certain of the result? For each of the 12 nonlinear training banks used above, there is a different physical gain giving the **same 589,824 training labels** even after checking the rounding of the exact dynamics. A 391-command input shared by both possible systems produces **opposite final signs**. For a fixed input the best single prediction across the two possible outputs is their mean. Its equal-prior RMSE is half the separation. The minimum of this error floor across our 12 pairs was 0.463 and the mean was 0.622.

The construction depends on the two candidates. It is an adversarial worst case over the physical parameter box, with the true parameters and generator seed hidden from the learner. It does not estimate the frequency of these cases. The gain changes were on the order of $10^{-14}$ to $10^{-13}$. Near cancellation the usual binary64 simulation can be wrong at a binary32 rounding boundary. For seed 6841 the first alternate gain gave a byte-identical simulator result on every training label, but the independent integer calculation found a discrepancy at training row 12873 and command 9. The closer alternative $G+2^{-46}$ passed. The [original 11 successes and failure](../results/sweeps/resonance_replication_twins/scores.csv) and the [separate follow-up](../results/sweeps/resonance_replication_recheck/attempts.csv) are both retained.

[Exact rounding argument](rounding.md) · [Integer checker](../scripts/rounding.py) · [Every tested change](../results/sweeps/resonance_replication_twins/search.csv) · [Follow-up procedure](recheck_rounding.md)

### Can a few different observations change the answer?

Yes, in this special family. Reset the system and record its reaction to one pulse. Repeat with a compensating pulse chosen from the measured response. Repeat again with compensation for the residual. The input pulses are themselves binary32. If the underlying dynamics are exact and rounding occurs only when measuring position, this lets a floating-point sensor resolve very small differences near zero. The model structure and resets are essential assumptions.

With [52 measured labels over 12 short trajectories](excitation.md), the [uniform bound](excitation_bound.md) limits compatible parameter differences to less than $3\times10^{-18}$, enough to determine three binary64 coefficients. The rational interval algorithm recovered a unique correct triplet on **160/160 systems**, including 128 new draws and eight corners. The same number of fixed observations gave zero unique certificates from the tested estimator. For the earlier 12 pairs we additionally repeated *every* measurement of both designs on the alternate system. All 12 pairs had identical fixed observations. The adaptive commands distinguished all 12, including when using the usual simulator.

There is a difference between distinguishing **two supplied candidates** and establishing a **unique value in the entire box**. The latter precision claim broke on the ordinary simulator. Using its binary64 intermediate values gave **zero of 160** successful three-round interval fits. The exact-sensor assumption was violated and each final set of equations gave inconsistent bounds. This gap is a reason to report both outcomes. We have no evidence of a comparable precision gain on hardware with sensor noise.

[Paired observations](../results/sweeps/resonance_replication_probes/scores.csv) · [All 160 results by round and simulator](../results/sweeps/excitation/scores.csv) · [Every probe](../results/sweeps/excitation/observations.csv) · [Exact interval routines](../scripts/excitation.py)

## Rest and sign symmetry in a Transformer

![Terminal errors from ordinary and symmetric Transformer layers compared with predicting zero and with a structured control](../results/sweeps/symmetry.png)

We tested a precise alternative explanation. A model can drift away from zero during repetitive mode changes, overwhelming the small signal it needs to remember. We modified the [neural updates](driven.md) so that zero input preserves rest, and reversing all the pulses reverses the answer. This is an explicit prior. It changes both the context given to the network and the way it updates its state.

The [new replication](driven_replication.md) trained 17 models on two versions of each of 12 fresh systems. All 408 fits completed, 403 passed ID and 32,065,536 saved outputs replayed exactly. The table gives mean terminal RMSE at 32 cycles. Timings are median seconds per fit on a single low-priority CPU thread across both settings. Higher timing precision would require a dedicated machine.

| Update | Parameters | Linear | Nonlinear | Training seconds |
| --- | ---: | ---: | ---: | ---: |
| GRU | 21,472 | 2.646 | 0.787 | 3.14 |
| GRU with symmetry | 21,376 | **0.0755** | **0.148** | 3.33 |
| Feedback | 21,392 | 3.236 | 0.693 | 3.37 |
| Feedback with symmetry | 21,384 | 0.340 | 0.234 | 3.60 |
| Radial flow, free impulse | 21,424 | 1.547 | 0.355 | 4.50 |
| Radial flow with symmetry | 21,424 | 2.815 | 0.168 | 4.56 |
| Damped matrices, free impulse | 21,382 | 1.220 | 0.379 | 4.23 |
| Damped matrices with symmetry | 21,382 | 3.477 | 0.182 | 4.24 |
| Always predict zero | 0 | 0.389 | 0.325 | — |
| Structured matrices, scale 16 | 12 | 0.00186 | 0.0136 | 0.75 |

Six of 22 planned comparisons passed. Both symmetric gated models beat their original versions on every system in both settings. The two matrix or flow comparisons passed only with physical damping. Without physical damping the new radial and damped variants amplified the signal far too much. All six passing tests had Holm-adjusted $p=0.01074$. The structured model uses a stronger prior and is shown for scale.

The GRU with symmetry had lower error than feedback with symmetry in 11 of 12 seeds in each setting. The planned hypothesis favored feedback. Its nonlinear benefit was **−0.0855** with unadjusted paired 95% interval [−0.1274, −0.0436]. The nonlinear radial flow also lacked a clear advantage over this GRU, with a paired benefit of −0.0197 [−0.0714, 0.0319]. Their mistakes differed. The GRU retained about 54% of the desired response and the radial flow produced 144%. Both recovered every opposite sign at this length.

Predicting $[f(u)-f(-u)]/2$ using an ordinary checkpoint would remove midpoint drift at twice the inference cost. Its error on the paired challenge is exactly the recorded response error. For nonlinear GRU that error averaged 0.325, essentially the zero predictor. Enforcing symmetry during learning changed the size of the retained signal too. The improvement cannot be explained by subtracting a bias at readout alone.

[Full 17-model results](../results/sweeps/driven_replication/report/summary.csv) · [All paired decisions](../results/sweeps/driven_replication/contrasts.csv) · [Endpoint decomposition and floating-point check](../results/sweeps/driven_replication_scores/scores.csv)

### A second test of cancellation and rounded data

The finer [cancellation test](pulse_stress.md) changed the ranking again. The symmetric GRU distinguished both signs for 384, 126, 2 and 0 pairs out of 384 at the four spacings. The 12-parameter model distinguished 384, 350, 61 and 3. Binary64 arithmetic at evaluation left both final counts unchanged. Third-response regression again distinguished all pairs. In that control the equations are known.

The independent integer calculation also certified an [alternate gain](../results/sweeps/driven_replication_twins/scores.csv) on each of the 12 new nonlinear systems. On the common 391-command input, the conditional error floor ranged from 0.466 to 0.809 with mean 0.666. Across both cohorts there are now **24 pairs** with 14,155,776 unchanged training labels. All 24 pairs agreed on the fixed 52 observations and disagreed on the adaptive ones, with both simulators.

[Cancellation scores](../results/sweeps/driven_replication_stress/scores.csv) · [Every candidate gain](../results/sweeps/driven_replication_twins/search.csv) · [All paired measurements](../results/sweeps/driven_replication_probes/measurements.csv)

## What changes if the sensor gives only a noisy sign?

![A fixed 924-bit experiment leaves ambiguity on a common test. Adaptive readings recover the binary64 triplets under ideal dynamics](../results/sweeps/signs.png)

The 52-label calculation relied on increasing resolution close to zero. We can instead use one sign bit with a fixed error allowance of $1/512$ and apply pulses on a fixed signed eight-bit grid. We compare two designs with 924 bits each. The [protocol](bit_protocol.md) assumes exact resets, the known nonlinear equations and exact delivery of the commanded pulses. The adaptive version uses 1,888 commands in 32 trajectories. It replaces measurement precision with a longer interaction. It uses no test targets.

**A limit on fixed experiments.** In the [specified class of probes](sign_feedback.md#why-a-fixed-collection-of-signs-can-leave-a-large-prediction-error), every fixed 924-bit design leaves at least 5,668 distinct binary64 systems with the same observed signs, even under perfect sensing. Two of these must differ by more than 0.189 on a shared 131-command test. This worst-case result uses a particular schedule of mode pairs and sign readings. It places no restriction on fixed experiments that can use substantially different interventions.

For a concrete comparison, compute the full adaptive command script for the midpoint of the one-dimensional parameter slice in the proof. Freeze that script and run it unchanged across the slice. There were only 87 different sign words among 5,242,881 systems. The largest group with the same word contained 1,066,213 systems. The [two extremes of this group](../results/sweeps/sign_witness/result.json) ended at **0.00147 and −0.56843** on the common test, giving an error floor of 0.28495. We certified whole ranges by equality of their endpoint words and monotonicity of each bit in this slice.

**An adaptive test.** After seven approximate comparisons for each of four starting conditions, use the latest measured sign to choose the next small pulse. This keeps the motion bounded. The same amplification that makes predictions hard forces laws with the same signs to be very close. [The proof](sign_feedback.md) applies over the entire physical parameter box with arbitrary sensor errors in the allowed range. After 224 cycles per probe the uncertainty in each coefficient is below $4.2\times10^{-19}$, sufficient for uniqueness among binary64 values.

The [actual decoder](../scripts/sign_decoder.py) got the correct and unique triplet on **736 of 736** sign streams. There were 184 distinct systems, each tested with zero error, positive bias, discrete uniform noise and the wrong sign whenever permissible. An [independent scalar calculation](../scripts/check_signs.py) checked all 680,064 signs against the returned coefficients. It excluded the earlier possible alternate gain on all four probes of all 24 original systems in every sensor setting. These 736 conditions are repeated checks of a theorem, not independent training seeds.

| Feedback cycles per probe | Bits in total | Exact dynamics, correct unique triplets | Simulator, true triplets still in the intervals |
| ---: | ---: | ---: | ---: |
| 0 | 28 | 0 | 736 |
| 64 | 284 | 0 | 736 |
| 96 | 412 | 110 | 517 |
| 128 | 540 | 450 | 194 |
| 160 | 668 | 714 | 0 |
| 192 | 796 | 736 | 0 |
| 224 | 924 | 736 | 0 |

**Numerical precision still matters.** At 128 cycles one simulator trial, system 7619 with clean signs, even gave a single representable value in each interval and got all three wrong. The exact-state method rejected all 736 simulator transcripts by 224 cycles. The largest checked per-pair floating-point error was only $2.04\times10^{-16}$. Allowing an internal state error up to $2^{-42}$ after each pair covered all 736 true parameter triplets at the full budget, with zero unique solutions and median widest interval about $1.2\times10^{-10}$. In this uncertainty model there is a [constructive ambiguity](sign_feedback.md#the-location-of-noise-matters) for the earlier 24 pairs. Accurate actuation and exact physical dynamics remain substantive assumptions.

[All scores](../results/sweeps/sign_feedback/scores.csv) · [Every sign](../results/sweeps/sign_feedback/words.csv) · [Feasibility and first conflict](../results/sweeps/sign_checks/scores.csv) · [Fixed input scripts and common forecast](../results/sweeps/sign_witness/commands.csv) · [All fixed classes](../results/sweeps/sign_witness/classes.csv)

## Which intermediate states should a recurrent cell evaluate?

![One exact contraction that ordinary interpolation makes unstable and all 24 comparisons on fitted recurrences](../results/sweeps/stability.png)

**An accuracy limit with a matching construction.** We developed a family of [staged interpolation rules](staged.md) for a fixed one-step map $F$. Suppose that two states given the same command never move farther apart under $F$. The interpolated output inherits that guarantee. At 0.5 steps the greatest possible local order in the stated class is two. At 1.5 steps it is four. At 2.5 steps it is six. The theorem generalizes this to every positive noninteger multiplier and gives a rule using the minimum number of calls for that order. The accuracy clause assumes an exact short flow for smooth dynamics. The bound on distances applies more generally. The work builds on [multi-revolution Runge–Kutta methods](https://link.springer.com/article/10.1007/s00211-004-0518-9) and [contractivity theory](https://arxiv.org/pdf/1909.09971). We have not established novelty.

A difference appears even with exact weights. Consider the smooth scalar law $\dot y=\tanh((c-y)/w)$ with $w=1/32$. Its exact solution from $y$ after time $t$ is
$$
F_t(y)=c+w\,\operatorname{asinh}\big(e^{-t/w}\sinh((y-c)/w)\big).
$$
Its derivative is nonnegative and at most one. Use the exact $F_1$ to predict a half step. Under Newton's quadratic rule, the derivative at zero with center 1.25 is $3/8+3F'_1(0)/4-F'_2(0)/8\approx1.125$. Reflecting the center around half the first quadratic output places zero on a two-cycle with expansion at both steps. We deliberately use this alternating command to expose the issue.

After 320 commands, two positions starting at $\pm 2^{-40}$ had half-separation 0.344 under the quadratic rule, a factor of about $3.78\times10^{11}$ larger than the initial value. The exact half flow, linear interpolation and the two-call staged rule kept that factor at or below one. We computed this with [80-digit arithmetic](../scripts/half_cycle.py) at [three perturbation sizes](../results/sweeps/half_cycle/positions.csv). The example proves a possibility. It gives no estimate of the probability of instability on a learned recurrence.

**Predictive results on the same weights.** We then tested 240 earlier checkpoints on the same synthetic cases. 229 passed ID. Their single-step outputs were all unchanged, and the implementation reproduced every prediction of the earlier quadratic calculation exactly. The table shows mean RMSE on the 1.5-step test over 12 seeds per cell and task.

| System | Cell | Newton 2 | Staged 2 | Newton 4 | Staged 4 |
| --- | --- | ---: | ---: | ---: | ---: |
| Cascade | GRU | 0.01682 | 0.01711 | 0.01737 | 0.01755 |
| Cascade | Feedback | 0.01759 | 0.01748 | 0.01846 | 0.01842 |
| Oscillator | GRU | 0.15046 | 0.15384 | 0.09492 | 0.09901 |
| Oscillator | Feedback | 0.13827 | 0.13975 | 0.08481 | 0.08513 |
| Duffing | GRU | 0.11361 | 0.11969 | 0.08948 | 0.08970 |
| Duffing | Feedback | 0.09904 | 0.10791 | 0.07058 | 0.07086 |
| Relay | GRU | 0.07110 | 0.07111 | 0.07117 | 0.07118 |
| Relay | Feedback | 0.06055 | 0.06051 | 0.06049 | 0.06050 |

All 16 comparisons of staged versus Newton at equal call counts missed the [decision criteria](offgrid_protocol.md). Four of eight comparisons of four versus two staged calls passed. On the oscillator and Duffing data both cells improved on all 12 seeds, with Holm-adjusted $p=0.01172$. This comparison spends more compute. Ordinary polynomial interpolation captured similar gains. Neither GRU nor unrestricted feedback is globally nonexpansive by construction. On the affine control, the two implementations agreed to less than $3\times10^{-9}$ in RMSE on every split, as expected from the algebra.

At 1.5 steps the median CPU pass across 240 fits took 8.92 ms for two staged calls and 13.58 ms for four. Mixed batches compute both branches. On the long mixed split, staged four used five calls per row and Newton four used four. The medians were 84.3 and 79.4 ms. Times include the shared encoder and readout. They are descriptive measurements on a shared machine.

[All 5,760 scores](../results/sweeps/offgrid/scores.csv) · [Every decision](../results/sweeps/offgrid/contrasts.csv) · [Seed differences](../results/sweeps/offgrid/pairs.csv) · [Exact proof checks](../results/sweeps/tableau/orders.csv)

## At what point do extra transition calls stop helping?

At 2.5 training steps per command, all 6,000 new evaluation settings across five multipliers were finite. The stricter two-part ID check admitted 227 of 240 fits and all primary pairs. The largest change on refining the reference solver was $2.61\times10^{-7}$. Values below are mean RMSE across 12 paired initializations. Columns count learned transition evaluations per command.

| System | Cell | Linear 3 | Repeat + quadratic 4 | Repeat + quartic 5 | Full staged 6 | Newton 6 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cascade | GRU | 0.03943 | 0.03707 | 0.03641 | 0.03645 | 0.03647 |
| Cascade | Feedback | 0.04447 | 0.04221 | 0.04144 | 0.04151 | 0.04151 |
| Oscillator | GRU | 0.14437 | 0.09455 | 0.07378 | 0.07282 | 0.07286 |
| Oscillator | Feedback | 0.13812 | 0.08515 | 0.05791 | 0.05591 | 0.05600 |
| Duffing | GRU | 0.23903 | 0.18665 | 0.19650 | 0.19691 | 0.19688 |
| Duffing | Feedback | 0.23961 | 0.15824 | 0.16929 | 0.16973 | 0.16904 |
| Relay | GRU | 0.15767 | 0.15756 | 0.15756 | 0.15756 | 0.15756 |
| Relay | Feedback | 0.13906 | 0.13975 | 0.13974 | 0.13974 | 0.13974 |

The [fixed criteria](multiples.md) admitted four of 24 comparisons. Both recurrent families beat linear interpolation on oscillator and Duffing in all 12 pairs (Holm $p=0.01172$). None cleared the criteria against five calls or Newton. The cheaper four-call rule did better on Duffing at 2.5, 3.5 and 4.5. Formal order concerns a small-step limit for an exact smooth flow. At a fixed step, model error, nonsmoothness and cost all matter.

[All scores](../results/sweeps/multiples/scores.csv) · [Decisions](../results/sweeps/multiples/contrasts.csv) · [Solver checks](../results/sweeps/multiples/integrator.csv)

## What an implicit solve buys

The [implicit construction and proof](implicit.md) extend the obstruction to stable scalar transfer functions analytic in the unit disk and near one. They also give a lower bound on the first nonzero error coefficient, attained by a nonlinear collocation procedure on its scalar tests. The [reference solver](../collocation/__init__.py) uses a convergent iteration under a nonexpansivity assumption. This is an accuracy and stability result under explicit hypotheses. An unconstrained Transformer does not inherit those guarantees.

The [checker](../scripts/check_collocation.py) verified 18,530 nonlinear order conditions through order 12 using exact arithmetic modulo the node polynomial. It also verified the exact scalar leading errors at [36 rational multipliers](../results/sweeps/collocation/scalar.csv) through order 24. Against a separate evaluation of the allpass filter, the largest error on 101 unit-circle points per multiplier was $1.13\times10^{-11}$ or less. The energy identity residual stayed below $1.4\times10^{-12}$.

A [small numerical probe](../results/sweeps/implicit_cost/costs.csv) used exact one-step rotations starting from $(1,0)$ and the flow of $\dot x=-\tanh(x)$ starting at 2. Cross four nominal widths with 15 multipliers. Count each stage in a batch as one map evaluation. The implicit scheme gave smaller errors than the explicit staged scheme in 59 of 60 rotation cases and 52 of 60 scalar cases. Across all rotations the absolute norm change stayed below $1.8\times10^{-13}$. The largest explicit norm loss reached 8.45%. However, the median evaluation counts were 139 and 95.5 for the two systems, and the maximum reached 1,510. For instance at $t=1.125$ and width 0.35 on the scalar flow, the implicit error was $5.27\times10^{-7}$ in 282 evaluations versus $2.15\times10^{-6}$ in four explicit calls. These are deterministic diagnostics, including cases near floating point precision, with no trained network and no claim of statistical generalization.

## Fast commands and sparse temperatures

We used two [DaISy recordings](multirate.md), with one thermometer reading every two or four commands during fitting. At test time all predictions used the last 48 known inputs. The [forecast inventory](../results/sweeps/multirate_forecast/inventory.csv) and [hashes](../results/sweeps/multirate_forecast/manifest.json) were written before scoring the test temperatures. All 384 fits passed validation, with exact replay of their 345,600 stored outputs. A [second implementation](../scripts/multirate_verify.py) using the original archives checked all 5,140 reported scores and 479,040 individual neural predictions. The largest absolute prediction difference was below $2.85\times10^{-14}$.

![Temperature error from sparse supervision and fast observed commands](../results/sweeps/multirate.png)

Mean RMSE on the missing times, in each recording's original units. **Shift** ends the history window at the requested time, with all commands arranged in full blocks. **Fine** updates on every command with the loss still applied only at block ends. The two reference fits use validation-selected regularization. Fitting seeds vary within a single physical recording per task.

| System | Stride | GRU shift | Feedback shift | GRU fine | Feedback fine | Linear filter | Quadratic kernel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dryer | 2 | 0.13384 | 0.12413 | 0.11589 | 0.11908 | **0.10018** | 0.13196 |
| Dryer | 4 | 0.15843 | 0.15283 | 0.12442 | 0.12682 | **0.10753** | 0.14419 |
| Exchanger | 2 | 0.46442 | 0.46985 | **0.46383** | 0.46664 | 0.62492 | 0.52806 |
| Exchanger | 4 | 0.51051 | 0.50736 | 0.47148 | **0.47139** | 0.64237 | 0.55050 |

Seven of 24 [paired comparisons](../results/sweeps/multirate_scores/contrasts.csv) passed every criterion.

* Shifting a trained block model beat its own linear output interpolation for **both architectures on both recordings at stride four**. The error reductions were 31–32% on the dryer and 16% on the exchanger. At stride two all four comparisons reversed direction when moving the assumed label one sample earlier.
* Fine tokens beat shifted blocks in three of eight tests, all on the dryer. At stride four on the exchanger the improvements of 7.6% for GRU and 7.1% for feedback fell below the 10% target. Across both systems, median CPU training times at stride four rose from 1.07 to 2.60 seconds for GRU and from 1.17 to 3.16 seconds for feedback.
* **Zero of eight** feedback versus GRU comparisons passed. The nearly equal exchanger results at stride four do not distinguish these mechanisms.

**Why the linear reference matters.** In a time-invariant finite impulse response model with an intercept, put the 48 past commands on each labelled endpoint into a row of $A$ with a constant coordinate. A requested history $z$ has the same output for every exact fit iff $z$ lies in the row space of $A$. Otherwise a vector in the null space changes that output without changing a single training value. When identifiable, the reconstruction $zA^+ y$ has sharp worst-case sensitivity $\|zA^+\|_2$ to unit Euclidean label noise. This follows by Cauchy–Schwarz with equality in the direction of the weight vector. All four [designs](../results/sweeps/multirate_forecast/spectrum.csv) have full rank 49 and condition number under 8.45. Even sparse **output** sampling can be sufficient with varied, fully measured inputs. These diagnostics presume a linear finite memory, and do not identify the underlying physics.

[Protocol](multirate.md) · [Input geometry](../results/sweeps/multirate_forecast/gain.csv) · [All models and phases](../results/sweeps/multirate_scores/summary.csv) · [Paired seeds](../results/sweeps/multirate_scores/pairs.csv) · [Independent check](../results/sweeps/multirate_scores/independent.json)

## When one extra memory coordinate changes the answer

There are two distinct questions. Can the network represent two stable half steps that reproduce the full step? If it can, do observations at full steps tell us which half step is correct?

* For a specific scalar target the [exact optimum](root_floor.md) of the first problem is a maximum error of **1/192** on the unit interval. This holds for any two identical nonexpansive scalar steps, with no differentiability or parameter-count restriction. A small explicit network attains the bound. Eight model-dependent inputs expose the obstruction. [Smooth examples](smooth_roots.md) also force large distance gains for exact roots. The required dynamic range in those examples is substantial.
* Adding one hidden coordinate permits exact prediction at every full time. There are still two possible systems that agree on all such labels and initially differ by **131/192** at the first half step. A predetermined reading at one half step resolves this binary ambiguity even with additive error up to 1/8.

![What two possible hidden systems agree on, and what a single reading can resolve](../results/sweeps/lifting.png)

On the [specified experiment](lifting.md), all 72 fits qualified, and all 5,529,600 saved outputs replayed exactly. The primary score gives the two possible systems equal weight and pools squared errors before taking the square root, then averages over 12 paired fits. All models receive the same controls. The hold column scores **only** intermediate positions between repeated commands. The long column uses 128 independent half commands.

| Predictor | Hold | Switch | Long |
| --- | ---: | ---: | ---: |
| Information floor without the bit | 0.218818 | 0.259916 | 0.260560 |
| SwiGLU | 0.364141 | 0.395207 | 0.399533 |
| GRU | 0.336673 | 0.364545 | 0.364197 |
| Feedback | 0.302567 | 0.338331 | 0.339147 |
| One scalar, stable or loose | 0.227772 | 0.270679 | 0.271410 |
| Two coordinates, mean | 0.218872 | 0.259951 | 0.260594 |
| Lookup, mean | 0.218818 | 0.259916 | 0.260560 |
| Two coordinates with the bit | 0.005756 | 0.005997 | 0.005927 |
| Lookup with the bit | 0.0000050 | 0.0000039 | 0.0000060 |

Four of six [paired tests](../results/sweeps/lift_scores/contrasts.csv) passed. The mean of the two learned coordinates beat all three Transformer controls. The single measurement reduced joint RMSE by 0.25395 with a 95% paired interval of 0.25386–0.25405. Its Holm-adjusted $p$ was 0.00293. The comparison with either scalar spline fell below the 10% target. Both scalar fits produced identical parameters and predictions within each of the 12 blocks. Even the looser runs kept final slopes below 0.90. These two conditions provide no independent evidence for the effect of the slope cap. Scalar maximum full-step errors across the continuous input range ran from 0.01705 to 0.01881. The eight probes exposed errors of at least 0.01351 in each. These fits optimize mean squared error, a different criterion from uniform approximation.

The small models know the command reflection, and the two-coordinate models know both possible readout laws. The lookup learned only from first transitions in training. Its performance explains why this result supports a claim about missing information and experimental design. It offers little evidence for a new general-purpose neural architecture.

[Per-seed scores](../results/sweeps/lift_scores/scores.csv) · [All spline checks](../results/sweeps/lift_scores/bounds.csv) · [Adaptive certificate](../results/sweeps/root_floor/bound.json) · [Smooth scale bounds](../results/sweeps/smooth_roots/bounds.csv)

## Stable interpolation on learned radial cells

The [unit map](roots.md) contracts each two-dimensional pair towards a learned center, with a rotation and two slopes $p,q$. We can evaluate several clocks without changing the training data or weights. The [288 new fits](radial_protocol.md) used the [same 48 task and seed banks](../results/sweeps/radial/paired_banks.json) as the earlier 336 fixed-clock fits. All 288 qualified on ID and matched the original predictions in replay. All six fractional rules reproduce the training-grid outputs exactly. At twice the nominal duration the largest RMS discrepancy with repeated unit commands was $4.43\times10^{-7}$ or less.

| Half-step RMSE | Cascade | Oscillator | Duffing | Relay |
| --- | ---: | ---: | ---: | ---: |
| Regular root | .01055 | .03070 | .03413 | .02779 |
| Polygon root | .01079 | .03070 | .03414 | .02781 |
| Minimum distance gain, exploratory | .01055 | .03069 | .03414 | .02780 |
| Implicit, direct solution | .00957 | .06430 | .04515 | .02800 |
| Two explicit stages | .01057 | .09009 | .05452 | .02825 |
| Newton quadratic | .01049 | .09071 | .05317 | .02822 |
| Linear blend | .02028 | .16775 | .07628 | .03032 |
| Regular, equal slopes | .01033 | .03159 | .03677 | .02700 |
| Earlier GRU, Newton | .01181 | .08852 | .03002 | .03015 |
| Earlier feedback, Newton | .01342 | .08639 | .02823 | .02689 |
| Earlier task-informed damped model | .00731 | .00833 | .04378 | .04721 |

Each entry averages twelve fitting seeds on common evaluation paths. The first seven rows use the **same free two-slope weights**. Equal slopes required separate fitting. Five of 32 planned comparisons passed. The direct implicit rule beat linear blending on cascade, oscillator and Duffing. It also beat two explicit stages and Newton on the oscillator. The latter reduction was .02641, paired 95% interval [.02510, .02772]. All five had adjusted $p=.015625$. No test passed against the regular root or the earlier feedback control. On the oscillator even the best of the six planned free rules had over three times the error of the task-informed damped model.

**Why the distinction between stability and prediction matters.** A regular half step can expand small state differences in some planes. On the oscillator, 11.63% of the free model's observed plane parameters admitted expansion, and 4.72% of actual transitions entered such a region. These are descriptive frequencies over 12 fits. The largest local gain observed in those regions was 1.16. The [alternative clock](tail_clock.md) minimizes worst-case distance gain among the specified semigroups, at the cost of smoothness at rest. Its half-step RMSE differed from the regular version by less than .00002 on every system. Where the analytic formulas agree, the largest output RMS difference in the linear and fast arms was below $3\times10^{-7}$. These observations support a stability guarantee with little change in typical error. They do not support a large improvement from enforcing it.

[Fit costs and outcomes](../results/sweeps/radial/report/trials.csv) · [Six-rule scores](../results/sweeps/radial_scores/scores.csv) · [Paired tests](../results/sweeps/radial_scores/contrasts.csv) · [Expansion counts](../results/sweeps/radial_scores/regions.csv) · [Alternative clock](../results/sweeps/tail_clock/scores.csv) · [Numerical checks](../results/sweeps/tail_clock/knots.csv)

## Faster switching with a fixed transport time

The [transport example](delay.md) makes the memory requirement grow with command rate, even at a fixed elapsed horizon. In the [experiment](delay_protocol.md), a one-unit write phase is followed by a one-unit read phase. The terminal state measures agreement between two sign signals. We train on eight commands per phase and test up to 64. There are 12 fitting seeds per arm, with 192 shared cases per condition. The 204 completed CPU fits replayed exactly on 29,454,336 values. One GRU with the delay feature was restarted after an external interruption at seed 8419. Both comparisons involving that restart are disqualified.

![Terminal errors with independent and matched read signs](../results/sweeps/delay.png)

| Terminal RMSE, mean over seeds | ID | 16 | 32 | 64 | 64 with jitter | Same signs | Opposite signs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero prediction | .07853 | .06098 | .04254 | .03027 | .02541 | .25000 | .25000 |
| Matched two-state ODE | .07979 | .05947 | .04159 | .02983 | .02513 | .24369 | .24369 |
| 32 block means | .00226 | 0 | 0 | .02046 | .01433 | .12763 | .12763 |
| Token GRU | .08330 | .08220 | .07982 | .07753 | .07817 | .24055 | .26265 |
| Token feedback | .08280 | .07337 | .06954 | .06484 | .06325 | .24961 | .24702 |
| Standalone feedback | .08056 | .06239 | .04651 | .03221 | .02858 | .24377 | .25216 |
| Integrated GRU with exact lag | .00918 | .03441 | .05031 | .05879 | .06229 | .07357 | .05706 |
| Integrated feedback with exact lag | .00911 | .04170 | .06388 | .07533 | .08000 | .09358 | .06856 |
| Integrated MLP with learned lag | .00350 | .00196 | .00164 | .00134 | .00343 | .00544 | .00545 |
| Three coefficients with learned lag | .00092 | .00062 | .00047 | .00034 | .00032 | .00058 | .00054 |

**None of nine planned comparisons passed.** The ID terminal threshold was .03927. The integrated zero-feature arms missed it, as did ordinary token feedback and GRU. This blocks six comparisons even where the delayed version has much lower mean error. Among the remaining three, one had a restart. With the exact lag, feedback had higher error than SwiGLU (.07533 versus .06702). The learned-delay MLP also had higher error than the three-coefficient formula (.00134 versus .00034). Its adjusted two-sided probability was .0967. See [all decisions](../results/sweeps/delay_scores/contrasts.csv), [per-seed errors](../results/sweeps/delay_scores/scores.csv), [controls](../results/sweeps/delay_scores/controls.csv) and [coefficients](../results/sweeps/delay_scores/parameters.csv).

Why can a system look accurate on random words without remembering the input? At 64 equal intervals the population zero-predictor error is only .03125. Perfectly replaying or reversing the signs keeps the absolute target at .25. The two-state ODE and standalone feedback behave much like zero on both stress tests. With the exact lag and unchanged signals divided into eight subcommands, the integrated feedback's terminal RMSE moved from .00911 to .08298. The integrated MLP with a learned lag moved from .00350 to .00205. The estimated delays range from .99892 to 1.00002 for the MLP and .999999 to 1.000085 for the formula. Both methods access the entire history through a privileged overlap calculation. Accurate extrapolation here can come from learning the address and a small rate function. The [next problem](volume.md) asks what happens when the address itself depends on a changing drive.

## Fourteen replacements in the same Transformer

The [mechanism grid](hybrid_sweep.md) on four RTX PRO 6000 Blackwells produced 504 clean fits, each passing ID. All 69,844,992 predictions replayed exactly. The 14 models used the same width 64, 768 updates, 64 examples per update, 12 seeds per task and 256 shared evaluation paths on each primary split. These are development experiments. The table gives means of per-seed scores. Higher register accuracy and lower error elsewhere are better. The two switching columns score the very same trained weights at 24 physical endpoints. The last column updates the input three times per command without receiving intermediate labels.

| Last block | Register accuracy | Pendulum RMSE | Switching RMSE | Three steps |
| --- | ---: | ---: | ---: | ---: |
| SwiGLU | .85254 | .17837 | .08923 | .04313 |
| GRU | .98112 | .18465 | .08956 | .01494 |
| CfC | .95898 | .19060 | .10299 | .01936 |
| Affine | .99577 | .18775 | .04830 | .01887 |
| Feedback | .98047 | .19125 | .03606 | .01474 |
| Low-rank feedback | .99023 | .18980 | .03527 | .01393 |
| Two stage | .99284 | .17177 | .05036 | .01684 |
| Without first carry | .98340 | .17433 | .04445 | .01766 |
| Constant gate duration | .99284 | .17177 | .09529 | .01637 |
| Two GRUs | .99089 | .18570 | .08625 | .01710 |
| Fixed iteration | .88053 | .16915 | .08534 | .04191 |
| Gated iteration | .87337 | .17888 | .08513 | .04652 |
| Paired | .99902 | .18320 | .04812 | .02009 |
| Nonlinear coordinates | .97689 | .18298 | .05286 | .01914 |

**Seven of 39 comparisons against ordinary GRU passed**, all on switching. These were affine, feedback, low-rank feedback, two stage, no first carry, paired and nonlinear coordinates. All seven adjusted two-sided probabilities were .01904. Low-rank feedback reduced mean coarse error by .05429 with a paired 95% interval [.04189, .06669]. The reduction with both models subdivided shrank to .00101, a descriptive result. A repeated update can bring an unfamiliar duration back into the training range. It also changes sequence length and the attention inputs. The near-ceiling GRU register accuracy makes a five-point gain impossible on these cases.

**Two of seven planned two-stage contrasts passed.** The two-stage cell beat constant gate duration by .04493 and the GRU stack by .03589. Both adjusted probabilities were .00342. The no-carry version had lower error by .00592, with a paired 95% interval [.00215, .00968] in that direction and adjusted probability .01758. Full and low-rank feedback both beat two stage. So did three-step GRU. Relative to affine the two-stage gain was −.00207 with interval [−.00555, .00142]. Register and pendulum yielded exactly matching metrics between the two-stage and constant-duration controls, as expected on their fixed grids. The switching result supports using time information. It gives no evidence that carrying the first of the two states was necessary.

Matched parameter counts do not imply matched cost. On switching, GRU, feedback and low-rank feedback used 84,161, 84,001 and 83,961 parameters. Supported forward matrix operations counted 4.24 million FLOPs each. Their average fit times were 1.91, 5.99 and 6.33 seconds. Mean peak allocated training memory was 94.6, 79.4 and 79.4 MiB. The averages of median synchronized batch-one ID forward times were .357, 1.677 and 1.760 ms. These are reference PyTorch implementations. The operation counter excludes elementwise costs, and a GRU weight layout warning appeared during execution. A full free rollout repeatedly calls the model on a growing prefix.

[ID, variability and degradation](../results/sweeps/hybrid_sweep/report/summary.csv) · [Primary decisions](../results/sweeps/hybrid_sweep/decisions.csv) · [Two-stage contrasts](../results/sweeps/hybrid_sweep/contrasts.csv) · [Seed pairs](../results/sweeps/hybrid_sweep/contrast_seeds.csv) · [Every split](../results/sweeps/hybrid_sweep/report/metrics.csv) · [Compute](../results/sweeps/hybrid_sweep/report/trials.csv)

### Independent cases after a restart

The [CPU replication](core_replication.md) preserved one interrupted attempt and completed its replacement on exactly the original bank. All 504 fits passed ID and replayed exactly. The 36 sets of shared training and test files agreed across all 14 arms. These results are descriptive, with separate cases and seeds. They are excluded from the GPU decisions.

On switching, mean rollout RMSE was .0922 for GRU, .0481 for affine, .0361 for feedback and .0376 for low-rank feedback. Full two-stage recurrence scored .0506, compared with .0435 when the first state carried no history and .0951 when the gate ignored duration. On the pendulum, GRU (.1657) again beat liquid feedback (.1795). The fixed-iteration model's .1158 on CPU compared with .1692 on the GPU cases. Its advantage was sensitive to the bank. Register accuracy was .9834 for GRU and .9928 for feedback. See [all results](../results/sweeps/hybrid_cpu/report/summary.csv), [attempts](../results/sweeps/hybrid_cpu/report/attempts.csv) and [case hashes](../results/sweeps/hybrid_cpu/paired_banks.json).

## Where to place the recurrence

The [independent CPU bank](core_replication.md) used its own 12 seeds. The 432 fits all passed ID and matched 59,867,136 predictions on replay. Training survived a computer update intact. The full replay was restarted from the beginning. The partial log is preserved.

![CPU comparison of recurrent sublayer placement](../results/sweeps/placement.png)

Only one of the 27 comparisons to the same variant in the last block passed. With two-stage recurrence on switching, extending to both blocks reduced mean RMSE from .04788 to .03258. The paired gain was .01530 with 95% interval [.00912, .02148] and adjusted probability .03369. Removing position bias while retaining the last two-stage replacement increased mean error to .05501. Using both blocks on pendulum increased GRU error from .17467 to .23480, feedback from .18518 to .23331 and two stage from .17537 to .24243. Register gains did not clear five points. See [all CPU placement comparisons](../results/sweeps/placement_cpu/contrasts.csv) and [per-seed scores](../results/sweeps/placement_cpu/contrast_seeds.csv).

All 432 GPU fits independently passed ID and matched 59,867,136 values on replay. **The same one of 27 placement comparisons passed again.** The last-to-both change for the two-stage cell reduced switching error by .01837 [.01435, .02239], adjusted probability .01318. The new cases give a similar magnitude. These are two replications on a common generator. Keep the two sets of seeds separate.

| GPU placement | Switching, last | Switching, both | Pendulum, last | Pendulum, both |
| --- | ---: | ---: | ---: | ---: |
| GRU | .08572 | .09430 | .18230 | .25007 |
| Feedback | .03527 | .03120 | .19208 | .24513 |
| Two stage | .05120 | .03283 | .18424 | .23161 |

All three changes to both blocks on pendulum had adjusted probabilities .01318 in the harmful direction. Moving two stage to the first block only also worsened switching error to .06253, adjusted probability .02246. On switching, three steps of ordinary last-block GRU reached .01579, while three steps of both-block two stage reached .02070. The second recurrence affects computation and model class. The result does not isolate a liquid feedback effect. See the [27 planned tests](../results/sweeps/placement_sweep/contrasts.csv), [seed pairs](../results/sweeps/placement_sweep/contrast_seeds.csv), [33 comparisons to last-block GRU](../results/sweeps/placement_sweep/decisions.csv) and [all metrics](../results/sweeps/placement_sweep/report/metrics.csv).

## The speed and accuracy of a full rollout

The fastest model depends on the implementation. When each token recomputed the whole prefix, two GRU updates took 19.44 ms, faster than even **one** low-rank feedback update at 30.46 ms. Caching keys, values and hidden states changed those times to **15.96 and 8.66 ms**. The largest absolute difference over the cached predictions was $7.46\times10^{-7}$. Prefix recomputation made the recurrent sublayers look particularly expensive because the reference implementations use explicit loops.

Here each timed call estimates a complete 24-command switching rollout from one initial observation, with no labels between steps. The [measurements](../results/sweeps/cached_retry/summary.csv) use the same 12 saved models per arm and 256 evaluation cases as the hybrid sweep. Each timing uses the first batch of 128 sequences on ML2 GPU 3, with a median over seven repetitions after two warm-ups, then a median over seeds. Errors are means of per-seed RMSE on **all** cases. Memory is peak allocated CUDA memory at two subdivisions. The two-stage and affine models use different implementations even though their steps are affine in the corresponding state.

| Final sublayer | RMSE at 1 step | 2 steps | 3 steps | Cached ms at 1 step | 2 steps | 3 steps | 2-step peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | .08923 | .03722 | .04313 | 7.27 | 14.51 | 21.70 | 39.13 |
| GRU | .08956 | .01276 | .01494 | 8.00 | 15.96 | 23.78 | 47.73 |
| Affine relaxation | .04830 | .01567 | .01887 | 8.29 | 16.43 | 24.60 | 39.13 |
| Feedback | .03606 | .01070 | .01474 | 8.46 | 16.84 | 25.18 | 39.13 |
| Low-rank feedback | .03527 | **.01030** | .01393 | 8.66 | 17.26 | 25.72 | 39.13 |
| Two stage | .05036 | .01368 | .01684 | 9.26 | 18.40 | 27.50 | 39.17 |

At two subdivisions low-rank feedback reduced RMSE relative to GRU by 19.3%, winning on all 12 seeds. Mean paired reduction was .00246 with a descriptive 95% interval of [.00174, .00318]. It took about 8% longer in the cached implementation. Batch one gave 15.62 vs 14.45 ms. Two stage won only three of the 12 error comparisons against GRU. The strong coarse advantage does not carry over in full. Moreover two subdivisions were examined after a smaller pilot suggested a gain. This is a post-hoc comparison on a single switching system. Timing rounds ran separately and are specific to this machine and code.

[Prefix protocol](rollout_cost.md) · [First measurements](../results/sweeps/rollout_cost/scores.csv) · [Cache protocol](cached_cost.md) · [Cached measurements](../results/sweeps/cached_retry/scores.csv) · [Every matched pair](../results/sweeps/cached_retry/pairs.csv)

## What two measurements per drive can identify

Suppose a scalar actuator obeys $\dot z=g(u-z)$ and the transport speed is $1+cz$. Start with the pipe filled, and measure mean flux with concentration one. Reset, pulse the drive for $1/8$ time unit, then return it to zero for another $1/8$. With a known gain and continuously varying amplitudes the two averages determine both the mean residual $F$ during the pulse and the terminal displacement $q$. They also determine the field by $g=q/(hF')$. The [derivation](two_pulse.md) explains why this is possible even though the terminal state is never directly observed. The experiment has more information about the plant than ordinary passive training.

The [prediction experiment](two_pulse_protocol.md) uses 65 calibration amplitudes and **fresh switches every 1/64 time unit**. Each of 32 drive schedules starts from rest with an empty pipe. Error is conditional RMS over the entire set of fair, independent payload signs given the drives. Smaller is better. The first column fits both the displacement and mean on the calibration interval with a quadratic curve in time. The next two use the same measured responses and a 64-segment piecewise affine field, via reconstruction or optimization. The last fits one of three specified symmetric equations using calibration error alone.

| Physical system | Quadratic bridge | Direct reconstruction | Flexible least squares | Selected equation family |
| --- | ---: | ---: | ---: | ---: |
| Linear | .001666 | <1e−12 | .00000183 | <1e−12 |
| Absolute value | .02216 | .001136 | .000369 | <1e−12 |
| Cubic | .01891 | .000644 | .000259 | <1e−12 |
| Asymmetric | .05799 | .000345 | .000136 | .91534 |

**The flexible least-squares control improved on reconstruction for all three nonlinear laws.** This [post-hoc check](pulse_fit.md) required a median of about .38 seconds to fit at full resolution, against roughly .0005 seconds for direct reconstruction on one CPU thread. These are descriptive local observations excluding subsequent prediction. All 112 solver attempts returned success. The simple family fits were extraordinarily good on laws inside the family and failed on the asymmetric law. A correct calibration-grid mean or a powerful optimizer alone does not specify a reliable extension between measurements.

![Noiseless calibration and a contrasting pair of indistinguishable plants](../results/sweeps/calibration.png)

With 128 commands per time unit and noiseless pulses, doubling the number of calibration intervals reduced errors by approximately a factor of four in the fine-grid range for all three nonlinear systems. For switches at rate 64, adding independent uniform errors bounded by $10^{-5}$ reversed the benefit of denser sampling. Taking the cubic law, the mean conditional error across 12 draws went from .000602 at 129 amplitudes to .01040 at 1,025. The reconstruction differentiates a noisy curve. Its ideal flow still preserves the reaggregated prediction under subdivision of a held command. The largest measured RMS change was below $1.2\times10^{-14}$.

The [stress test](band_check.md) hides a smooth change between sampled residuals. At 129 amplitudes the two simulated systems gave exactly equal binary64 responses to all 258 readings. Over 432,208 fast commands in just under eight time units, every estimator using that information must incur at least .01079 conditional RMS on one of the two plants in the numerical example. Its maximum absolute error floor is .01679. The [proof](pulse_limit.md) handles an adaptive deterministic choice of amplitudes in a class containing both plants. The lower examples need a slope interval strictly containing the baseline slope of two. The numerical recovery examples above use different plants. The [extension to slower commands](graded_pulses.md) allows general slope bounds and randomized choice of amplitudes.

[Original 1,008 rows](../results/sweeps/pulse_recovery/scores.csv) · [Equation fits](../results/sweeps/pulse_recovery/solvers.csv) · [672 control rows](../results/sweeps/pulse_fit/scores.csv) · [15 hidden-band cases](../results/sweeps/hidden_band/stress.csv) · [Finite-precision diagnostic](../results/sweeps/hidden_band/precision.csv)


## Three limits on the rate of new commands

In the [general resolution result](graded_pulses.md), training with $N$ reset pulse pairs and worst-case flux error $\epsilon$ gives an effective resolution $\rho=\max(1/N,\epsilon^{1/3})$. The optimal worst prediction error for new command durations at least $\tau\le1$ scales as $\min(1,\rho^2/\tau,\rho^3/\tau^2)$. This covers both worst signed inputs and RMS over independent fair signs. For example, noiselessly at any fixed minimum duration the rate is cubic in $1/N$. If $\tau$ falls as fast as $N^{-2}$, the worst-case error need never vanish. The [single-record extension](single_record.md) gives the same order counting individual commands with no intermediate resets and unknown gain. It still requires a known scalar translation structure, active calibration before prediction, bounded derivatives and a fresh initial state at prediction.

The [numerical experiment](graded_protocol.md) changes the earlier derivative fit to two interpolated response curves with powers of $3/2$ in the sampling grid. It compares equal budgets against the same interpolator on a uniform grid. At 257 amplitudes on the field with oscillating curvature near zero, the maximum sampled endpoint error at the calibration duration fell from $1.1\times10^{-6}$ to $4.6\times10^{-8}$. Conditional tracer RMSE at 64 commands per time unit fell from .0000044 to .0000017. At just nine amplitudes the uniform layout gave .0081 versus .066 for the graded layout. The asymmetric field also favored the uniform layout at that budget. These choices have consequences at realistic sample sizes. Doubling numerical quadrature order changed the checked single-command estimates by at most $1.34\times10^{-14}$. Maximum RMS drift from splitting held commands was $3.20\times10^{-14}$ or less.

The lower examples use **identical** training responses from two different fields at the sampled amplitudes. With 33 amplitudes and 4,632,896 fast test commands over just under eight time units, the two outputs force conditional RMS of at least .6134 on one of the two systems. The size of that example demonstrates saturation in a mathematical stress test. It makes no prediction about physical response times.

[750 path measurements](../results/sweeps/graded_recovery/scores.csv) · [180 one-step checks](../results/sweeps/graded_recovery/errors.csv) · [70 lower examples](../results/sweeps/graded_limit/scores.csv)

## Long commands and the cost of internal updates

The [duration sweep](clock_sweep.md) compared 15 models on four systems, each trained with fresh commands or a mixture including repeats. All 1,440 fits completed and exactly replayed. There were 72 ID failures, all in SwiGLU or the diagonal affine model. The table shows mean x8 RMSE over 12 seeds trained with fresh commands. Each training interval was .18 to .30. The test uses 1.44 to 2.40. Refined GRU gets eight calls for the same constant drive. Refined midpoint gets 16 field evaluations. Neither gets any extra measurements. Point uses the same nonlinear coordinates as the event model with a pointwise encoder. These methods differ in context, time inputs, observation maps and compute.

| Law | GRU | Linear shear | Nonlinear shear | Point | Refined GRU | Refined midpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cascade | .4682 | .0332 | .0339 | .0278 | .0353 | .0430 |
| Duffing | .5626 | .1798 | .1002 | .0944 | .0591 | .0438 |
| Oscillator | .8047 | .0284 | .0293 | .0131 | .0704 | .0824 |
| Relay | .7549 | .1332 | .1464 | .2639 | .0573 | .0578 |

Seven of the [20 planned mechanism comparisons](../results/sweeps/clock_sweep/contrasts.csv) passed. Nonlinear shear beat refined midpoint on the cascade, three single-step linear-coordinate controls on Duffing, refined GRU and refined midpoint on the linear oscillator, and the damped model on relay. **No system passed against all five controls.** Duffing is the best evidence for a benefit of nonlinear coordinates in this family. There the same model lost to both refined alternatives on every seed. The four paired-coordinate arms had RMS discrepancies below $3.2\times10^{-7}$ after subdivision. Exact internal consistency can coexist with substantial prediction error.

The [broad comparison with ordinary GRU](../results/sweeps/clock_sweep/decisions.csv) had a design limitation. The smallest attainable first Holm p-value is $112/2048=.0546875$ with 12 pairs. The separate 20 planned comparisons could resolve their threshold. A [new panel](clock_replication.md) uses 16 fresh seeds and new evaluation cases. Results on repeated-command training and continuity diagnostics are included in the [full export](../results/sweeps/clock_sweep/report/metrics.csv).


### What replicated on long commands

![Ratios of control and nonlinear prediction errors in two seed panels](../results/sweeps/clock_panels.png)

With 16 fresh seeds and new evaluation histories, **exactly the same seven of 20 comparisons passed**. In the new panel all 1,920 fits finished, 1,824 qualified and replay reproduced every one of 171,048,960 values. There were 64 ID failures with SwiGLU and 32 with the diagonal affine control. The [broad family](../results/sweeps/clock_replication/decisions.csv) now had sufficient resolution. There were 69 passes in 112 comparisons with the ordinary one-step GRU, including all eight tests for each of the paired, linear shear, nonlinear shear, point, damped and spiral models. This broad improvement does little to identify the cause.

| New draw, fresh training commands | GRU | Linear shear | Nonlinear shear | Point | Refined GRU | Refined midpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cascade | .5072 | .0319 | .0330 | .0287 | .0346 | .0417 |
| Duffing | .5817 | .1849 | .1028 | .1018 | .0599 | .0464 |
| Oscillator | .8201 | .0247 | .0267 | .0117 | .0715 | .0874 |
| Relay | .7550 | .1166 | .1304 | .2432 | .0602 | .0523 |

For Duffing the two shears share 83,917 parameters, command encoder, damping, solver and observation. Replacing the linear shear with a tanh shear lowered x8 error on 16 of 16 seeds. The mean reduction was .08214 with paired 95% interval [.07019, .09410] and Holm p .00061. In the repeated training cohort the same change improved .1217 to .0909, also on all 16 draws. It gave a higher mean error on the other three fresh-command systems. On Duffing both refined alternatives beat nonlinear shear on every seed. On the linear oscillator the nonlinear model easily beat both refined alternatives, yet the linear shear was slightly better still.

The four coordinate models had subdivision discrepancies below $3.4\times10^{-7}$. Mean training times on the Blackwells were 1.87 seconds for GRU, 7.29 for linear shear and 9.08 for nonlinear shear, with mean ordinary single-example latency .375, 2.465 and 3.201 ms respectively. The software reported a cuDNN weight compaction warning for GRU. These measurements refer to the actual implementation and input length. They do not give the latency of the alternatives after eight subdivisions.

[16-seed protocol](clock_replication.md) · [Every matched test](../results/sweeps/clock_replication/contrasts.csv) · [All seed differences](../results/sweeps/clock_replication/contrast_seeds.csv) · [Raw metric export](../results/sweeps/clock_replication/report/metrics.csv) · [Timing and memory](../results/sweeps/clock_replication/report/trials.csv)

## Can one record replace hundreds of resets?

The [single-record numerical study](single_record_protocol.md) tested five systems with a fixed 1/8 measurement cadence and unknown gain. It paid for every command, including prefill, gain estimation and return times. Here are conditional tracer RMSEs at 1/64 test duration, no injected error, and a common limit of 10,749 calibration commands. The columns used 257, 257, 161 and 93 fine probe amplitudes respectively. The alternatives used the largest complete grid they could afford. "Coarse only" drops the local state correction. "Half wait" includes it after waiting half as long as the full wash. All four methods use the same final reconstruction.

| Law | Hold at estimated state | Coarse only | Half wait | Full wash |
| --- | ---: | ---: | ---: | ---: |
| Linear | <1e−12 | <1e−12 | <1e−12 | 1.38e−12 |
| Absolute | 1.04e−6 | 7.56e−4 | 3.96e−6 | 2.89e−5 |
| Cubic | 2.53e−6 | 4.33e−5 | 1.20e−5 | 6.13e−5 |
| Asymmetric | 1.25e−6 | 4.70e−5 | 5.90e−6 | 4.50e−5 |
| Ripple | 1.71e−6 | 1.55e−5 | 7.81e−6 | 4.34e−5 |

At this budget the local correction was important on all four nonlinear fields. On the absolute field it reduced peak starting-state estimation error from .000091 to $4.5\times10^{-9}$. The advantage changes with budget and noise. At 567 commands and independent uniform flux errors up to .001, half waits had lower mean error on **all five systems** over the 12 draws. For example the cubic comparison was .0620 versus .0741. Even without noise, the coarse estimate often sufficed for that small budget. Extrapolating from active calibration should be compared with methods given the same access to the plant.

All [940 records](../results/sweeps/single_record/scores.csv) completed. Stored 3,671,815 calibration commands with every observation. Maximum checked simulator discrepancy was $2.11\times10^{-14}$ against independent integration. Prediction uses a fresh start with no state or output feedback.


## A correct rule can fail on an eight-token sequence

Each input starts with a known marker. A word of operations changes an unobserved state. The only training label on each example is a binary color at one position. The [action sweep](action_protocol.md) uses 24 training tokens, four fixed laws and two orderings of each training set. We ran all ten architectures on 12 seeds per law and ordering. This gave 960 complete fits with 271,319,040 exactly replayed prediction values.

**None of the 72 ordinary comparisons qualified.** Point GRU cleared the prespecified 95% ID accuracy threshold in 18 of 96 fits and never across all 12 seeds in a condition. Point CfC, point LSTM, attentive GRU, attentive CfC and SwiGLU had zero such fits. The four structured models know the state count, use one coordinate per marker and choose among three transition matrices. They have a large informational advantage. A training-only suffix lookup recovered an equivalent transition system in all 96 panels, which include just 48 distinct sets of labeled examples. The orderings use exactly the same examples. This is strong evidence that execution can be separated from identifying the rule in this task.

The first three structured models propagate a probability state through a learned row-stochastic matrix, raise coordinates to power one, two or four, and renormalize. Logit uses softmax on a mixture of raw logits. Extract a hard rule by taking the argmax of each row and decoder. Check agreement on **every** word by breadth-first search over pairs of states. The following counts use 96 fits per row, including training failures at the ID threshold.

| Fitted update | ID pass | Correct hard rule | No errors across three 4,096-token tests | Original correct on every word | Certified power correction | Certified 8-bit correction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | 95 | 95 | 0 | 0 | 95 | 95 |
| Square | 94 | 89 | 2 | 2 | 86 | 86 |
| Fourth power | 32 | 11 | 1 | 1 | 9 | 10 |
| Logit | 71 | 66 | 0 | 0 | 62 | 63 |

The finite tests recompute the fitted model in binary64. They use ordinary words, rare operations and long gaps. The square rule scored mean final accuracy .970 on ordinary long words and .515 on rare operations. Comparing recomputation to the stored GPU results on the original splits yielded 1,076 class flips in 54,263,808 positions. The [all-word results](action_complete.md) are a separate, post-hoc proof for each original controller, using real arithmetic with the actual learned coefficients. **Three succeeded and 381 have checked counterexamples.** The three proofs use 8, 2,998 and 13,967 regions of hidden-state ratios on the 8-state permutation system. They check a total of 50,919 transitions. All three passing controllers had failed to qualify for the more restrictive original disturbance certificate.

On the erasure law in particular, **all 24 linear models learned a correct discrete rule**. They all passed ID and averaged .989 and .975 final accuracy at 192 tokens in the two training orders. Yet [20 pairs of words](erasure_rank.md) force an impossible rank for any such 12-coordinate linear stochastic model with a positive wait matrix. Each learned model has a verified real-valued error on a word of just 17–24 tokens from this construction. Searching all possible words reduces this to 8–15 tokens for these same 24 fits. A thirteenth unmarked coordinate allows clean all-length execution in principle. Its margin shrinks exponentially. Raising probabilities to a power instead can give invariant regions even with repeated disturbances.

Corrections are separate weight-only policies. A [selected real power](sharpening.md) passed the sufficient test for agreement with the learned rule on 278 fits, including **26 wrong rules**. Requiring task equivalence leaves 252 correct certifications. With [8-bit stored probability state](integer_execution.md) and wide integer intermediates, 254 passed a different test including rounding and repeated perturbations. Direct execution of the 261 correct hard rules remains the simplest alternative. The constant power 16 had no 4,096-token errors on 257 correct hard rules, while multiplying logits by 16 and using linear propagation had none on 242. These are finite diagnostics. A missing certificate does not prove a failure.

[Every trial](../results/sweeps/action_sweep/report/trials.csv) · [All 72 decisions](../results/sweeps/action_sweep/decisions.csv) · [26,376 stress measurements](../results/sweeps/action-exec/scores.csv) · [All 384 controller coefficients](../results/sweeps/action_weights/scores.csv) · [Hard rules and corrections](../results/sweeps/action_execution/fits.csv) · [Finite counterexamples and proof references](../results/sweeps/action_complete/scores.csv)

### What random tests miss

![Earliest possible errors and their sampling probabilities](../results/sweeps/first_error.png)

We [certified the shortest length](action_shortest.md) and then counted every failing word of that length for each of the 381 controllers with mistakes. **364 already fail within the 24 training tokens**, including 272 of the 292 ID passes. Another 17 fail for the first time later. The longest minimum is 67 tokens. The three all-word passes have no such minimum.

For example the staged linear model on erase12 with seed 2591 can start at marker 8 and receive commands 0, 0, 0, 1, 1, 2, 1. It then assigns about .367 probability to the true color. It gets every shorter word right. There are three mistakes at this length. The chance that a fresh 128-word ordinary panel contains one of them as a prefix is .00870. One training example contained such a prefix, with its label elsewhere.

Of 258 controllers passing ID with a correct hard rule, three were proved correct and **255 still fail**. For 238 of those 255, a mistake is possible by token 24. Only five fits had any of their minimum-length mistakes labeled at that position in the training set. **Zero of the 255** had such a prefix in the shared ordinary test panel. The median per-word probability of a mistake at the first possible length was $8.192\times10^{-8}$. The test can still reveal many later mistakes. The distinction matters for attributing failures specifically to extrapolating beyond the training length.

[Minimum witnesses](../results/sweeps/action_shortest/scores.csv) · [All minimum errors](../results/sweeps/action_census/errors.csv) · [Probabilities and empirical counts](../results/sweeps/action_census/scores.csv) · [Recreated example keys](../results/sweeps/action_census/banks.json)

### Errors transfer between training seeds

![Failure detection at fixed and varying test budgets](../results/sweeps/action_transfer.png)

[The new harness task](action_transfer.md) excludes all source models trained with the evaluated seed, across training orders. The other eleven seeds supply their shortest failures on the same law. We used every distinct such word. For each one, draw ordinary commands at the same length and starting marker, shuffle the actual commands, and move only waits while preserving the order of other commands. Moving waits preserves the correct final state.

The table counts fits with at least one **wrong final answer** at lengths up to 24. In each condition the models see 253 to 737 cases depending on the fold. For the 292 ID passes in the structured group, 211 had a mistake on the targeted set and none on the ordinary control. All 30 caught by that control also failed the targeted set. The probability of detection for a random subset of size $b$ from a fixed panel of $n$ tests with $k$ failures is $1-\binom{n-k}{b}/\binom{n}{b}$. Summing this over fits gives **217.7 expected detections versus 18.8** with just 128 cases each.

| Cohort | Fits | Other seeds’ errors | Move waits | Shuffle commands | Ordinary draw |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured, passed ID | 292 | 241 | 142 | 138 | 30 |
| Also correct as a discrete machine | 258 | 207 | 113 | 109 | 12 |
| Generic, passed ID (all point GRUs) | 18 | 17 | 14 | 12 | 6 |
| All structured | 384 | 333 | 234 | 230 | 122 |
| All generic | 576 | 575 | 569 | 569 | 564 |

Among the 258 with correct hard rules and an ID pass, the mean per-fit terminal error decreased from 4.22% to 0.62% by moving waits. The true final label is unchanged. On the ordinary control it was 0.018%. Of the 238 known to admit a mistake within this length, the targeted panel missed 31. Only the 8-state system supplied longer examples. At lengths above 24 the same analysis caught 67 of 76 on targeted words, 68 on moved waits and three on ordinary controls. The mean targeted error was still higher than on moved waits, 24.2% versus 7.65%. These are overlapping development folds and cannot provide an independent estimate of risk on new tasks.

The 960 CPU checkpoint evaluations covered 1,690,240 sequences and 22,824,720 token positions in binary32. Seven of the original ID classifications changed on CPU compared to the GPU, all in generic arms that failed the original ID gate. We kept the original gate. On the new sequences all 9,129,888 structured decisions agreed with binary64. A local recomputation from the exported coefficients checked every binary64 terminal and path failure flag and per-condition error total.

[Per-fit counts and packed flags](../results/sweeps/action_transfer/scores.csv) · [Cohorts, short and long](../results/sweeps/action_transfer/summary.csv) · [Plug-in example](../configs/action_challenge.json) · [Verifier](../scripts/transfer_summary.py)

## Learning a transport clock

A pipe takes one unit of fluid to fill. How far back should the model look for the material leaving now, when the speed depends on earlier drives? In the [12-seed experiment](volume_replication.md) the direct models forecast tracer flux. A second group estimates speed and applies a shared, known transport equation to the complete tracer history. The latter group gets a strong structural prior. It sees neither the speed labels nor past responses. Within each two-block clock Transformer we replace just the final FFN.

Across the three actuator laws 547 of 612 trials passed ID. All completed and replayed exactly. Fourfold tests replace 24 drives and tracer signs with 96 fresh ones over the same duration. Given a drive history, every clock yields a matrix from past payloads to outputs. The squared row errors average the loss over all $2^{96}$ equiprobable sign choices exactly. Each fitted clock's score below takes a square root after averaging over tokens and 128 shared drive histories. Entries are the mean of those scores over seeds.

| Model for speed | Linear | Absolute | Cubic |
| --- | ---: | ---: | ---: |
| Transformer with SwiGLU | .5013 | .4152 | .4145 |
| Transformer with GRU | .4571 | .3776 | .3540 |
| Transformer with CfC | .5324 | .5438 | .4696 |
| Transformer with timed affine recurrence | .2256 | .2801 | .2678 |
| Transformer with liquid feedback | **.2172** | **.2375** | **.2119** |
| Standalone GRU | .3756 | .2794 | .2622 |
| Standalone liquid feedback | .1227 | .2121 | .2161 |
| Matching physical law, AdamW | .0040 | .0252 | .0219 |
| Matching physical law, least squares | $3.1\times10^{-9}$ | $4.9\times10^{-9}$ | $3.4\times10^{-9}$ |

![Paired gains of the recurrent layer at four times the command rate and the shift dependence of those gains](../results/sweeps/transport.png)

**Nineteen of 24 comparisons passed** the planned joint criteria. Within the Transformer, feedback beat both GRU and SwiGLU on all three laws. This reverses the feedback versus GRU ordering in the smaller, one-seed pilot. The timed affine comparison passed **only on the cubic law**. There the reduction was .0559, or 20.9%, with paired 95% interval [.0410, .0708] and adjusted $p=.0117$. On the absolute-value law the reduction was .0427 but adjusted $p=.0508$. On the linear law the interval included zero. Standalone feedback beat standalone GRU on all three laws. Its comparison to the Transformer with the same feedback passed on the linear law only. The matched physical model passed eight of nine comparisons to alternative actuators. The .00746 gain over adaptive affine on the linear law missed the .01 absolute floor.

Longer trajectories gave a different result. On the cubic law the GRU clock had **lower** conditional error than feedback on ID (.0172 versus .0207), four times the path length (.0232 versus .0313) and persistent binary drives (.4774 versus .4866). Both had substantial errors when the exact same ID commands were subdivided and reaggregated. The feedback model's mean drift was .1044, compared with about $2.1\times10^{-8}$ for the exact cubic actuator. Endpoint quadrature in the latter increased fourfold conditional error from .0219 to .1293. Across all archived cases independent matrix evaluation agreed with simulated outputs to within $6.0\times10^{-8}$.

The speed models with feedback, GRU, timed affine and SwiGLU have 21,457, 21,537, 21,473 and 21,505 parameters. Batch-one median latency for a 24-step history was 1.96, .58, 1.38 and .49 ms, respectively. Median training times were 13.38, 5.06, 9.27 and 4.60 seconds on an RTX PRO 6000. These are parameter-matched comparisons with unequal wall time. Each of the 180 separate binary64 least-squares runs converged given only eight training trajectories. Using the correct family gave near-exact forecasts. A generic estimator would have to find or validate that family.

For the four direct predictors the empirical fourfold RMSE ranges were .718–.733 for SwiGLU, .693–.698 for GRU, .759–.768 for CfC and .654–.657 for feedback. All 36 direct SwiGLU fits failed ID. The other 29 ID misses were in the memoryless clock. Direct predictions may depend nonlinearly on the payload, so their score uses only the sampled signs. No conditional comparison to a direct predictor was made.

[Every fit](../results/sweeps/volume_replication/report/trials.csv) · [7,776 diagnostic rows](../results/sweeps/volume_replication_scores/scores.csv) · [Parameters and solver traces summary](../results/sweeps/volume_replication_scores/parameters.csv) · [288 paired observations](../results/sweeps/volume_replication_scores/pairs.csv) · [All decisions](../results/sweeps/volume_replication_scores/contrasts.csv)

## Parallel prediction under nonlinear feedback

![Polynomial recurrence errors and two interpolation schemes](../results/sweeps/projected_flow.png)

Suppose a block of future commands must be summarized before we know the state at its start. Can a small matrix product do the job of a nonlinear recurrence? On two simple actuators the answer depends on smoothness, even though **each needs only one state** when evaluated sequentially and both contract initial errors. The [derivation](galerkin.md) uses the actual continuous dynamics. It establishes an approximation limit for known laws and supplies stronger controls for comparisons with learned liquid layers.

For a target uniform endpoint error $\epsilon$, the minimum number of real coordinates in a continuous block summary scales as $\log(1/\epsilon)$ with cubic feedback and $\epsilon^{-1/3}$ with absolute feedback. These results allow arbitrarily many switches and arbitrarily long total durations. A block summary can use the whole block during encoding. Composing summaries efficiently is a further requirement.

On the cubic system a single affine recurrence with input-dependent matrices and linear readout achieves the logarithmic state width. Compute each matrix from the drive and elapsed time, then multiply along a prefix tree. These matrices need not commute. Even four active coordinates gave **both signs** of the [order reversal](order_reversal.md) on both nonlinear systems, which commuting matrices followed by a linear readout cannot do at any width. For a learned Transformer, attention can also change the representation of the current command. The obstruction does not apply to general attention or to arbitrary stacks.

In the [matrix check](../results/sweeps/galerkin/scores.csv), the 32-coordinate cubic approximation had peak endpoint error below $5\times10^{-9}$ over all the tested schedules. At the same dimension absolute feedback had peak error near .001. We also implemented the [adaptive approximation](../results/sweeps/knot/scores.csv) for the absolute law. At 32 panels its worst error on eight blocks of 128 random drives was about $1.4\times10^{-6}$. Each grid node stores three values and the two constructions have different computational costs. The comparison provides no evidence of a speedup. All inputs, states and interval means are saved for the matrix test. All knots, query states and terminal values are saved for the adaptive test.


## The timer in the input

![Duration intervention with original and fixed input and paired feedback effects](../results/sweeps/duration_input.png)

In this experiment we see only the command and its duration. We predict the average speed deviation over that interval with no teacher forcing. Training is on 24 commands of duration $h=1/8$, with a fresh drive every time. The primary stress test uses 96 new drives held for $1/32$. The horizon stays fixed. Each of [36 architectures on four laws](exposure_replication.md) got the same 16 training draws, 768 updates and one common evaluation set per law. All 2,304 fits passed ID and the four GPU replay workers reproduced 120,609,792 scalar predictions exactly.

**A single unidentifiable column had a larger effect than changing the dynamics.** In the first computation of the token Transformer, let the time term be $b+w t/s$ with a fixed scale $s$. Training determines only $b+w h/s$. Fixing this input to $h/s$ leaves the on-grid function unchanged and keeps the recurrence's physical clock intact. We also [reversed and doubled the slope](duration_embedding.md). All changes left ID, persistent and long sequences bit-identical on every tested checkpoint. Fixing the projection reduced fourfold error in **575 of 576** cases. At half the training duration that count was 576. At twice the training duration it was 569. Each count includes all nine token and hybrid models. An input-only model such as SwiGLU loses its ability to distinguish two identical command strings with different durations after this intervention.

The [96 paired comparisons](../results/sweeps/exposure_replication_scores/contrasts.csv) form a single Holm family. Of these, 67 met every condition. Fixing the projection passed 24/24 comparisons in the six planned arms. Original feedback passed 11/24 against its rivals and never beat its matched diagonal control by the rule. Fixed feedback passed 16/20, including all five comparisons on each of the two symmetric nonlinear laws. The feedback sublayer and its diagonal counterpart predict the same three kinds of coefficients and integrate the **interval mean**. They differ in whether the rate gets the evolving state. Both have 21,489 parameters. The table gives mean test RMSE. Positive paired differences favor feedback after the intervention.

| Law | Original diagonal | Original feedback | Fixed diagonal | Fixed feedback | Difference and 95% interval | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | .11127 | .11151 | .01491 | .01574 | −.00083 [−.00102, −.00063] | .00293 |
| Absolute | .11199 | .11405 | .01582 | .01226 | .00356 [.00202, .00509] | .00906 |
| Cubic | .11593 | .11906 | .01861 | .01037 | .00823 [.00627, .01020] | .00293 |
| Asymmetric | .11345 | .11442 | .01800 | .01941 | −.00141 [−.00180, −.00102] | .00293 |

The signs reversed on the linear and asymmetric systems. All 16 seeds favored the fixed diagonal model there. The cubic law is especially favorable to the feedback equation and the absolute law is a different member of the same qualitative family. These results support a narrow hypothesis about **how relaxation changes with the magnitude of the residual**. They also illustrate a risk in training a time input at a single value. The observations alone cannot tell us which time projection to use.

### What the head and context contribute

The [remaining 28 comparisons](interval_controls.md) cover a linear observation with event attention (12/20 passes) and a direct convex observation (4/8). The linear event feedback arm beat its counterpart with normalization and the one with normalization and a residual path on every law. It lost to the pointwise feedback arm on all 64 pairs. These are the measured fourfold errors. All entries here retain the physical clock and have a linear observation of the channel averages.

| Law | Event diagonal | Event reflection | Event feedback | Point feedback | Direct diagonal | Direct reflection | Direct feedback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | .00166 | .00171 | .00186 | .00086 | .00171 | .00163 | .00173 |
| Absolute | .00750 | .00666 | .00489 | .00326 | .00861 | .00886 | .00442 |
| Cubic | .00833 | .00702 | .00236 | .00131 | .01229 | .01168 | .00263 |
| Asymmetric | .00382 | .00276 | .00436 | .00289 | .00385 | .00368 | .00431 |

Feedback beat diagonal and reflection in both matched tests on the absolute and cubic laws. In the downstream [transport diagnostic](../results/sweeps/exposure_replication_scores/scores.csv), point feedback reduced error versus point diagonal from .180 to .068 on the absolute plant and from .216 to .025 on the cubic. It increased error on both remaining laws. Of the tested predictions used for that diagnostic, 16 required clipping, all in SwiGLU on one seed. The primary metric uses unmodified predictions.

The [order reversal](order_reversal.md) gives an additional check. Both direct and point diagonal models had absolute differences of differences below $1.2\times10^{-7}$ as expected. Direct feedback captured both signs on all 32 absolute and cubic fits. Direct diagonal got both signs on none. This does **not** guarantee absolute accuracy. For example on the absolute law direct feedback had .04723 final RMSE on the four histories versus .01526 for direct diagonal. Holding out extreme amplitudes in persistent combinations still matters. Across all 768 models subject to the exact interval-averaging identity, drift under fourfold subdivision stayed below $2.4\times10^{-7}$.

The average cost was higher. The diagonal, paired and feedback hybrids took 3.36, 5.47 and 10.57 seconds to train, respectively. Their mean batch-one latency estimates were .964, 1.773 and 3.408 ms. The supported matrix-operation count was 1,135,104 for each. This misses elementwise differences. [Every run and cost](../results/sweeps/exposure_replication/report/trials.csv), [every intervention](../results/sweeps/embedding_replication/scores.csv) and the [paired seed differences](../results/sweeps/exposure_replication_scores/pairs.csv) are available. The [variable-duration study](cadence_pilot.md) changes the training support itself.

## Recovering the field from operator data

An interval-mean sensor admits a much stronger baseline when the scalar physics is known. Suppose $\dot z=g(u-z)$ with unknown increasing $g$, $z(0)=0$ and observed $y=c\bar z$ with unknown gain $c$. At the single training duration $h$, let $F$ send a starting residual $u-z$ to its average, and $\phi$ send it to its terminal value. Translate each reading to $x_i=u_i-y_i/c$. Adjacent readings satisfy
$$
 F^{-1}(x_{i+1})=\phi(F^{-1}(x_i))+u_{i+1}-u_i.
$$
So a first reading from rest tells us about $F$, a second about $\phi$, and **pairs from inside a record** extend the response curves beyond the initial range. Estimate the gain from agreement across pairs. Fit splines and use $h g F'=r-\phi(r)$ to recover the field, then predict from scratch on each new schedule. The [estimator](passive_method.md) uses all and only the same input and label arrays as the neural comparison. We checked [576 data hashes](../results/sweeps/exposure_banks/scores.csv), including the training sets. There is no extra observation at inference.

All [512 fits](../results/sweeps/passive_replication/scores.csv) cleared ID. The table gives mean RMSE over the same 16 seeds at 24,576 training histories each. The direct neural control uses a bank of learned cubic channels and linear readout. The first-only ablation estimates $F$ from first readings, retaining the estimate of $\phi$ from pairs.

| Field | Fourfold, direct neural | Fourfold, linear fit | Fourfold, recovered | Persistent, first only | Persistent, recovered |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear | .001728 | 1.50e−9 | 1.57e−9 | 2.42e−7 | 1.51e−7 |
| Absolute | .004425 | .01852 | 5.88e−9 | .00693 | .0000394 |
| Cubic | .002633 | .02560 | 8.12e−9 | .01249 | .0001215 |
| Asymmetric | .004309 | .05886 | 3.44e−9 | .01241 | .0000896 |

The largest absolute gain error in the 64 full profiled fits was $3.96\times10^{-9}$ or less. A fit took about 1.2 seconds on one CPU thread. The gain and derivative estimation use low-noise structural knowledge unavailable to a generic Transformer. Even a cubic field reconstructed this well on random inputs can have **maximum field error above three** on $[-2,2]$. The test reaches unfamiliar combinations of drive and state.

### Two systems with exactly the same training labels

Consider $g_0(r)=2r$ and $g_1(r)=2r+6(r-1.8)_+^2$ at gain .6. Across **9,437,184** commands on the linear system, the [largest positive starting residual](../results/sweeps/edge_check/support.csv) was 1.71744015 or less. Within an interval the residual moves toward zero. Hence both fields give identical readings throughout these training records, even with exact sensors. For rounding, the [calculation](../scripts/edge_check.py) uses binary32 drives converted exactly and the update $z^+=u-\rho(u-z)$ in binary64 with $\rho=e^{-1/4}$ enclosed to within $2^{-52}$. For $|u|\le1$ and $|z|\le1+10^{-11}$ each arithmetic result has magnitude below four. The three rounding errors plus the coefficient error contribute under $4\times10^{-15}$ per step. Since $\rho<1$, induction for 24 steps bounds the residual error by $10^{-12}$. The [probability bound](edge_check.md) that any of this many independent-drive histories would enter the altered band is [under .014511](../results/sweeps/edge_check/probability.csv), including a margin for rounding the inputs.

Hold $-1$ for four units, then $+1$ for four. The first $1/8$ of the new command separates the mean speeds by .00190351. A direct comparison proves separation above .000535. The altered residual must remain above 1.9 for at least $t_*=(.1-e^{-8})/4.24$. Its extra decay rate is then at least .06, so for $t_*\le t\le1/8$ the gap in residuals is at least $.06 t_*e^{-1/4}$. Integrate over that final interval and multiply by the gain. For the numerical value, above 1.8 the translated residual $v=r-1.8+1/6$ obeys $\dot v=-6(v^2+.6-1/36)$. The tangent solution joined to exponential decay agrees with independent integration within $6.2\times10^{-12}$ at the check points.

The [tracer separation](../results/sweeps/edge_check/scores.csv) rises from .00247 RMS at eight steps per time unit after the reversal to .22098 at 1,024. A particular sign sequence separates one output by 2.045. For any predictor using just those training data, the triangle inequality forces at least half the RMS separation on one of the plants. This pair explains how nearly perfect errors on the usual fourfold test coexist with a large, unavoidable failure on another schedule.

### Reversing the ranks in a single column

![Two rank designs and tracer error after a reversal](../results/sweeps/rearrangement.png)

Can we prevent that failure with the same number of commands? Keep half the histories unchanged. In the other half align the ranks of commands 1 through 22. "Hold" aligns command 23 too. "Reverse" assigns its values in the opposite order. Leave command 24 untouched. This changes the empirical distribution of **histories** while preserving the exact multiset at every position. Collect fresh responses to the rearranged commands. No input leaves the permitted range.

Mean tracer RMS after reversal at 1,024 steps per unit, 16 paired seeds, 24,576 histories. Edge denotes the altered linear law above. One inserts a single extreme training trajectory. Sparse uses a reversal in every 32nd row. Atoms randomly replaces half the individual commands by their signs.

| Law | Uniform | Hold | Reverse | Sparse | One | Atoms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | .000108 | .000105 | .00000243 | .001039 | .00000486 | .0000173 |
| Absolute | .005934 | .006282 | .0000483 | .0000491 | .0000494 | .0000736 |
| Cubic | .01943 | .02058 | .0000130 | .0000112 | .0000194 | .000351 |
| Asymmetric | .03631 | .03815 | .00000577 | .0000239 | .000115 | .000215 |
| Edge | .22103 | .22099 | .0000595 | .000567 | .02351 | .06008 |

Reverse beat both uniform and hold on every seed of the four nonlinear systems. All eight comparisons passed the [planned criteria](rearrangement_protocol.md). Both linear improvements fell short of the .001 absolute threshold. The adjusted p was .0003052 or less for all ten. The simulations share the selected reversal and previously examined draws. These are conditional development comparisons. The sparse linear mean includes one large error of .01656 on seed 9318. The endpoint-mass policy failed on all 160 attempts because a repeated maximum became a duplicate spline knot. Those descriptive values use [separate retries](../results/sweeps/atom_retry/scores.csv) after excluding endpoints from the interior knots. Every retry used the exact saved arrays. All other original fits passed ID.

The [inner-range result](passive_rate.md) gives worst-case RMS order $N^{-2}$ at zero noise, fixed record length and fixed minimum test duration when test drives stay within half the training amplitude. At full amplitude the [corresponding analysis](edge_rate.md) gives a positive worst-case floor at fixed training length. Even with long histories the random-input rate slows to $s^3e^{-3s}$ with $s=\sqrt{2ah\log M}$, $a$ the minimum field slope and $M$ the number of uniform commands. [Reordering](rearrangement.md) permits an upper bound of order $M^{-2}\log^4 M$ with logarithmic record length under those same amplitude constraints. These bounds concern possible estimators. The spline implementation has no proof of attaining them.

[All original fits](../results/sweeps/rearrangement/scores.csv) · [Paired differences](../results/sweeps/rearrangement/pairs.csv) · [All ten comparisons](../results/sweeps/rearrangement/contrasts.csv) · [Original estimator](../results/sweeps/rearrangement/passive.py.txt)

## Parallel training from the preceding mean

In the scalar setting the last average and the last command determine the current boundary state **under the proposed model**. The [conversion](observedfit.md) works even when the average is the only observation. This suggests a parallel training rule. For each position infer the initial state from the previous measurement. Either predict directly from there, or solve a single linearization of the free recurrence around the inferred states by an affine prefix scan. Both objectives keep the current label out of its prediction. All evaluation uses the ordinary nonlinear recurrence from rest, with no measurements.

In the [one-seed feasibility study](observedfit_pilot.md), all 120 fits cleared ID. The preceding-mean objective improved the full path at fourfold frequency across all 12 combinations of the scalar event encoder, three laws for relaxation, and four plants. For the cubic cell on the cubic system the errors were .00414 with ordinary training, .00222 using the preceding mean and .00422 with a correction. In the same cell with a point encoder the errors were .00397, .00472 and .00403. The [16-seed comparison](alignment.md) measures reproducibility. [All 120 scores](../results/sweeps/observedfit_pilot/report/summary.csv).

![Timing a correction and checking the gradient near a solution](../results/sweeps/observed_cost.png)

In [648 evaluations](../results/sweeps/observed_cost/scores.csv) on an RTX PRO 6000 we compared the three differentiated objectives from identical initial weights. At length 1,024 the cubic event model took 136.96 ms with ordinary training, 12.46 ms with preceding means, and 12.94 ms with a correction. The analogous results at the actual fitting length 24 were **5.81, 2.86 and 4.55 ms**. Peak allocation was about 1,381 MiB in all three at 1,024 and 69 MiB at 24. These are [eager PyTorch measurements](observed_cost.md) of a forward and backward pass. A smaller per-update cost need not reduce the time to a given extrapolation error.

At 1,024 on the cubic plant the median relative gradient discrepancy at initialization was .863 without a correction and .241 with one. The angles to the ordinary training gradient were 34.65° and 3.82°. Near an exact fit, the theory instead predicts a **quadratic** gap with correction. At 128 tokens on the cubic cell, decreasing the synthetic label perturbation from .01 to .001 to .0001 in binary64 produced median absolute gradient gaps of $4.48\times10^{-6}$, $4.46\times10^{-8}$ and $4.46\times10^{-10}$. For the affine cell the correction should be exact. The largest gradient differences were $5.75\times10^{-8}$ in binary32 and $7.84\times10^{-17}$ in binary64, rounded up. Even this small absolute gap gave a relative error up to .0136 in binary32 when the compared gradient was tiny.

### Matching a full nonlinear pass

In the [correction study](corrections.md), an affine scan solves a linearization along an estimated state path. With the preceding-mean initialization the estimate uses training labels. With the all-zero initialization it uses no observations. Report medians of three initializations on ML2 device 0. Each binary32 figure uses a forward and backward pass, with the median of seven synchronized timings after two warm-ups. For a close match require maximum output discrepancy below $10^{-5}$ and relative gradient error below $10^{-3}$ at **every** initialization. [All 264 measurements](../results/sweeps/corrections/scores.csv).

| Law | Length | Sequential, ms | 3 corrections from zero, ms | 4 from preceding observations, ms |
| --- | ---: | ---: | ---: | ---: |
| Absolute | 24 | 4.385 | 4.889 | 6.223 |
| Absolute | 128 | 14.841 | 5.741 | 7.300 |
| Absolute | 1,024 | 113.107 | 13.356 | 15.332 |
| Cubic | 24 | 4.648 | 5.215 | 6.889 |
| Cubic | 128 | 15.604 | 6.024 | 7.969 |
| Cubic | 1,024 | 118.021 | 13.692 | 16.078 |

Both displayed correction counts met the criterion in every row. With three corrections from zero the maximum output and relative gradient differences were below $6.0\times10^{-7}$ and $1.3\times10^{-7}$. Two iterations missed at least one case at every length on each law. From preceding observations three corrections failed for two out of three absolute initializations and one out of three cubic initializations at 1,024. Starting closer cannot be assumed when the coefficients are still untrained. The peak allocation at 1,024 was 1,381 MiB for all three strategies. At 24 tokens the full sequential update was fastest among the accurate choices shown.

A [bound based on the recurrence residual](corrections.md) applies to outputs in real arithmetic. The largest observed excess over the computed bound was $1.27\times10^{-7}$ in binary32 and $1.78\times10^{-16}$ in binary64, rounded up. The bound excludes gradient error and makes no guarantee of accuracy against the data-generating plant. A binary64 check at length 128 gave maximum output differences below $4.05\times 10^{-7}$ after three corrections from zero and $4.13\times10^{-14}$ after four. These are initial weights. Generalizing the timing and iteration counts to fitted weights or other problems requires another check.

## When a model loses the phase

The [Duffing result](#what-replicated-on-long-commands) suggests asking when a change of coordinates is insufficient. Try two displacements that prepare an oscillation and a third input that simply lets it run. Vary the two earlier durations to set the energy, which sets the frequency. In this family, a very small early difference causes an eventual change of sign. The magnitude stays bounded. Report just position.

![How nearby energies separate, and minimum error at a given width](../results/sweeps/phase_rank.png)

For [128 energies by 512 query durations](../results/sweeps/phase_rank/scores.csv) a width-32 state with an arbitrary prefix encoder, common affine last transition and linear observation has an **optimal terminal RMSE of .401918**. Allow arbitrary suffix-dependent affine coefficients. The earlier durations may affect only the state passed to that transition. Two coordinates with an exact energy-dependent rotation have zero error. On a continuous test the required width at any fixed useful accuracy grows linearly with the maximum duration. With a degree-$p$ polynomial readout the necessary and sufficient order falls to its $p$-th root. The [proof and constructions](phase.md) explain the difference. Even an arbitrary bank of time features with a fixed ordinary neural readout faces an [asymptotic limitation](phase_readout.md). These conclusions concern a particular product of input distributions. A time-aware predictor able to set an angular rate from the earlier durations can bypass the affine bound.

### Can a model learn the rate?

In the [pilot](phase_pilot.md), release means displace once and wait. Change means displace again before waiting. The table shows terminal RMSE on change after a final waiting time uniformly between 32 and 64, compared to free training intervals of .125 to .25. An asterisk marks a failed full-sequence ID gate. All 100 models finished, 73 passed ID and all 3,705,600 predictions replayed exactly. Only one fitting seed.

| System | ID passes of 25 | Zero | Token GRU | Token liquid | Rotation hybrid | Single plane with feedback | Same with rational rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant frequency | 25 | .517 | .469 | .485 | .453 | .290 | .448 |
| Linear in energy | 9 | .553 | .525* | .537* | .527 | .036 | .784 |
| Saturating law | 17 | .556 | .552 | .556 | .555 | .727 | .515 |
| Undamped Duffing | 22 | .472 | .460 | .459 | .459 | .681 | .542 |

The small models know the true command center and assume a single rotation. The best on the constant system was a two-parameter input-only model at .139. Feedback with a frequency linear in energy fitted the matching plant closely. On that plant a width-32 bank using the same law reached .026 ID RMSE but .586 at the long hold. Giving it 256 short updates yielded almost exactly the same long error. Errors in the phase velocity can accumulate even when refinement leaves the answer unchanged. The hybrid has duration-aware attention and the residual readout. Its ID error was .163 and its error with the short updates rose to .602.

[Every run](../results/sweeps/phase_pilot/report/trials.csv) · [All tests](../results/sweeps/phase_pilot/report/metrics.csv) · [Rotations and scan controls](../phase/models.py)

### How much would correct frequency repair?

For every circular plant and learned rotating model with a linear observation independent of the current duration, expand the final query as an offset and a sum of rotating complex amplitudes. Changing the time affects only the phase in that expansion. Independently [check](../scripts/phase_modes.py) that this reconstructs the stored short and long prefixes at the main query time. The largest discrepancy between the binary64 reconstruction and original binary32 output was .00006543, rounded up. Integrate squared error over the entire 32–64 interval for each prefix by multiplying out the complex exponentials. Then replace each nonconstant mode's angular speed by the true final magnitude, retaining direction, fitted amplitudes, initial phases and the offset. This uses the simulator's hidden state, solely as a diagnostic.

All **34 of 34** ID-passing fits improved on both release and change. For the point feedback bank on the linear-in-energy plant, change RMSE fell from .599 to .048. For the single rational plane on the saturating plant, it fell from .557 to .014. The measured discrepancy depends on the predictor. For the event two-stage scan on the linear-in-energy law the remaining error was .193. A common error in the timing of rotations can hide a good prefix estimate, and a good rate alone need not fix the prefix. [All 360 measurements](../results/sweeps/phase_modes/scores.csv).

### A reference from the same training records

Can the rates be estimated without seeing a test label? Under strong assumptions, **yes**. [Estimate](phase_identify.md) three frequency laws and a quartic spring from the first training token only. Use the remaining training observations to choose the law and transition. On the four original systems the corresponding change errors were $1.35\times10^{-8}$, $5.30\times10^{-8}$, $6.77\times10^{-8}$ and $2.02\times10^{-8}$. These are binary64 predictions against binary32 labels. The library includes every true generator. The first angle is known to be in a half-turn, the observations are noiseless apart from rounding, and the answer is highly sensitive to model mismatch. The constant fit selected a rational input model with slope about $-8.4\times10^{-10}$. This does not identify its denominator.

Holding the fitted saturating law fixed gives an informative comparison. With a first affine pass to estimate energy and a second affine pass for the final prediction, ID RMSE was .136, passing the .269 threshold. Release error was $3.33\times10^{-8}$ but change error was **.743**. Sequential energy feedback had the same release error and change error $6.77\times10^{-8}$. On the linear-in-energy plant the same scan solved release but missed ID. These are comparisons with a specific two-pass procedure. A longer cascade may repair it. [All eight fitted models per system](../results/sweeps/phase_identify/scores.csv).

### How many passes would repair it?

For this **particular iteration** the [answer](phase_scans.md) is one pass per contiguous hold. Inside any such hold all stages preserve the same distance to its center as at entry. Getting one more entry state right then fixes the speed throughout that hold. After a change the next wrong distance usually gives the wrong angular velocity.

On change, which has four holds, the errors relative to sequential evaluation at one, two, three and four passes were .716, .794, .573 and below $10^{-12}$ for the linear-in-energy fit. For the saturating fit they were .696, .743, .169 and zero to the reported precision. More passes sometimes **increased** the error. Splitting each hold into four smaller tokens leaves the mathematical threshold unchanged. Across all [114 stages](../results/sweeps/phase_scans/scores.csv), the largest complex-state discrepancy after subdivision was $1.70\times10^{-7}$, rounded up. The largest discrepancy over the theoretically exact prefixes of the original sequences was below $3.34\times10^{-14}$.

The new 16-hold test separates mathematical and practical accuracy. For the saturating fit the last RMSE against sequential response was .000199 after 11 passes, then $2.05\times10^{-10}$ after 15. For the linear-in-energy fit it was still .808 after 15 passes. Both reached zero relative to the same sequential evaluation on pass 16. Against the true generator the latter still had **.00678** RMSE, despite parameter errors below $2\times10^{-9}$. Numerical solution, model estimation and prediction accuracy are separate questions here.

## Eight short tests versus 128 ordinary examples

[Protocol](vote_replication.md) · [Frozen words](../results/sweeps/chosen_words/scores.csv) · [All 2,176 attempts](../results/sweeps/vote_replication/report/trials.csv) · [19,575 scores](../results/sweeps/vote_replication_scores/scores.csv) · [Per-system results](../results/sweeps/vote_replication_scores/summary.csv) · [Paired comparisons](../results/sweeps/vote_replication_scores/contrasts.csv) · [Seed differences](../results/sweeps/vote_replication_scores/pairs.csv)

We selected **eight 24-token words per system** on previous seeds, held the words fixed and trained on sixteen new seeds. One test detects a fit if any of its eight final answers is wrong. Of the 512 fits of the original four structured models across four systems and two schedules, 376 passed the ordinary qualification gate. The eight targeted examples exposed **318 of those 376** (84.6%). Eight ordinary examples with the same markers exposed **8**. Even the 128 ordinary examples used to qualify these fits had at least one wrong final answer in just 43. Qualification allowed up to six mistakes on those 128 examples. No training word matched any of the eight targets for its system in any of the 128 training banks, including unlabeled endpoints.

| Fits passing the ordinary gate | Count | Targeted | Same operations, waits moved | Shuffled | 90% waits | All waits | Eight ordinary | 128 ordinary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original four model types | 376 | 318 | 115 | 106 | 108 | 5 | 8 | 43 |
| Twelve model types outside selection | 1,325 | 573 | 91 | 148 | 127 | 3 | 5 | 57 |

The planned tests assigned zero to a failed qualification and used the full 512 fits of the original types. Across all 16 paired seeds the targeted panel beat each matched control. Against ordinary words the gain per original fit was .605 (paired 95% interval .554 to .657). Against the strongest control, which kept the order of the non-wait operations and the same final labels, the gain was .396 (.352 to .441). Each of the five Holm-adjusted p-values was .000153 rounded up. This validates transfer across seeds of these same systems. New model types cut the conditional detection rate roughly in half. Seeing no error on this test is weak evidence for perfect memory.

![Targeted words expose the most short failures. Rare operations reduce the fraction of perfect long trajectories even with voting.](../results/sweeps/vote_tests.png)

### What should the recurrence correct?

A vote transforms a probability distribution into the winner probabilities of three independent samples from it. A three-way tie goes to the first draw. After $p=hT_a$, voting twice on $p$ or applying $h$ to twice-voted rows agrees on every one-hot $h$. For a mixed state they generally differ. Either choice uses the same learned table and decoder, with the same initialization. The **read first** variant observes $p$ before voting and passes the voted distribution to the next step. A **mixture** averages per-state output probabilities. The ordinary rule averages logits and then applies softmax.

For each trained model, average the fraction of error-free trajectories at length 2,048 in two tests, ordinary and 98% waits. Set this score to zero if the fit misses qualification. Average across both training orders and all four fixed laws at each seed. Each cell below is based on 128 fits. The four rows are the only four of 15 comparisons passing **all** planned tests, including the bounds on losses at ordinary 192 and on qualification rate.

| Change | Score | Control | Gain | Paired 95% interval | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vote twice on the state vs rows | .485 | .057 | .428 | .382 to .474 | .00046 |
| Same, mixture readout | .411 | .299 | .112 | .041 to .183 | .02063 |
| Read first vs after one vote, mixture | .701 | .600 | .101 | .067 to .135 | .00082 |
| Read first vs after two votes, mixture | .623 | .411 | .212 | .178 to .245 | .00046 |

**Where the stronger claim failed.** With the mixture, reading before two votes beat squaring by .137 on the joint score. But its qualification rate fell by .172 and its ordinary 192-token final accuracy by .081. Switching to a probability mixture alone did not meet the full rule in **any** of seven matched tests. The best observed joint score, .701, still leaves many failures. The plain square model passed all 128 short gates, averaged 99.6% final accuracy at ordinary length 192, and was perfect on 95.0% of the ordinary 2,048-token trajectories. With rare operations only **2.12%** of its trajectories were perfect.

### A numerical failure that affected answers

One point GRU completed training but failed the batch-size check for staged echo8, seed 11304. The same 192-token sequence evaluated alone and in a four-item batch changed **23 answers** in GPU binary32. The maximum absolute logit difference was 4.827 rounded up. CPU binary64 reduced that to $2.43\times10^{-9}$ with no class flips, still over the fixed tolerance. Kept the failure and the [72 comparisons](../results/sweeps/vote_replication/replay-3.json). This blocks the general comparison family against square. Neither of the two planned families above includes this GRU.

For the other 2,175 fits, replay on ML2 matched 614,725,632 values exactly. The extra panels used CPU. Comparing their CPU ID predictions to saved GPU predictions gave [four different class decisions](../results/sweeps/vote_replication_scores/id_disagreements.csv) on four other point GRUs, using zero-based row and position. Only one was a final answer, changing 73 to 74 correct out of 128. All four missed the gate either way. No structured model's ID predictions changed class.

### Every finite sequence for every structured fit

The [new checker](vote_certificate.md) resolved all **2,048** fitted structured controllers on the four laws. For each set of exported parameters the question is whether the correct color **strictly** wins at every position on every clean word, including the initial marker. Interpret weights as exact dyadic rationals and use the exact real equations. After the search, reload and verify all [proofs](../results/sweeps/vote_complete/proofs.json.xz) using integer bounds on the actual operations. [Each decision, trial identifier and margin](../results/sweeps/vote_complete/scores.csv) is recorded.

| Update and observation | Exact on all words of 128 fits | echo8 | echo12 | echo16 | erase12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear | 0 | 0 | 0 | 0 | 0 |
| Square | 2 | 2 | 0 | 0 | 0 |
| Fourth power | 1 | 1 | 0 | 0 | 0 |
| Average transition logits | 0 | 0 | 0 | 0 | 0 |
| Two votes per row | 0 | 0 | 0 | 0 | 0 |
| One vote | 8 | 8 | 0 | 0 | 0 |
| Two votes | 10 | 9 | 1 | 0 | 0 |
| Read before one vote | 12 | 12 | 0 | 0 | 0 |
| Read before two votes | 20 | 16 | 1 | 0 | 3 |
| Mixture, linear | 0 | 0 | 0 | 0 | 0 |
| Mixture, square | 15 | 12 | 1 | 0 | 2 |
| Mixture, two votes per row | 0 | 0 | 0 | 0 | 0 |
| Mixture, one vote | 34 | 24 | 4 | 1 | 5 |
| Mixture, two votes | 24 | 17 | 3 | 0 | 4 |
| Mixture, read before one vote | **52** | 29 | 8 | 5 | 10 |
| Mixture, read before two votes | **50** | 30 | 5 | 7 | 8 |
| All 2,048 | **228** | 160 | 23 | 13 | 32 |

Forty-two proofs used a bound on total mass outside the true state. Another 186 used invariant sets in probability ratios. The checker verified 11,054 regions in all. The remaining 1,820 fits have explicit finite counterexamples. Of these, 238 witnesses are just a marker followed by a power of two waits. The longest such proposal has 32,769 tokens. A shorter witness can exist. This analysis is descriptive. No threshold in the paired tests was selected from these counts.

Two tempting proxies for memory are imperfect. **1,637** fits had a hard argmax transition and color table equivalent to the target. Just 228 of these executed every word correctly in their original soft dynamics. And **252** fits had zero observed mistakes across the nine additional panels including the very long ones. Their intersection with the exact proofs was 228. The other 24 still failed on some word. No model with a valid proof had any observed error there.

### A short suffix that detects drift after waiting

In a positive linear model at minimum width on the echo systems, strict correctness at every length forces **all learned matrices to share one stationary distribution**. The [proof and finite bound](stationary.md) allow arbitrary learned marker distributions. The obstruction is quantitative. If waiting mixes at a geometric rate, a nonzero stationary discrepancy and nonzero margin on a chosen short suffix give an upper limit on the number of waits needed to expose an error. The logarithmic dependence on small discrepancy is achievable. A noisy permutation preserving the uniform law can still have perfect signs forever in real arithmetic, even as its margin decays to zero.

The proof suggests exactly two suffixes per model, using a sort and a lookup in the **true** permutation machine. Each is tested with and without a single extra command before it and after varying numbers of waits. We checked [768 such choices](../results/sweeps/stationary/scores.csv) across the 384 learned linear controllers on the three echo systems. Every choice exposed an error. Of 768, 101 already had a mistake on the suffix and four more with the extra command. Both choices for **325 of the 384** got all markers right without the leading waits. Taking the shorter of the two witness lengths per fit gave medians 30.5 for ordinary linear, 69.5 for row voting, 58.5 for linear with a mixture and 37.5 for row voting with a mixture. This is a post-hoc test with a mathematical guarantee for the stated conditions. A state-dependent vote does not have a shared linear transition, so this argument no longer applies.

## How many short observations buy a long forecast?

A model can have all the states and operators it needs and still miss the phase at late times. In the [short reset experiment](phase_precision.md), training has $n$ bounded commands and observes only position with independent Gaussian noise of SD $\sigma$. Test queries release a known initial displacement and ask for position at a random time up to $T$. Allow adaptive training with a bounded number of commands between resets. If the rate is twice continuously differentiable with bounded derivatives and known at the initial energy, the smallest worst-case mean squared error over the specified class has order
$$\min\{1,T^2[n^{-4}+(\sigma^2/n)^{4/5}]\}.$$
If only the slope of a straight line is unknown, it has order $\min\{1,T^2\sigma^2/n\}$. At fixed nonzero noise these give sample size exponents of 2.5 and 2 for a long forecast at fixed small error. The proof controls how much a short sequence of steerable commands can reveal about a narrow energy interval. It also gives an explicit sampling strategy. A hole in the set of energies actually visited can impose a permanent ambiguity.

The [numerical experiment](phase_precision_test.md) uses structured estimators of angular frequency, with the branch for inversion known. For each training set, integrate squared position error analytically over $[0,T]$, then average across 256 test energies. Report the first grid bracket where RMSE reaches .10, refined by bisection. There are 32 matched draws, three noise levels and nine sample sizes. These are descriptive results for specific functions. The power law in the proof is a worst-case bound.

| True rate at SD .03, 2,048 observations | Piecewise linear | Fit the slope | Fit a cubic | Sample only at the far endpoint |
| --- | ---: | ---: | ---: | ---: |
| Straight line | 93.0 | 563.9 | 216.1 | 953.6 |
| Smooth with two ripples | 91.4 | 11.2 | 33.1 | 8.5 |

Entries are median forecast horizons in time units. The first three columns have identical data. The last uses the entire budget at one energy and assumes linearity. On smooth rates the interpolator's log-log slope against sample size was 2.036 without noise, .381 at SD .003 and .380 at .03. The endpoint design on lines gave .495 at .03. The noiseless straight line often never crossed the threshold by $2^{30}$. See [horizons and censoring](../results/sweeps/phase_precision/horizons.csv), [slopes and 95% descriptive bootstrap intervals](../results/sweeps/phase_precision/slopes.csv) and [all 18,144 curves](../results/sweeps/phase_precision/scores.csv).

![Horizon versus observations for smooth and linear rates and rates with missing coverage](../results/sweeps/phase_precision.png)

### Filling a gap without collecting more data

Two laws that differ only on the interior half of the energy interval give **identical observations** if all the commands use the outer quarters. Even the predictor allowed to average the two true waveforms reaches .10 RMSE on the pair at a median 20.07 time units. With 2,048 observations at SD .03 the interpolator reached 18.68 and 18.97 on the two signs. The [follow-up](phase_gap.md) moved the commands onto a grid covering the whole interval. It held the laws, noise draws, sample budget, test points and estimator fixed. Median horizons rose to **93.13 and 94.65**. The median paired gains were 73.49 and 75.30 with descriptive 95% bootstrap intervals [67.13, 81.79] and [67.94, 81.22]. A classifier given both complete laws could distinguish them at about .92% error with just four measurements at the center. That assumes much stronger prior knowledge. See [the matched comparison](../results/sweeps/phase_gap/horizons.csv) and [the two-law calculation](../results/sweeps/phase_gap/intervention.csv).

## When the command comes from attention

In a [one-seed pilot](keyed_pilot.md), the model sees four key-value pairs in a random order, then receives queries with gains and durations. The key associated to each query is unknown. The values vary from one history to another. Only position loss is available for learning both the read and the dynamics. The new wave system has a sinusoidal perturbation to the rate and lies outside the affine and rational families. Of 115 fits, 101 passed the full-path ID gate. Checkpoint replay matched all 2,760,000 values exactly.

All **105 of 105** fits with a designated attention read learned the right top key on all four queries. Of the ten ordinary Transformers that read the whole prefix on their own, four passed ID. With explicit retrieval, 97 of 105 did. These architectures differ in the dynamics as well. After training, [replace the read by its argmax](../scripts/keyed_reads.py) with all other parameters frozen. Independently check it against the simulator. These agree exactly. The top key alone is a poor diagnostic of the long forecast.

| Two pulses followed by one long hold | Constant | Linear in energy | Saturating | Duffing | Wave |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention plus token GRU | .484 | .670 | .520 | .467 | .724 |
| Attention plus rotation hybrid | .457 | .559 | .471 | .407 | .457 |
| Single plane with energy feedback | .052 | .153 | .561 | .661 | .595 |
| Same with exact read | .051 | .306 | .616 | .671 | .633 |
| Learned MLP rate | .092 | .154 | .521 | .661 | .689 |
| Same with exact read | .094 | .397 | .495 | .687 | .630 |
| Warped coordinates | .184 | .779 | .631 | .213 | .680 |
| Same with exact read | .190 | .809 | .615 | .273 | .691 |

Entries are terminal RMSE for the original soft read unless indicated. All shown fits passed the original ID gate. With a linear law and a single plane, the mean correct probability was .9969 and command RMSE on pulse tokens was .0012. Eliminating this last error doubled the long forecast error. The dynamics parameters were trained jointly with imperfect reads. Overall, hard execution improved 48 of the 105 fits on this endpoint. The specialized models know that a command sets the center of a rotation, and most use two state coordinates and a fixed readout. The hybrid uses a learned residual observation. This comparison motivates a separate test of training the read and motion together at higher precision.

[All fits](../results/sweeps/keyed_pilot/report/trials.csv) · [All splits](../results/sweeps/keyed_pilot/report/metrics.csv) · [All 945 read interventions](../results/sweeps/keyed_reads/scores.csv)

### What changes when the read can be exact during training?

A [controlled pilot](routing_pilot.md) reused the first training draw and every input and target. Replace softmax by projection onto the probability simplex at the same initial sensitivity. This can assign exactly zero mass to irrelevant keys. All 25 fits with this read achieved exact attention on every key and passed ID. The five additional softmax fits with a local basis model passed ID too. An independent replay matched all 720,000 new predictions.

On the linear-in-energy system, error for the single plane went from **.15293 to .00394**, compared to .306 when hardening the original learned read after training. On the saturating system the respective training variants gave .56130 and .55530. Memory accuracy alone gave little improvement with an incorrect frequency law. Replacing that line by a line plus 17 learned Gaussian basis functions gave **.09574** on the saturating system and **.07037** on wave. On Duffing this model gave .59693, compared with .16134 in warped coordinates. These numbers use one seed. See [all fifty matched forecasts and attention matrices](../results/sweeps/routing_scores/scores.csv).

## When the training durations vary

Earlier, fixing one coordinate of the duration input after training was invisible on the training set. This [four-GPU replication](cadence_replication.md) removes that ambiguity. Draw the duration independently in $[3/32,5/32]$ for each command. Train one model with that duration entering both the token embedding and the recurrence and the other with a constant in the embedding. The recurrence always gets the true duration. The parameter counts match. Give 96 fresh commands at duration $1/32$ for testing, so expected total physical time stays at three. Require an improvement at least .001 and 10%, a positive lower interval endpoint, no adverse mean difference on a smaller shift, 16 first-attempt ID passes per arm and Holm-adjusted probability below .05 across all 120 tests. All estimates condition on the common evaluation set.

![Mean improvements, 95% intervals and decisions for six fields](../results/sweeps/cadence.png)

All **1,536 fits** finished on the first attempt and passed ID. Checkpoint replay on the four cards matched **85,125,120 scalar predictions** exactly. The independent CPU pass scored all 1,536 model outputs. **63 of 120** tests passed. Keeping the duration out of the input projection improved error on 92 of 96 individual pairs with diagonal relaxation and 96 of 96 pairs with cubic feedback. All twelve comparisons passed, including both new systems.

| Mean path RMSE | Linear | Absolute | Cubic | Asymmetric | Saturating | Two stages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Token SwiGLU | .08311 | .09744 | .08589 | .09807 | .09909 | .09091 |
| Token GRU | .06168 | .05459 | .05044 | .06235 | .06631 | .07405 |
| Token liquid | .02116 | .03658 | .03320 | .02596 | .02723 | .02542 |
| Hybrid diagonal | .01911 | .02050 | .02348 | .02062 | .02920 | .03076 |
| Hybrid cubic feedback | .01982 | .01850 | .01730 | .02179 | .02904 | .03077 |
| Fixed projection, diagonal | .01054 | .01538 | .01859 | .01378 | .01535 | .01911 |
| Fixed projection, cubic feedback | .01099 | .01155 | .00996 | .01472 | .01620 | .01873 |
| Fixed projection, two slopes | .01079 | .01541 | .01687 | .01357 | .00974 | .01083 |
| Local diagonal | .00067 | .00728 | .00829 | .00263 | .00968 | .00749 |
| Local cubic feedback | .00081 | .00318 | .00135 | .00273 | .00938 | .00727 |
| Local two slopes | .00058 | .00318 | .00450 | .00252 | .00384 | .00431 |

With the projection fixed, **cubic feedback beat diagonal on two of six systems**. For the absolute law the mean reduction was .00384, paired 95% interval [.00258, .00510]. On the cubic law it was .00864 [.00705, .01022]. The adjusted probability was .00366 in both cases. These two higher rates at large displacements were the same cases that favored this update with constant training durations. With time in the embedding, only the cubic field passed this comparison.

The two new systems have a first compartment whose rate decreases with displacement. A second cubic compartment is present in one. A [piecewise linear cell](cadence_pilot.md) can give the inner and outer regions different slopes in either order. With the same fixed projection that cell beat diagonal by .00561 [.00325, .00796] and .00828 [.00610, .01045], both adjusted probabilities .00366. Cubic feedback passed neither. In the local models without attention, the two-slope rule beat diagonal on all four of these nonlinear systems. Against that rule local cubic feedback cleared the thresholds on the cubic system alone. The local models also agreed with their own subdivided predictions to within $4.43\times10^{-7}$ RMSE. The largest absolute order contrast for the commuting local diagonal was below $1.50\times10^{-7}$.

For these data, the advantage of a physical clock survives randomized training intervals. The choice of nonlinear law depends on how the system responds to large displacements. Several local models also have much smaller errors than the Transformer versions, a limit on what these comparisons imply about using attention here.

[All fits and costs](../results/sweeps/cadence_replication/report/trials.csv) · [All forecasts by split](../results/sweeps/cadence_replication_scores/scores.csv) · [1,920 paired effects](../results/sweeps/cadence_replication_scores/pairs.csv) · [120 decisions](../results/sweeps/cadence_replication_scores/contrasts.csv)

## How accurate must an attention read be?

A forecast can fail even when every query picks the right key. Give a decoder the true motion law, the two durations, and one linear read of four independent continuous values. Ask for one position after a single displacement and a free wait uniformly drawn between $T$ and $2T$. The query determines which value is needed. Every bit of information about the values must pass through the read.

On the spin system, [the calculation](read_precision.md) gives optimal mean squared error of order $\min(1,T^2e^{-2g})$ for one softmax head with gap $g$ between the target logit and the largest distractor. Once $Te^{-g}$ grows without bound, even the best decoder loses all improvement over predicting zero. A fixed uniform second head and a signed output can cancel the three distractors exactly at **finite** logits. Simplex projection and correct hard selection can also recover the exact value.

More generally, write $\delta$ for the distance of the requested coordinate vector from the row space of all available reads. Suppose the model can store only $B$ bits about these values before learning the wait time. In the version with an unknown twice differentiable rate, allow $n$ bounded short training measurements with Gaussian noise of standard deviation $\sigma$. Over the rate class specified in the proof, the optimal worst-case risk has order
$$
\min\left(1,T^2\left[\delta^2+2^{-2B}+n^{-4}+(\sigma^2/n)^{4/5}\right]\right).
$$
An extra bit can double the useful wait if the other terms are small. At fixed nonzero noise this also requires sample size of order $T^{5/2}$. This result assumes a density for the dictionary, fixed linear reads for each query and no access to the values through a cache or another path. It places no such limit on unrestricted attention or a finite test list.

![Optimal estimated mean squared error relative to predicting zero as waits and read precision change](../results/sweeps/read_precision.png)

In a [numerical check](read_precision_test.md) with known dynamics, we sampled 65,536 dictionaries. Each has a second independent draw **conditional on exactly the same read**. Half the mean squared difference of the two true positions estimates the minimum attainable MSE. The measurement integrates analytically over wait time. With three equal distractors, put $\rho$ equal to their combined weight divided by the target weight. At $T\rho=1$ the predicted limiting MSE was .21536. At $T=16{,}384$ the estimate was .21512 with standard error .00059 across 16 draws. A uniform code with $B$ bits gave MSE from .166 to .169 at $T=2^B$ from 2 to 16 bits. The prescribed two heads recovered the command within $5.56\times10^{-16}$ in binary64.

We also inserted two actual learned reads from the first spin pilot. The first column below estimates the irreducible error at $T=32$. The second directly drives the true law with the learned command. The zero predictor gave .48477. At $T=262{,}144$, all three optimal or zero errors agreed within .00002. This single-pulse calculation uses new continuous dictionaries. The earlier two-pulse numbers reflect both memory and learned motion.

| Learned read | Minimum estimated RMSE | Direct RMSE |
| --- | ---: | ---: |
| Single plane | .11517 | .24676 |
| Gaussian basis | .13937 | .29816 |

[Summary and standard errors](../results/sweeps/read_precision/summary.csv) · [Simulation](../scripts/read_precision.py)

## Learning the right key from short pulses

What if only the key association is unknown? Train four logits on 32 short position observations with **no key labels**. Our [full-batch analysis](read_optimization.md) shows that in this noiseless setting the number of ordinary gradient steps needed for a fixed small forecast error grows as $T^2$ for softmax and $\log T$ for a centered read. The latter multiplies the softmax read by 1.25 and subtracts .25 times the uniform average. Both have the same four free logits. The centered model has an interior optimum at finite scores. With a sufficiently small constant step its read error decreases exponentially. For ordinary softmax the optimum is a vertex and the error falls as the inverse square root of the number of updates. The argument allows unequal distractors, a finite sample of full rank on the space of weight differences, and asymmetric initialization.

![Training loss and long-wait error over gradient steps for centered and ordinary softmax](../results/sweeps/read_optimization.png)

[Sixteen draws](read_optimization_test.md) with two starting conditions gave the following median RMSE over waits from 32 to 64. With uniform initial logits **all 16 draws picked the right key after one step** in both models. Hard selection then solved the task exactly. With independent normal logits the latest first correct choices were at steps 223 and 141. Every centered fit crossed .10 at a saved checkpoint by step 8,192. No ordinary fit crossed by step 32,768. Maximizing top-key accuracy alone would miss the entire gap.

| Start and read | 2,048 steps | 4,096 | 8,192 | 32,768 |
| --- | ---: | ---: | ---: | ---: |
| Uniform, ordinary | .67434 | .67845 | .64638 | .46242 |
| Uniform, centered | .18474 | .03479 | .00154 | $1.82\times 10^{-10}$ |
| Normal, ordinary | .67517 | .67294 | .64318 | .45353 |
| Normal, centered | .38805 | .09445 | .00480 | $6.46\times10^{-10}$ |

Subtracting nearly identical wave powers affected very small errors. We retained [the initial scores](../results/sweeps/read_optimization/scores.csv) and [rescored](../results/sweeps/read_rescore/scores.csv) 312,508 individual terms with a local expansion. The largest change in a squared score was below $7.9\times10^{-14}$, with no change to threshold decisions. The revised values at the largest change per run agreed with 75-digit arithmetic within $2.23\times10^{-16}$ absolute. The table and plot use the revised values.

### Joint training with unknown motion

The proof requires known dynamics and gradient descent. A separate [development pilot](centered_pilot.md) trained the read and motion together using AdamW. We scaled the scores to match the initial probability derivative across centering strengths. All 45 new fits passed ID. CPU replay matched 1,080,000 outputs exactly. On the same one-seed spin task with two pulses, the affine rate gave terminal error .00379 with strength .25, .01547 with 1 and .06776 with 4. The earlier ordinary and projected reads gave .15293 and .00394. These values motivate .25 for further tests.

With strength .25 the Gaussian basis gave .00665, .08067, .08749, .65758 and .06191 for constant, spin, saturating, Duffing and wave systems respectively. The warped model did much better on Duffing at .15877. All [75 matched fits](../results/sweeps/centered_scores/scores.csv) chose the right key on all four queries. Signed reads can produce values outside the dictionary range. The largest magnitude was .61774 with true magnitudes bounded by .6. Getting the key right leaves the accuracy of the command, the law and its repeated execution to check.

## A third displacement after training on two

A [pilot](displacement_pilot.md) replaced the long history with just four dictionary tokens followed by two pulse and release pairs in training. At test time a third distinct key triggers a further displacement. This changes the number of operations even at ordinary durations. For the primary test the last release lasts 32 to 64. The oscillator rotates around each commanded center at a rate affine in squared distance from it. Each training example has four scalar position labels after the dictionary. The learner sees no states or velocities.

On one [anchor draw](../results/sweeps/displacement_pilot_scores/scores.csv) the centered single plane gave .00092 terminal RMSE for an ordinary third release and .03827 on the main test, compared with .02167 on the main test for projected attention and .41531 for softmax. The centered two-pass control gave .80663, the 16-plane Transformer with feedback .54210 and the zero predictor .53100. The basis model using only input to estimate the rate missed ID. The other 18 arms passed. Three of 128 test histories exceeded the highest training squared displacement. All 518,016 predictions replayed exactly.

At twelve pulses and a long release the same centered and projected single planes gave .79748 and .51551. Removing all read error **after** fitting made the centered model's third-pulse score worse at .05681. With its learned read and the exact motion law, the score was .02215. Errors in different fitted components can partially cancel. Interventions are separate counterfactuals, and their squared errors need not add.

### What transferred to 48 new systems?

[The replication](displacement_replication.md) used 16 independent parameter and training draws, each with three related motion laws. Each fit learns only from positions. We varied the two coefficients of a line in squared distance, added unknown saturation and sinusoidal terms to make a second family, and added weak damping to the original line for the third. The 16 drawings per family are the paired units. Every comparison conditions on the same 128 evaluation histories. The three families share draws.

The 912 ML2 fits finished on the first attempt with **832 ID passes**. Independent checkpoint replay matched **24,864,768 scalar predictions** exactly. In each family all six Transformer variants missed ID on the same three seeds. The centered basis using only input to infer the rate also missed on 15 of 16 line draws and 11 of 16 damped draws. All other fits passed. A failure blocks a positive result involving that model. Every fit is retained in the means.

![Mean terminal error after three and twelve displacements for three families of new oscillators](../results/sweeps/displacements.png)

| Motion and attention | Line | Ripple | Decay |
| --- | ---: | ---: | ---: |
| Zero predictor | .59539 | .52297 | .07814 |
| SwiGLU Transformer, centered † | .6165 | .5338 | .1500 |
| GRU Transformer, centered † | .6182 | .5352 | .1543 |
| Liquid Transformer, centered † | .6161 | .5333 | .1351 |
| Rotation Transformer, centered † | .6123 | .5413 | .1472 |
| Single plane, softmax | .3899 | .6909 | .5612 |
| Single plane, centered | .0874 | .6848 | .5641 |
| Single plane, projected | .0299 | .6907 | .5658 |
| Gaussian basis, softmax | .5087 | .2533 | .5654 |
| Gaussian basis, centered | .3661 | .1668 | .5609 |
| Gaussian basis, projected | .3339 | .1676 | .5758 |
| Gaussian basis, sharp softmax | .3108 | .1091 | .5660 |
| Damped, softmax | .7122 | .6462 | .1252 |
| Damped, centered | .7204 | .6079 | .0669 |

Entries are mean terminal RMSE on the third displacement followed by a wait of 32 to 64. † marks 13 ID passes in each column. The single plane, basis and damped models have special knowledge of the observation and the location of each rotation center. The rotation Transformer has to infer all sixteen centers and a readout. The large gap between them cannot establish an effect of replacing a feedforward layer.

Of 66 fixed directed tests, **43 were eligible and 14 passed** the complete rule. The rule includes a paired interval, Holm adjustment, a minimum effect of .01 and 10%, no sign reversal at a milder wait and beating the terminal zero predictor. These are three useful comparisons.

* **Line.** Projected single beat softmax single on all 16 draws by .36003 on average, paired 95% interval [.31672, .40335], adjusted $p=.00201$. The centered single beat its two-pass control by .73379 [.69597, .77161]. On the other two families even the projected single lost to predicting zero.
* **Ripple.** Centered basis beat centered single by .51792 [.45420, .58165] and its own two-pass control by .58787 [.56250, .61324]. Both adjusted probabilities were .00201. The sharper softmax basis had the lowest mean among these fits. The planned comparison favored centering as the hypothesis and found a difference in the opposite direction with adjusted $p=.353$. There is no confirmed advantage over sharp softmax.
* **Decay.** The centered damped cell beat ordinary softmax damping by .05825 [.02988, .08661], adjusted $p=.02197$. The mean error of predicting zero was only .07814. Against the centered two-pass damping control the predeclared rule did not pass. At twelve pulses, centered damping gave .08598 and zero gave .07980.

All 96 projected fits learned the exact lookup. In the independent motion-only counterfactual, replacing the lookup with the true one increased mean error for the centered line model on line from .0874 to .1343. On ripple the corresponding centered basis moved from .1668 to .1638. With the learned reads and the true motion, errors were .0638 and .0340 respectively. Among the 2,048 third-displacement queries in each family, 34 line, 16 ripple and 13 decay examples reached a larger squared distance than the maximum in their training bank. A history below the maximum can still include poorly sampled states.

[All trials](../results/sweeps/displacement_replication/report/trials.csv) · [Per-draw differences](../results/sweeps/displacement_replication/contrast_seeds.csv) · [All 66 comparisons](../results/sweeps/displacement_replication/contrasts.csv) · [Short and long holds, interventions and subdivision](../results/sweeps/displacement_replication_scores/scores.csv)

### A sign error and a precision limit

An [additional audit](displacement_precision.md) traced the Transformer failures to a shared pattern. For seeds 17285, 17472 and 17589, **all 54** Transformer fits missed all four keys. Each other fit answered all four correctly. The failed models gave negative response to a positive command relative to its sign reversal, both before and after training. Their initial loss derivative pointed away from the intended key. On average over the four queries each fitted weight on the requested key lay between −.06246 and −.06112, close to the lowest possible weight of −.0625. Another 102 Transformer fits started with both adverse signs but recovered. A bad initial sign alone cannot diagnose a final failure.

The scoring check also verified the original per-token losses on the first update within $7.16\times10^{-6}$. When the entire forward pass changed from GPU binary32 to CPU binary64 the third-displacement predictions moved by at most .000367 individually and the largest change of any 16-draw mean RMSE was .00000141. At twelve displacements **81 of 116,736** positions moved by more than .1 and one moved by 2.581. All 81 belonged to the small specialized cells. Changing CPU binary32 to binary64 only in the motion moved 52 predictions by more than .1. Recomputing the read in binary64 while keeping the motion in binary64 moved 45 by more than .1. These sets can overlap. The largest change to a 16-draw mean at twelve was .00278 or less. The original device results remain primary. Matching a checkpoint bit for bit in its original environment establishes reproducibility under that arithmetic.

[All initial slopes, gradients, weights and precision comparisons](../results/sweeps/displacement_replication_precision/scores.csv) · [Repeated rotations with exponential sensitivity](linked.md) · [A bounded example with exponentially many independent forecasts](shears.md)

## Training order and the same neural architectures

The [4,320-fit test](alignment.md) asks what happens when every value in each column of the training data is preserved, but we change the order in which values of different columns appear together. Each seed supplies the same 24,576 histories of 24 values over three units of time. The **hold** design keeps half of the histories intact. For the other half, sort each of the first 23 columns into the rank order of the first and leave the last column intact. The **reverse** design just flips the ranks of column 23 relative to hold. The measured response is generated again after reordering. No response is supplied at test time. We score a strong, sustained input followed by a single switch in sign.

The [independent data check](../results/sweeps/alignment_inputs/scores.csv) confirmed the column multisets and shared evaluation cases. On the edge system the response differs from the linear system only above a displacement of 1.8. Uniform training never reached that displacement in 393,216 histories across 16 seeds. The maximum was 1.743. **Zero** of those histories contained even one different observed label. Hold exposed 912 histories with a different label, reverse exposed 9,438. In the test, 64 of 128 jump histories contain a difference, with only .000405 RMS terminal separation. The neural errors below are much larger than that. The order effect can improve overall extrapolation without resolving this particular difference in the two laws.

![The change from training order and the change from replacing the feedback sublayer](../results/sweeps/alignment.png)

All 4,320 fits passed ID and all 148,746,240 predictions replayed exactly on CPU. Four first attempts were interrupted. We retained them, resumed from the same banks and excluded the affected comparisons from positive decisions. Each of the three families used 16 training draws and a common evaluation set, two-sided paired sign flips, paired Student intervals, a practical threshold and separate Holm adjustment.

**Order.** Reversal passed 71 of 90 tests against uniform training and 34 of 90 against hold. Of the 180 tests, five involved retries. The feedback hybrid passed all ten of its comparisons. Its error fell relative to uniform on all 80 paired draws across the five fields and relative to hold on 77. These 80 outcomes share seeds. There is a cost on the original distribution. Relative to uniform, the same feedback hybrid's ID error increased on 67 draws by an average of .00080 over all 80, and SwiGLU's increased on all 80 by .02976 on average.

**Sublayer.** Sixteen of 55 tests passed, with three involving retries. For the hybrid with cubic feedback, only the cubic field cleared **all three** comparisons against diagonal relaxation, token SwiGLU and token GRU after reversal. Mean terminal error was .00615 compared to .01357, .02177 and .01081. The reductions were .00742 [.00364, .01120], .01562 [.01099, .02025] and .00466 [.00270, .00662] with adjusted probabilities .0114, .00168 and .00494. On the absolute field the diagonal hybrid had lower mean error than cubic feedback. In scalar point models both nonlinear updates passed against diagonal there.

| Jump RMSE with reversed training | Linear | Edge | Absolute | Cubic | Asymmetric |
| --- | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | .01468 | .01457 | .02483 | .02177 | .01963 |
| GRU | .00561 | .00552 | .01039 | .01081 | .00968 |
| Diagonal hybrid | .00874 | .00859 | .00744 | .01357 | .01676 |
| Cubic feedback hybrid | .00787 | .00773 | .01366 | .00615 | .01483 |

**Objective.** On ordinary uniform training, using the previous mean at training time improved free rollout on fourfold faster commands in **10 of 12** tests against training by free rollout. One comparison involved a retry. This includes all nine comparisons on linear, absolute and cubic. The single parallel Newton correction passed **zero of 12** and its largest mean benefit was .000074, below the .00025 minimum. Full path RMSE on the cubic field with its corresponding scalar law was .00189 for preceding-mean training and .00279 for rollout training. Changes on the jump test had mixed signs. Performance on a new time resolution and on a new combination of state and command are separate questions.

[All runs](../results/sweeps/alignment/report/trials.csv) · [4,144 paired differences](../results/sweeps/alignment/contrast_seeds.csv) · [259 decisions](../results/sweeps/alignment/contrasts.csv) · [Training banks and record hashes](../results/sweeps/alignment_inputs/paired_banks.json)

## Repairing a sign without repairing long forecasts

Did an early sign error cause a model to learn the wrong key? The [intervention](orientation.md) repeated six Transformer variants on the same 16 line systems from the four-GPU displacement study. Training used CPU with the same examples, initial seeds and optimization schedule as before. All 96 original trial IDs check against the same bank digests on ML2. The ID failures and incorrect keys were identical across the two devices. All 384 CPU fits completed and all **10,469,376** replayed predictions matched.

| Readout policy, 96 fits each | ID passes | All four keys correct | Mean intended weight | ID terminal | Third short | Third main | Third long |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original on ML2 | 78 | 78 | .802 | .1864 | .5928 | .6150 | .5994 |
| Original on CPU | 78 | 78 | .802 | .1867 | .5930 | .6150 | .5993 |
| Flip negative initial output | 96 | 96 | 1.001 | .1214 | .5728 | .6227 | .6168 |
| Zero initial output | 96 | 96 | 1.001 | .0851 | .5484 | .6141 | .6058 |
| Add the command | 96 | 96 | 1.003 | .1296 | .5723 | .6152 | .5974 |

Errors are averages of per-fit terminal RMSE. The main test uses a 64-fold release. Predicting zero gives **.5954**. The signed attention weights can exceed one. The probe changed 60 of the 96 initial linear heads. Weights and predictions on the other 36 matched the original CPU fits byte for byte. Zero initialization also set the first gradient on the read to zero on every fit. Both it and the added command gave the same recovery of all 18 failures as the targeted sign flip. On those 18 the latter improved short error from .7273 to .6151 but increased main error from .6396 to .6797 and long error from .6240 to .7019. Among the other 78, main error increased in 22 cases under the sign flip, 39 under zero initialization and 36 with the extra command.

Correct reads are easy to restore here. A model that knows what command was sent still has to learn the subsequent rotations. These examples motivated the intervention, so the table measures repair on known cases. The six layers share initial features and training histories within a draw. They give 16 systems, not 96 independent draws.

[All matched changes](../results/sweeps/orientation_pairs/scores.csv) · [Input checks](../results/sweeps/orientation_pairs/paired_banks.json) · [Training and ID](../results/sweeps/orientation/report/trials.csv) · [First gradients and final slopes](../results/sweeps/orientation_precision/scores.csv)

## A bit lost before the first rotation

A separate worst-case [two-center construction](linked.md) uses the same oscillator as the spin study. All commands after the first are fixed, each change of center lasts 10 and the true state always has magnitude below 1.12. Varying only the first duration can produce **every** binary word of any finite length in the subsequent positions. Read each bit by thresholding at .45 with at least .09 margin. The initial durations get exponentially closer for strings with long shared prefixes. This is a designed input family. Its frequency in random tests is unknown.

![Final-bit mistakes from quantization and roundoff](../results/sweeps/linked.png)

The [exhaustive numerical check](linked_test.md) solved all 2,046 words through ten bits using at most six Newton iterations. Independent complex propagation at 100 decimal digits differed from reconstructed positions by at most $1.88\times10^{-72}$. At length ten, pairs differing only in the last bit used durations $3.21\times10^{-17}$ to $1.89\times10^{-16}$ apart. A uniform grid needed 55 fractional bits to avoid collisions. Binary64 kept 857 distinct values for 1,024 inputs. The best decoder of the rounded input made 167 errors. Propagating the rounded duration at high precision made 176. Computing the entire trajectory in binary64 made 444, or 447 when splitting every long hold into ten unit steps. More evaluations of an exact formula need not restore sensitivity lost to floating point.

[Every word](../results/sweeps/linked/words.csv) · [Uniform grids](../results/sweeps/linked/codes.csv) · [Floating-point tests](../results/sweeps/linked/scores.csv)

## Training on 480 letters to predict 576

The strongest length separation here involves the **choice of training sequences**. A bounded system with six real coordinates accepts two angular commands and a binary word. Each bit costs two rotations. At nominal timings a letter adds one angle into the other, modulo a full turn. Two unknown constant offsets affect these additions. All training and test labels are scalar observations. A fresh noisy training label costs one reset.

### The mechanism

At length $m$, each of the $2^m$ possible words gives a different Fourier frequency in the two initial angles. For independent fair letters and uniform angles these forecasts are orthogonal. The [dimension calculation](shears.md) gives the exact best mean squared error with $r$ common linear features of the preparation,
$$
 \tfrac12 (1-r/2^m)_+.
$$
A fixed-degree polynomial observation of an affine recurrent state has a similar requirement after counting its monomials. A **width-two affine scan with a cosine readout** solves the noiseless problem exactly. No claim about all parallel models follows. Large angles, sensitivity and precision are the costs of that solution.

The [training-length theorem](shear_limit.md) addresses any learner in a known two-offset family. Let $L$ be the longest training word, $N$ the number of independent noisy terminal labels and $\sigma$ the noise standard deviation. Typical test frequency grows like $\exp(.396212m)$, while the largest training frequency grows like $\phi^L$ with $\phi$ the golden ratio. At fixed positive noise, if $N/(L\log(L+2))$ tends to infinity, the minimax MSE approaches
$$
 \tfrac12\big[1-\Phi(c)\big], \quad
 c=\lim\frac{L\log\phi+\log(\sqrt N/\sigma)-.396212m}{.148905\sqrt m},
$$
where the constants are rounded here and $\Phi$ is the standard normal distribution function. With polynomially many labels in this range the transition is near **82.34%** training length as a fraction of test length. With only fair random training words and polynomially many labels, any fixed positive proportional length increase asymptotically costs all the predictive gain over zero. Alternating words reach higher frequencies. Measuring them on a ladder of lengths disambiguates the number of turns.

### What happened with noisy labels

![Calibration advantage and its end](../results/sweeps/shear_calibration.png)

We [fit the two phases](shear_calibration.md) from actual noisy scalar observations with standard deviation .5. Compare two words per length and their two quadratures under the same number of repetitions and identical noise. The random design uses a fair word and its complement. Both designs get the same estimator. All MSE values integrate exactly over fresh initial angles and average over test words and 128 systems. Parentheses give one standard error over 16 independent blocks. The bounds are population bounds evaluated on the sampled test frequencies. Monte Carlo errors can put an observed average slightly below one.

| Training limit | Test length | Labels per system | Alternating | Lower bound for this design | Random |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 24 | 3,520 | .000754 (.000053) | .000789 | .02342 (.00323) |
| 40 | 48 | 8,000 | .000671 (.000071) | .000613 | .16717 (.01354) |
| 80 | 96 | 17,920 | .000750 (.000071) | .000773 | .42135 (.00723) |
| 160 | 192 | 39,680 | .001959 (.000225) | .001729 | .49877 (.00024) |
| 320 | 384 | 84,480 | .004337 (.000194) | .003846 | .50000 |
| 480 | 576 | 134,400 | .006128 (.000269) | .005383 | .50000 |

This 480-letter design costs 97,104,000 elementary commands per system. The direct estimator from the proof gave .006143 at 576. At 600 the chosen design's MSE was already .3480. At 624 it was .4988. Both the finite bound and the data approach the .5 error of an all-zero predictor. The random design suffered incorrect branch choices in 23 of 768 fits. The alternating design had none. At 576, the bound for the random design itself rounds to .5. Even perfect branch choices cannot generally overcome a lack of phase resolution.

![Finite precision and training length bounds](../results/sweeps/shear_scaling.png)

A [second experiment](shear_scaling.md) used 32,768 test words per length. At length 16,384, training through 81.25% of that length gave lower and upper bounds both rounding to .500. At 82.50% they were .0659 and .0878. These are sampled bounds, without fitting at that size. For a separate rounded-angle calculation, the maximum discrepancy between exact bin risk and its normal limit on the sampled grid fell from .342 at 16 letters to .0149 at 16,384.

We checked the 2,304 estimated offset pairs independently and replayed the most sensitive 576-letter forecasts in 384 cases by high-precision complex rotations. The largest discrepancy was below $4.45\times10^{-16}$. The experiment assumes exact command timing, high-precision arithmetic, a known functional form and no process noise. It tests the price of calibration. It provides no evidence that a liquid FFN learned to handle a 576-letter input.

[All estimates](../results/sweeps/shear_calibration/fits.csv) · [66 conditions](../results/sweeps/shear_calibration/summary.csv) · [Independent verification](../scripts/shear_verify.py) · [Long-word estimates](../results/sweeps/shear_scaling/summary.csv)

## When to measure a small timing change

At exactly the intended times, a phase calculation predicts every word in the preceding study. Can we infer how the flow changes if some commands run for less time? In the [return family](return_timing.md) multiply the generator by $1+\lambda(P-1)^d$ for $P=|y|^2$, with $y$ the held coordinate. At all nominal times $P=1$. **Even observing every state of every nominal trajectory leaves all $\lambda$ indistinguishable.**

Shorten the first return from $\pi/2$ to $\arccos\varepsilon$ with both angles zero. In the next letter the original trajectory is close to an extremum of the observed position. The derivative in $\lambda$ is of order $\varepsilon^{2d+1}$ at its end and $\varepsilon^{2d}$ halfway through. With a fixed maximum number of letters, the minimax sample orders for a fixed extrapolation accuracy are $\varepsilon^{-4d-2}$ and $\varepsilon^{-4d}$ respectively at fixed noise. This includes adaptive procedures. It assumes one noisy position per reset.

![Measurement time and number of observations](../results/sweeps/return_timing.png)

For $d=1$ with $\varepsilon=1/16$ and noise standard deviation .05, distinguishing $\lambda=0$ from 1 with 90% accuracy in this two-letter design takes **93,340** independent endpoint labels and **3,099** midpoint labels. Those are calculated counts. An [independent simulation](return_timing_test.md) of the exact Gaussian sample means for continuous, uniform $\lambda$ gave extrapolation MSE .005430 and .005439 at those same respective counts. The estimated exponents at the two smallest perturbations were 6.0003 and 4.0002. For $d=2$ they were 10.0001 and 8.0002, and for $d=3$, 14.0001 and 12.0002. At a large perturbation the comparison can reverse. With $d=2$, $\varepsilon=1/2$ the two designs need seven and eleven labels.

The length qualification matters. Permit just one altered duration followed by nominal timing. For $L$ through a constant times $\log(1/\varepsilon)$ the [maximum endpoint sensitivity](timing_horizon.md) grows as $\varepsilon^{2d+1}\phi^L$. Access to an interior time adds a term of order $L\varepsilon^{2d}$. With enough steps an early angular difference can become easier to see than a change in the auxiliary coordinate. This argument requires precise starting angles and later commands.

[All label counts and extrapolation errors](../results/sweeps/return_timing/summary.csv) · [Exact and simulated calculations](../scripts/return_timing.py)

### From tiny signals to order-one separation

In the [high-precision test](timing_horizon_test.md) we shortened the first return and left every later one untouched. For the endpoint choose the first angle to place the reference coefficient at quadrature. For the inside measurement start both angles at zero. The test covers five perturbation sizes and three orders $d$. There were 508 designs evaluated at five coefficients each. The largest energy discrepancy was below $1.25\times10^{-164}$. On the two-letter checks and selected longer cases, analytical derivatives agreed with independent differences or integration.

Let $K$ be the first integer length at which $\varepsilon^{2d+1}\phi^K\ge1$. Across 194 endpoint designs with $L\le K-4$, the measured gap for coefficients 0 and 1 was .600 to .906 times the predicted scale. With $d=1$ and $\varepsilon=2^{-32}$, that gap was $1.98\times10^{-29}$ at two letters and .868 at $K=139$. At $d=3$ the corresponding values were $5.83\times10^{-68}$ and .770 at $K=323$. All 15 sampled endpoint designs at their respective $K$ had the same derivative sign throughout each five-point grid. Eight letters further on, **13 of 15** had at least one reversal. The derivative can grow while the two responses come close again.

A fixed unrecorded change of $2^{-53}$ radians in the initial angle shifted the reference signal by a median of .494 in absolute value at $K$, over those 15 cases. Scaling the perturbation down with the length, to $2^{-\lceil K\log_2\phi\rceil-8}$ radians, reduced that median to .00170. These are specific one-sided probes. A controlled change of starting angle that is recorded accurately is a different experiment.

![Endpoint gaps and signs around the predicted horizon](../results/sweeps/timing_horizon.png)

[All scales](../results/sweeps/timing_horizon/summary.csv) · [Angle settings](../results/sweeps/timing_horizon/angles.csv) · [Unrecorded shifts](../results/sweeps/timing_horizon/probes.csv)

## The same fitted weights support three incompatible clocks

The question for a trained network is whether the data select the correct source of a state-dependent rate. For two training letters the answer can be **impossible even with infinitely many noiseless examples**. In the [exchange task](exchange_pilot.md) the first letter changes the squared magnitude of one coordinate to $\sin^2 t$. If the second letter switches, that is exactly the held power the network needs. Otherwise it is one. Three controllers can therefore make identical predictions on the entire training domain.

* **State** reads that squared magnitude from the model's current complex state.
* **Power** estimates it by mixing three nonnegative values using a linear scan of the durations, omitting interference.
* **Local** reads only the preceding duration and whether the bit changed.

The motion uses a known rotational structure in all three cases. The learned part is a scalar or neural gain and two phase offsets. The controls change only the extra rate multiplier. Each rate network uses the same weights for all three continuations. Their two-step maps and gradients agree at every parameter value. We checked this on the fitted networks as well. The synthetic worlds differ only in which rate input drives the next rotation.

### Replication on the two laws

The [replication](exchange_replication.md) used the same 16 new draws, 65,536 histories per draw with independent noise of standard deviation .05, 13 models, three measurement designs and 256 held-out examples per condition. One plant has a rate linear in power, the other a saturating departure from it. Use a full first return in Nominal. In End shorten the first return by drawing its cosine from .08 to .16. In Mid keep the same duration changes and collect the second position halfway through that return. We paired the noise, commands and initial training seeds. The test below has **four** changes with cosines between .35 and .60. Results are mean terminal RMSE with the rate driven by the evolving complex state. Zero gives .5441 on the line and .5432 on the curved law.

| Method | Line nominal | Line end | Line middle | Curved nominal | Curved end | Curved middle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary SwiGLU | .9428 | .9337 | .8210 | .9421 | .9340 | .8205 |
| Ordinary GRU | .8337† | .8348† | .7214 | .8326† | .8341† | .7211 |
| Ordinary CfC | .9793† | .9763 | .8351 | .9785† | .9753 | .8350 |
| Ordinary affine | .9542 | .9417 | .8169 | .9537 | .9403 | .8163 |
| Ordinary liquid | .9395 | .9404 | .8499 | .9388 | .9401 | .8485 |
| Phase scan | .5631 | .5631 | .5631 | .5645 | .5645 | .5645 |
| Fixed zero gain | .1600 | .1600 | .1600 | .1356 | .1356 | .1356 |
| Learned scalar gain | .1600 | .1169 | .0787 | .1356 | .0924 | .0576 |
| SwiGLU gain | .1891 | .1319 | .0391 | .1738 | .1336 | .0582 |
| GRU gain | .1842 | .1166 | .0469 | .1666 | .1308 | .0625 |
| CfC gain | .1793 | .1143 | .0390 | .1637 | .1261 | .0578 |
| Affine gain | .1862 | .1071 | .0416 | .1712 | .1437 | .0621 |
| Liquid gain | .1975 | .1138 | .0400 | .1820 | .1412 | .0594 |
| Offline least squares | .1599 | .0244 | .0091 | .1356 | .0395 | .0329 |

† One ID miss at seed 18753 in each marked cell. All 624 fits on each law finished. The line experiment used four ML2 cards and the curved one used CPU, with exact checkpoint replay of 11,821,056 scalar predictions in each. The table compares continuations on CPU in double precision. The largest absolute prediction change from the saved original on the four-change test was below .000015, and at 16 nominal letters it reached .00229. Compare architectures within a law. The two laws share draws, and devices also differ.

![Same network with three rate choices](../results/sweeps/exchange.png)

**What replicated.** Of 182 comparisons with a common Holm correction, 86 passed the full rule. Using the matching rate input beat a competing input in **33 of 36** comparisons on the line and **23 of 36** on the curved law. On the linear state law, matching state beat each alternative on all six rate learners. Yet for the linear local law every one of the five neural rate models did better with local memory than with state feedback. The full two-letter training record is identical across these worlds. The extra information is in the choice of continuation.

**Layer comparisons.** Twelve of 29 passed on each law. Every neural gain learner at Mid beat its ordinary counterpart and the zero-gain motion model. The scalar gain beat the phase scan and the zero-gain model. None of the comparisons within the five neural layers, or between a learned neural gain and the learned scalar, passed. The pilot GRU lead failed to replicate. The evidence favors the structural information provided to all the rate models, with no reliable winner among the matched sublayers.

**Measurement comparisons.** Only three of 26 passed per law. For the learned scalar, End improved on Nominal, then Mid improved on End. The latter won 15 of 16 draws on each law, reducing error by .0382 and .0348. The paired intervals were positive and both adjusted probabilities were .0139. Of the five neural gains, Mid over End cleared the rule for SwiGLU alone on the line and liquid alone on the curved law. The promising average changes in the other models were less consistent across draws. The ordinary networks often improved with Mid and still lost to zero on the main test.

### An estimation control and an ambiguity floor

The [offline control](exchange_reference.md) fit the same linear equation with three parameters by least squares. It can revisit the training examples and has a known functional form. It gets no true parameters. We verified all 99 banks against the original trial identifiers including the three anchor banks. Under Mid the RMS error in the estimated gain was .0382 for the linear law and .0381 for the curved law. Yet extrapolation error at eight large changes was .0326 and .1306 respectively. Fitting the local slope accurately does not guarantee that the law continues linearly.

If the source of the rate is unknown even after giving the learner all the continuous parameters, the predictor must still choose a single answer across three indistinguishable training distributions. Under equal prior weights the best forecast is the centroid of their three test vectors. The worst-case optimum is the smallest enclosing ball center. With four large changes on the line, the square roots of the corresponding mean squared risks were **.0482 and .0500**. At eight changes they were .1808 and .1814. On two changes both were zero. These aggregate risks average the squared error before taking a root. The preceding table instead averages per-fit RMSE under a specified law.

A [one-switch identification result](exchange_identification.md) gives the cost of removing this ambiguity with longer calibration histories. Under its assumptions three letters already suffice. Repeating the same command amplifies interference in the hidden state faster than it changes the input-only power estimate. That difference lets testable training designs separate them.

[Line scores](../results/sweeps/exchange_replication_scores/scores.csv) · [Line tests](../results/sweeps/exchange_replication/contrasts.csv) · [Curved scores](../results/sweeps/exchange_soft_scores/scores.csv) · [Curved tests](../results/sweeps/exchange_soft/contrasts.csv) · [All offline estimates](../results/sweeps/exchange_reference/scores.csv)

## Three measurements at an identical physical state

Two short returns can leave exactly the same physical state as two full returns when the held complex coordinate equals $i$. The linear power scan remembers their different durations. A last-duration controller forgets them as soon as another command arrives. [Choose three different histories](exchange_identification.md) that end with the same state, then issue the same switch and take the same measurement. The differences isolate the two clocks. The absolute level then identifies the strength of extra state feedback. This construction needs four repeated letters plus the switch. Three letters already suffice if the histories can end at different states and have different lengths.

For the [numerical check](exchange_identification_test.md) the three coefficients are all unknown. With maximum repeated length $k$, $u=\min(1,k\varepsilon)$ and a midpoint measurement, the three signal scales are $u^2,\min(1,k\varepsilon^2),\varepsilon^2$. At an endpoint each loses another factor $u$ up to constants. The minimax sample counts for fixed small coefficient error scale like the inverse squares of the respective signals at fixed noise, even with adaptive designs of the specified form. This is a one-switch result. It does not bound the sensitivity of alternating commands in the preceding experiment.

![State, power and local coefficient precision versus length](../results/sweeps/exchange_identification.png)

In 436 designs the scaled three-column matrix had condition number from 9.59 to 192.12. The smallest normalized response derivative over the parameter cube exceeded .079. Direct simulation verified the identical states on short histories, with an independent matrix-power check up to $2^{50}$ repeated commands. These lengths use mathematical identities. There was no rollout of a quadrillion tokens.

The table gives **replicates per query** at $\varepsilon=1/256$ for a linearized coefficient standard error of .1. Each experiment uses three queries at that count. The count can be radically different for each coefficient. In a [paired simulation](../results/sweeps/exchange_identification/recovery.csv) the MSE for the coefficient used to size the experiment ranged from .00904 to .01119 across all 84 budgets. Each uses 8,192 random coefficient triples, with exact Gaussian sample means, noise SD .05 and a clipped inverse.

| Repeated letters | Sensor | State | Power scan | Local |
| ---: | --- | ---: | ---: | ---: |
| 4 | Mid | 8,636,301,388 | 1,727,355,162 | 6,908,788,091 |
| 16 | Mid | 32,979,582 | 105,551,410 | 6,752,198,588 |
| 256 | Mid | 9,605 | 139,075 | 5,856,040,315 |
| 256 | End | 132,017 | 1,911,590 | 80,491,633,641 |
| 65,536 | Mid | 7,844 | 3,557 | 5,856,040,315 |

At 256 repeated commands, Mid and 9,605 repetitions per query, the other two coefficient MSEs were .112 and 1.321. For the latter the clipped estimate can be worse than always estimating zero, whose prior risk is 1/3. Selecting **which** single coefficient is active can be cheaper. At the same length, if exactly one is .7 and the other two are zero, a nearest-mean rule with 6,084 replicates per query suffices for 90% accuracy by a union bound. That bound uses the specified distribution and templates.

[Geometry and testing bounds](../results/sweeps/exchange_identification/summary.csv) · [Numerical check](../scripts/exchange_identification.py)

## Changing only distant coincidences

The three-clock study used training histories too short for interference. Can we make state feedback measurable by changing only a long-range property of the training **inputs**? In the [pulse study](interference_pilot.md) six commands repeat, exactly two of the six are shortened by the same amount, and a seventh command switches. Take groups of four histories with identical starting angles, bit and pulse size. A pulse pair is denoted by its indices.

* In Blind use $(1,6),(2,5)$ twice each. The effects cancel and the extra state coefficient cannot change **any** label.
* In Cross use these two pairs and $(1,5),(2,6)$ once each. The latter two reinforce. The terminal measurements now identify all three coefficients.
* In Random use uniformly chosen distinct pulse locations.

Within each group Blind and Cross have the same histogram of input windows of length at most three at **every** offset. Their sorted durations match on every example. With $k$ even repeats, the construction matches through length $k-3$. [This is optimal](interference.md) for distinct paired-location distributions conditional on the other inputs. Matching through $k-2$ would already determine the full distribution. The labels can change. That is the source of the information.

In a 60-fit pilot on one system, all 2,196,480 values replayed exactly. The three-parameter estimator scored .4280 under Blind, .0141 on Cross and .0396 on Random for eight arbitrary commands. Under Cross the neural rates scored .0255 to .0448, while using just their two timing-based variables gave .3282 to .3332. Those controls had far higher ID error on the small component due to the unknown rate. For sharper comparisons, we also tested [three controls that preserve every calibration prediction](interference_passes.md). They keep the trained network's weights and change the use of its outputs after a switch.

[All 60 fits](../results/sweeps/interference_pilot_scores/scores.csv) · [All 1,932 continuations](../results/sweeps/interference_pilot_depth/scores.csv)

## When changing just one measurement hides a sign

All the preceding pulse calibrations record the middle of the final return. If that read moves to the endpoint, [a new ambiguity appears](pulse_symmetry.md). For a local coefficient of zero, the triples $(-s/2,s,0)$ and $(s/2,-s,0)$ give identical histories for **every** placement of two equal pulses. Reinforcing pairs keep the same return rate. Opposing pairs change it symmetrically about the maximum of the sensor. This happens even if the regressors for the rate have full rank.

Three options can recover the missing information. Shorten one pulse more than the other. Take some readings earlier. Or use an additional local term whose magnitude is bounded below by a known positive number. The proof quantifies these resources together and includes adaptive designs. For example, with equal pulses and the local coefficient fixed at .25, a fraction $\varepsilon^4$ of midpoint observations already changes the information per sample by a constant factor in the specified binary experiment. At $\varepsilon=1/256$ the factor was 1.811.

![Binary cost and prediction risk with two pulses](../results/sweeps/pulse_symmetry.png)

In the [exact binary tests](pulse_symmetry_test.md), noise SD .05 and $s=1/2$, at $\varepsilon=1/16$ the midpoint needed 880 labels for 90% accuracy, the endpoint after halving one angular deficit needed 337,656, and the endpoint with a .25 local coefficient needed 46,710,857. These costs are for specified pairs of hypotheses and inputs. The growth exponents over the smallest two perturbations were 4, 6 and 8. Allowing a mismatch of only $\varepsilon^3$ with no local effect gave exponent 10. This last exponent uses the full allowed mismatch scale with one deficit reduced by half that amount.

We also estimated all three coefficients from Gaussian sufficient statistics, with 16 blocks, 256 parameter draws per block and two coupled signs per draw. At $\varepsilon=1/16$ with the largest label scale the extrapolation MSE was .00000358 at the midpoint and .00000282 for the unequal-pulse endpoint. The latter used about 341 times as many labels. With the sign hidden the best possible paired prediction MSE, even given the two possible targets, was .0104. Picking the positive branch cost .0208. Over all 75 settings the archive contains 614,400 fits, with observation counts simulated by noisy means.

[Calculated label requirements](../results/sweeps/pulse_symmetry/binary.csv) · [Early measurement fractions](../results/sweeps/pulse_symmetry/fractions.csv) · [Recovery errors](../results/sweeps/pulse_symmetry/recovery.csv)

## When fixed-depth iteration fails, can two different scans succeed?

Start with the three-coordinate flow and a known state coefficient $\lambda$. Shorten only the first return. Use $n$ alternating letters, with $n\equiv1$ modulo six, starting angles zero and $\pi/4$ and the first return cosine $e=\phi^{-n/3}$. At this length the tiny timing error can change the terminal position by order one. The ordinary iteration uses the previous scan's knowledge of the complex coordinate held through the current command. Each new pass solves a linear system, holding the resulting trajectory for the next pass. The [derivation](scan_cutoff.md) predicts how many such passes are needed.

For this algorithm the fraction of the final phase change recovered in $p$ passes approaches a normal CDF centered at $n/\sqrt5$ with standard deviation $\sqrt{4n/(5\sqrt5)}$. At fixed pass count the limiting answer is zero, while the true signal tends to
$$
 -\sin\!\left(\frac{\pi(\lambda+1/2)}{2\sqrt5(1-\phi^{-6})}\right).
$$
A second algorithm predicts the nominal phases by a two-dimensional affine scan, then propagates the leading phase correction by **one more** affine scan. It has absolute error $O(e^2+e^4\phi^n)$ even on arbitrary words with the same first-change restriction. At the tested scale this goes to zero. The periodic readout and the use of the specific equations are essential qualifications.

![Number of passes to recover the angular change](../results/sweeps/scan_cutoff.png)

We measured [every pass count](scan_cutoff_test.md) through the exactness guarantee at nine lengths for $\lambda=0,.5,1$. The 27 reference endpoints agreed with direct arbitrary precision rotations to within $3.14\times10^{-17}$. In the table, depth means the first pass after which absolute prediction error remains below .01. The final column compares the whole normalized phase curve to the normal CDF. The coefficient is .5.

| Length | First return cosine | Depth | Error at 2 ordinary passes | Error at 2 corrected passes | Max CDF error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 13 | .1243 | 10 | .556 | .101 | .0946 |
| 25 | .01813 | 18 | .661 | .0155 | .0814 |
| 49 | .000386 | 31 | .677 | .000322 | .0629 |
| 97 | $1.75\times10^{-7}$ | 56 | .677 | $1.46\times10^{-7}$ | .0444 |
| 193 | $3.59\times10^{-14}$ | 104 | .677 | $2.99\times10^{-14}$ | .0317 |
| 385 | $1.51\times10^{-27}$ | 197 | .677 | below $10^{-16}$ | .0225 |
| 769 | $2.69\times10^{-54}$ | 379 | .677 | below $10^{-16}$ | .0159 |
| 1,537 | $8.49\times10^{-108}$ | 737 | .677 | below $10^{-16}$ | .0112 |
| 3,073 | $8.45\times10^{-215}$ | 1,444 | .677 | below $10^{-16}$ | .00795 |

At the longest word the predicted transition midpoint was 1,374.29 passes. The measured crossing was 1,374 on all three systems. The exact finite-path calculation differed from the normalized phase by at most .000043 already at 49 letters on the middle system. This calculation distinguishes the cost of approximating the physics from that of using a normal approximation for the path counts.

**Precision limit.** The arithmetic tracks the small difference from the nominal input directly. Storing the raw first return time in ordinary floating point would erase the perturbation in the longer examples. We used extended precision in stable coordinates and an independent high-precision complex implementation. There is no runtime comparison here. The number of affine scans, the precision of the inputs and the number of sequential time steps are different quantities.

[27 summaries](../results/sweeps/scan_cutoff/summary.csv) · [18,423 depths](../results/sweeps/scan_cutoff/curve.csv) · [Simulation](../scripts/scan_cutoff.py)


## Changing every duration

[The new construction](phase_correct.md) allows all pulse lengths to change and uses a different triple of rate coefficients at every step. A width-five scan computes the nominal phases and command-driven powers. A second, width-sixteen scan propagates corrections to the powers, complex auxiliary amplitude and two phases. A cosine and a bounded amplitude turn those into position. The endpoint error is at most $O((n+1)^6e^4\phi^n)$ for $n=O(\log(1/e))$, with all return cosines between zero and $e$. This compares with the nonlinear calculation at the **same** coefficients.

![Forecast and gradient errors under a different rate at every step](../results/sweeps/phase_variable.png)

In a [test with 16 independent blocks](phase_variable.md) we supplied independent bounded coefficients, uniformly random angles and fair bits. At length eight, the last two halvings of $e$ gave cubic forecast error .000000484, .0000000296 and .00000000183. The last ratio gives order 4.016. The gradient with respect to all supplied coefficients also gave order 4.016. Quadratic phase and the ordinary two direction passes gave forecast orders 3.009 and 2.004 respectively. The observed derivative result is empirical.

On a longer test at $e=\phi^{-n/3}$ we used exactly representable nominal phases and 84-digit references. The length-61 alternating test has $e$ about .0000563. The corrected phase differs from nominal by more than 1,800 radians at the median in absolute value. Terminal RMS errors were as follows.

| 61 commands | Nominal | 2 direction passes | Quadratic | Cubic with zero rate coefficients | Cubic with supplied coefficients |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alternating | .84038 | .84038 | .32172 | .22397 | .000374 |
| Random bits | .85169 | .85169 | .01014 | .00492 | .00000276 |

This is an asymptotic result with visible failures at practical scales. At length 25 the median absolute error on the alternating bank was .00937 but RMSE was .210. Nine of 256 errors exceeded .5. In all nine the auxiliary magnitude rose above 1.1 in the nonlinear trajectory. The expansion assumes it stays small. At length 31 the perturbations are smaller and no error exceeded .5. Each length has its own examples. The depth count excludes generation of coefficients and the initialization of the direction passes. The larger matrices and trigonometric operations have a cost.

[132 conditions](../results/sweeps/phase_variable/summary.csv) · [2,112 blocks](../results/sweeps/phase_variable/blocks.csv) · [PyTorch scans](../phasecorrect/__init__.py)

## Replication of the pulse experiment

The [three studies](interference_replication.md) used the same 16 draws of parameters and training data across three laws. Each law had 20 architectures and two designs, giving **1,920 fits**, all successful on the first attempt. The Mix fits used the four ML2 cards. Scan and Soft ran on CPU. All 70,287,360 predictions matched on checkpoint replay. We compare architectures on the same device within each law. The principal test uses eight random bits, arbitrary starting angles, and **every** return shorter than any training return.

![Effect of matching short windows and different continuations of the same learned rule](../results/sweeps/interference.png)

**Identical input windows can hide an entire direction.** In Blind, all 240 neural pairs with and without the state coefficient gave exactly the same training traces and weight hashes. None did in Cross. Each design has the same distribution of inputs in each window of length three. Matching short windows did not protect against a change in the joint law of distant pulses. The RMS two-sign ambiguity floor conditional on a Blind bank was .24894 for Mix and .24091 for Soft, aggregated in mean square over the draws. For Scan it was zero.

| Law | Shared Blind | Shared Cross | Paired difference and marginal 95% interval | Cross wins | Adjusted p | Cross without state term |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Mix | .39545 | .03171 | .36374 [.34576, .38172] | 16 | .00797 | .35159 |
| Scan | .01769 | .02810 | −.01041 [−.01991, −.00091] | 4 | 1.000 | .01845 |
| Soft | .37131 | .09364 | .27767 [.25627, .29906] | 16 | .00797 | .32124 |

Shared estimates three constants. Mix contains all three terms, Scan removes the state term, and Soft changes each term to a saturating function. All the learners assume linear dependence on the three features. In Scan, fitting an unnecessary direction increases average error here. The difference fails the multiple comparison rule. The structured neural controllers have an additional problem on Blind. A randomly initialized, unidentifiable coefficient can remain active at deployment. Even on Scan the liquid controller fell from .32890 to .05729 with Cross. Its masked counterpart already achieved .04686 on Blind.

**How much comes from the choice of network?** With the complete head under Cross, neural errors on Mix ranged from .05661 to .06385. Liquid had .05722 against .05661 for SwiGLU and .06385 for GRU. Liquid minus SwiGLU was .00061, with marginal interval [−.00246, .00368]. None of the 54 prespecified comparisons between neural layers passed across all three heads and laws. No neural controller passed against the three-scalar model. The shared equations give an enormous advantage over the ordinary direct predictors. Every direct predictor missed the stricter test of ID fit to the correction itself.

**Changing the deployment rule with exactly the same fit** separates two forms of feedback. Every continuation below agrees throughout the one-switch calibration domain. Signed uses a signed sum to estimate the extra rate. Cache uses a preceding pass for the power alone, retaining sequential nonlinear motion. The direction passes use the preceding pass for the full motion coefficient. See the [proof and initialization](interference_passes.md).

| Shared, Cross | Signed | Cache 2 | Cache 4 | Direction 2 | Direction 4 | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mix | .33664 | .19304 | .03421 | .48802 | .11968 | .03171 |
| Scan | .02320 | .02823 | .02810 | .51031 | .11731 | .02810 |
| Soft | .30125 | .20099 | .09335 | .49333 | .15066 | .09364 |

On Mix, full feedback beat two cached passes by .16133 [.14147, .18118] and four direction passes by .08796 [.06417, .11176]. It gained only .00250 over four cached passes. Every one of the 36 comparisons against two and four direction passes passed, including on Scan, where **extra** rate feedback is unnecessary. The direction comparison also changes the underlying calculation of motion. All 18 comparisons against four cached passes failed. On the 16-step Mix test, full feedback error itself rose to .26576. Four direction passes gave .6220, eight .3350 and twelve .2658. Accuracy on the original law limits the value of additional iterations.

| Comparison | Passing on Mix | Scan | Soft | Passing across laws | Both sides also fit the ID correction on all seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training design | 7 | 5 | 7 | 19 / 60 | 13 |
| Model | 14 | 8 | 14 | 36 / 111 | 0 |
| Same weights, different continuation | 24 | 12 | 19 | 55 / 90 | 55 |
| Total | 45 | 25 | 40 | 110 / 261 | 68 |

The 261 comparisons form a single Holm family. All passed the ordinary full-trajectory ID gate. For the stricter flag the terminal ID error must be less than half the effect of the correction at zero coefficients. On Mix and Soft the shared estimator without the first coefficient passed that requirement only once apiece under Cross. Distinguishing what a model learned during calibration from how it continued after calibration changes the interpretation of every positive model result.

[Mix](../results/sweeps/interference_replication/contrasts.csv) · [Scan](../results/sweeps/interference_scan/contrasts.csv) · [Soft](../results/sweeps/interference_soft/contrasts.csv) · [All paired differences](../scripts/interference_contrasts.py) · [Training traces compared by digest](../results/sweeps/interference_replication/fingerprints.csv)


## How far the fitted phase model transfers

The [separate comparison](phase_fitted.md) recovered all 1,920 trial IDs and the three constant estimates in each of the 96 Shared fits. We also fit by ordinary nonlinear least squares from the same noisy training labels and gave a reference calculation the real coefficients. Every calculation retains a linear multiplier. On Soft, even the latter has the wrong functional form.

![Forecast error when the perturbation or duration changes](../results/sweeps/phase_fitted.png)

The new examples use 256 paired random histories and all return cosines uniform on $[e/2,e]$. At the designated comparison of 16 commands with $e=.04$, the cubic phase approach cuts Mix error by a factor of ten relative to two direction passes. Two power passes do better, though each requires nonlinear sequential motion. Much of the remaining cubic error comes from approximating the forward solution. Even with exact coefficients the cubic forecast error is .03495.

| Law, Cross with Shared | Full | Two power passes | Two direction passes | Quadratic | Cubic zero coefficients | Cubic | Full with least squares |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mix | .00254 | .02664 | .35107 | .07547 | .08436 | .03517 | .00188 |
| Scan | .00401 | .00410 | .36468 | .10843 | .06865 | .06601 | .00222 |
| Soft | .00652 | .02505 | .35066 | .07389 | .08268 | .03372 | .00606 |

The result reverses at large changes or longer waits. At 32 commands, $e=.04$ on Mix, cubic RMSE .8056 exceeded the error of predicting zero (.683). The original large16 test gave .5614 vs zero .478. The full model had .2658. Fitting by least squares improved this to .1761 and halved the three parameter RMS errors on Mix. On Soft the same change worsened large16 from .4201 to .4285. On Blind the state coefficient is unidentifiable. A cubic approximation (.0881) can even improve over the full model (.1182) on the new Mix test because it changes an already incorrect function. This distinguishes approximation to a fitted system from error against the test labels.

[Coefficient estimates](../results/sweeps/phase_fitted/fits.csv) · [74,592 results including discrepancies](../results/sweeps/phase_fitted/scores.csv)

## Learning to retrieve and predict a second pulse

[This replication](routing_replication.md) tested 20 models, seven laws and 16 new training seeds on the earlier four-key memory task. All 2,240 jobs completed. One SwiGLU fit resumed after interruption and 2,098 passed ID. All 107,520,000 replay values matched. Out of 154 prespecified comparisons, 108 qualified on every pair and **46 passed**. The primary endpoint is mean per-fit terminal RMSE after a second pulse and a free wait of 32–64. The two new systems are Log and Turn, the latter with a non-monotone frequency.

![Retrieval and motion on seven simulated systems](../results/sweeps/routing.png)

| Motion with projected attention | Iso | Spin | Soft | Duff | Wave | Log | Turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer with rotation feedback | .491 | .516 | .512 | .449 | .521 | .585 | .513 |
| One plane with affine speed | .002 | .005 | .731 | .683 | .646 | .726 | .703 |
| Basis, input only | .016 | .620 | .663 | .648 | .716 | .766 | .547 |
| Basis, two passes | .010 | .714 | .687 | .613 | .784 | .836 | .523 |
| Basis, feedback | .011 | .070 | .087 | .645 | .073 | .072 | .090 |
| Learned warp | .202 | .700 | .565 | .193 | .773 | .645 | .689 |

All Transformer rotation variants retrieved the exact command at every training pulse on all 336 fits. Feedback did not pass any of its 35 Transformer comparisons, of which 16 qualified. Even with the same perfect read the three rotation variants finished close to each other. The specialized cells know the displacement center and read out position directly. Their results identify a narrower mechanism.

**Holding the basis and read type fixed**, the state-dependent frequency improved over two passes on five of seven laws. Both new laws had 16 wins each against **both** input-only and two-pass computations. The paired advantages of feedback over two passes were .76448 [.75759, .77137] on Log and .43288 [.42192, .44385] on Turn with adjusted probability .00470 each. The projected basis and two-pass basis selected the correct four keys in all 112 fits each. In 108 and 110 fits respectively the read was exactly one-hot. The input-only basis had only 20 exact reads, and no ID passes for Spin, Soft or Wave. The quartic spring is a clear exception to the circular model. The learned warp had error .19255 against .64475 for the projected basis.

Sharp softmax gave lower mean basis errors on the new systems than projected attention. These differences were opposite to the prespecified direction and all 16 signs went the other way on each law. The raw mean errors on Log were .03637 and .07153 respectively, and on Turn .05569 and .09037. Sharp uses four times the initial logit scale of the ordinary softmax and a larger initial derivative. The experiment does not attribute the reversal to sparsity alone.

[All 154 tests](../results/sweeps/routing_replication/contrasts.csv) · [2,464 paired rows](../results/sweeps/routing_replication/contrast_seeds.csv) · [All 2,240 read checks](../results/sweeps/recall_scores/scores.csv)

### Why hardening attention after training can hurt

All 560 soft and sharp fits chose the correct winner for every query. Hard selection and an oracle therefore produced identical forecasts. For both basis variants on Log and Turn, forcing the winner after fitting **raised error on every seed**. A [follow-up intervention](read_scale.md) measured the effect of the selected value and the effect of all other values separately. Let $F$ be the motion model, $h$ the stream of correct hard commands, $m$ the selected attention weight at each pulse, $b$ the sum from the other keys and $a$ the average of the four learned row maxima. With a circular oscillator of learned frequency $\omega(P)$, $F(ah)/a$ is exactly a hard read with modified frequency $\omega(a^2 P)$. A sub-percent change in scale can alter a long forecast.

| Mean terminal RMSE across the 32 Log and Turn fits | Soft basis | Sharp basis |
| --- | ---: | ---: |
| Original $F(mh+b)$ | .12709 | .04603 |
| Hard $F(h)$ | .36550 | .07127 |
| Keep attenuation alone $F(mh)$ | .10397 | .04448 |
| Keep distractors alone $F(h+b)$ | .27976 | .06601 |
| Common scale from weights $F(ah)/a$ | .10388 | .04422 |
| Estimate scale with 512 training histories | .08636 | .04323 |

Preserving mean weight corrected most of the increase without any further labels. It beat the original model in 26 and 21 of 32 runs. Fitting one common scale on training data beat the original in 32 and 24. At waits of 128–256, soft basis errors were .4683 original, .7690 hard, .3895 using the weights and .3231 using the training labels. The mechanism has limits. For Duff the scalar fit made error worse on every basis run of either temperature. Even on the new laws it did not improve mean soft basis error with a repeated query over simply using the mean weight. These are post hoc checks. Original binary32 outputs reproduced exactly. On the main test the largest individual change in rerunning the original or hard forward calculation at higher precision was .000129.

[All 560 interventions](../results/sweeps/read_scale/scores.csv) · [Calculation](../scripts/read_scale.py)

## Moving the forecast boundary by one round

The ordinary iteration takes the spectator coordinate from the preceding round and then makes a fresh pass over the input using unitary matrices. It is accurate first on short prefixes. Errors in the spectator's phase can propagate slowly between passes. [Phase repair](phase_repair.md) adds a second scan in each round. It redistributes the missing angle through all subsequent steps in the **same** round. The physical trajectory retains its total energy. The common initialization has a separate scan. This is a particular algorithm for the rotation problem with known transition structure.

Let $e$ bound the cosine of each commanded return duration. For fixed $r\ge1$, the largest absolute endpoint error of the repaired algorithm on length $n$ has order
$$
 \min(1,e^{r+2}\phi^n),\qquad \phi=(1+\sqrt5)/2 .
$$
The upper bound allows a different bounded coefficient triple at every step. The lower bound uses a single triple $(1/2,0,0)$ throughout. The error is measured against the exact nonlinear motion **with the same coefficients**. In the one-short-pulse case the upper bound gains one more power of $e$. The lower bound needs only two short pulses.

![Tuned pairs of short commands near the forecast boundary](../results/sweeps/repair_boundary.png)

The [numerical test](phase_repair_test.md) chose the pulse and initial angle separately for each depth and length to target the maximum sensor error of two. This is a worst-case test with high-precision inputs. The 32 settings included depths 1–8, with four additional higher-precision repeats. At 146 commands the smallest targeted error was 1.9964 and the largest after one extra round was .005235. At 578 they were 2.0000 and $4.71\times10^{-21}$. The largest phase discrepancy from the signed formula fell from .08465 to $2.53\times10^{-10}$ radians. Ordinary iteration at the same scan count gave highly variable errors between .126 and 1.936 at the longest length. A case selected for failure of one solver can be easier for another.

The 578-command settings used common pulse cosines from $9.29\times10^{-41}$ to $6.19\times10^{-13}$, with first angles between $-6.93\times10^{-121}$ and $8.33\times10^{-121}$ radians. The other angle was $\pi/8$. Rounding the durations and angles to normal training precision changes this experiment. The [input table](../results/sweeps/repair_boundary/summary.csv) gives the full decimal values. The [coefficient table](../results/sweeps/repair_boundary/constants.csv) compares direct summation to a periodic solution.

[All 636 measurements](../results/sweeps/repair_boundary/curve.csv) · [Balanced PyTorch scans](../phasecorrect/iterate.py) · [Arbitrary-precision implementation](../scripts/repair_boundary.py)

## Matched scans on 96 fitted controllers

The [comparison](repair_fitted.md) uses the same inputs and Shared estimates from both designs, three laws and 16 training seeds. No labels were used to tune the scans. Two reference methods use the exact physical Jacobian at the current iterate. The normalized Newton step projects to total squared norm two. The combined method spends the first two scans on a single repaired round and uses normalized Newton thereafter.

![Forecast error as the number of parallel scans increases](../results/sweeps/repair_fitted.png)

The table gives **mean of per-fit RMSE** on Mix trained on Cross after eight scans, each entry showing error against the true test labels followed by discrepancy from full fitted inference. The cosine range in the first two columns is .02 to .04 at every command. Each scan can have very different cost.

| Update | 16 commands | 32 commands | Original large16 |
| --- | ---: | ---: | ---: |
| Direction | .02857 / .02836 | .9760 / .9750 | .3350 / .2544 |
| Phase repair | .01748 / .01605 | .5085 / .1281 | .5215 / .4914 |
| Newton, original cutoff | .00903 / .00755 | .6639 / .6652 | .4333 / .4240 |
| Newton, continue while finite | .00254 / < $10^{-12}$ | .6045 / .5849 | .3397 / .2656 |
| Normalized Newton | .00254 / < $10^{-12}$ | .5182 / .3894 | .2704 / .0483 |
| Repair then normalized Newton | .00254 / < $10^{-12}$ | .4862 / .1119 | .2821 / .1131 |
| Full fitted feedback | .00254 / 0 | .4962 / 0 | .2658 / 0 |
| Zero prediction | .6998 | .6828 | .4782 |

At 16 commands normalized Newton reached $2.42\times10^{-14}$ mean discrepancy in six scans. In the longer test the combined method tracked the fitted motion most closely among the compared parallel methods. Improving the prediction over the exact fitted controller here reflects interaction with fitting error. In the large-change test even predicting zero beat phase repair. In the smallest 32-command test ($e=.005$) normalized Newton reached $1.58\times10^{-11}$ mean discrepancy against .000675 for repair. The asymptotic result by itself gives no ranking across systems or finite regimes.

### How much did the stopping rule matter?

All norm-preserving methods stayed finite without clipping. The original Newton comparison flagged prefixes once a state norm crossed $10^6$ or became nonfinite, retaining that failure through later depths. It used a zero forecast on failed prefixes and otherwise clipped to the physical range. The [sensitivity study](retry_newton.md) checked every originally accepted value exactly against the stored output. Continuing while finite rescued some paths. It also made early forecasts worse on the two more difficult examples in the figure. Very large intermediate phases can have large floating-point errors.

* At 32 commands on Mix with Cross and $e=.04$, 3,837 of 4,096 paths had triggered the original cutoff by scan eight. Of these, 2,700 encountered a nonfinite state, norm or output when continued, 922 reached a sensor value within .01 of the fitted motion, and 215 stayed finite without reaching that accuracy at scan eight. Of the 922, 920 also returned to within .01 of the correct norm.
* Across all 909,312 evaluated sequence prefixes, 200,790 were flagged by the original rule at scan eight. With the higher limit of $10^{30}$, 44,040 recovered to within .01 by the final scan. Continuing while finite gave 60,516 such recoveries. Another 16 had briefly reached that threshold and subsequently left it. There were still 96,714 nonfinite failures. Prefixes and controls overlap, so these are counts of calculations.
* The direction, repair and Newton results share the inputs, nominal initialization and estimates. This comparison measures a computation and its failure modes. It does not establish speed or out-of-distribution superiority over a trained Transformer.

[120,768 original scores](../results/sweeps/repair_fitted/scores.csv) · [85,248 stopping-rule scores](../results/sweeps/retry_newton/scores.csv)

## Which coordinates should Newton update?

[Three short commands](cartesian.md) can return all three magnitudes exactly to their initial values while leaving a phase offset $\delta$. The subsequent alternating dynamics reduce exactly to multiplication on two unit circles. In angle coordinates the change is an affine scan. In Cartesian coordinates the small-error exponent in $t=\delta\phi^m$ after $r$ Newton rounds is $2^r$. Projecting each complex entry onto **its own circle** after each update raises the exponent to $3^r$. The proof also gives bounds uniform in the number of rounds with $m\ge 2r+1$. These statements concern the reduced system with its boundary state given.

![Two projection choices in a known reduced system and the full physical computation](../results/sweeps/cartesian.png)

The [reduced test](cartesian_test.md) had 720 results. At depth 10 the exponents estimated between $t=2^{-12}$ and $2^{-16}$ were 1,024 and 59,049. All estimated powers across the six lengths and ten depths agreed to relative error below $2\times10^{-9}$. Estimating the *coefficient* is harder. For the projected solver the largest absolute discrepancy in its predicted base-10 logarithm at the smallest $t$ was 132.44 at length 24, .00127 at 48 and below $2.81\times10^{-11}$ at 96. The computation with residuals uses known exact trajectories for diagnostics. A direct affine implementation at 750 digits gave 32 independent comparisons, with maximum relative difference below $3.26\times10^{-107}$.

A separate check kept the full state and the original initialization. Its energy normalization uses a single sphere. At $m=192$ and $t=8$, outside the small-error theorem, Newton reached a complex product discrepancy of $8.29\times10^8$ and a coordinate magnitude over $3.44\times10^7$ on scan three. By scan six its discrepancy was .00002625. The normalized variant reached $9.3\times10^{-38}$ by then. A single repaired round already gave $3.6\times10^{-38}$ after two scans on this particular closed loop. Ordinary direction iteration was still near two. All 336 full comparisons finished with the test's $10^{30}$ limit.

[Reduced calculation](../results/sweeps/cartesian/reduced.csv) · [Full physical dynamics](../results/sweeps/cartesian/full.csv)

## When to spend on labels and when to add a round

The [joint calculation](phase_tradeoff.md) separates three limits on prediction in the mixed rotation system. Use $N$ balanced noisy midpoint labels after a single switch in training. Let the two training pulses have return cosine $\eta$, observation noise have standard deviation $\sigma$, test cosines be at most $e$ and initial angle uncertainties at most $\rho$ radians. Define
$$
 a=\min(1,\sigma/(\eta^2\sqrt{N}))\ \text{on Cross},\qquad a=1\ \text{on Blind}.
$$
For logarithmic test lengths $n=O(\log(1/e))$, the minimax root mean squared endpoint error of **any training estimator followed by $r$ phase repairs** is of order
$$
 \min(1,\phi^n(\rho+e^3 a+e^{r+2})).
$$
Unrestricted predictors can remove the last term. Each repaired controller uses a single common triple. The lower bound allows that triple to be intentionally biased to improve long forecasts. A distribution of tests chosen before fitting still forces the error. The first term comes from the initial angle, the second from the information in the calibration histories, and the third from finite parallel depth. For this family, changing the training distribution can therefore determine whether paying for more labels is useful at all.

[The sensitivity check](phase_tradeoff_test.md) perturbed each coefficient twice on four probes at six lengths and two pulse sizes. It used the same starting angles at both coefficients, chosen to make the anchor's response zero. The maximum discrepancy after scaling the lifted phase change by the perturbation, the cube of pulse size and the tail amplification was 22.29 at 18 commands in the larger perturbation regime. At 210 commands it was $1.03\times10^{-6}$ even though the largest unwrapped change reached $6.38\times10^{21}$ radians. The scaled derivative discrepancy fell from 34.69 to $4.12\times10^{-6}$. On the smaller pulses the errors at length 210 were below $3.15\times10^{-14}$ and $1.26\times10^{-13}$. These expansions describe a limit. Outside the small-perturbation region the lifted phase can jump at the argument branch cut while the sensor stays continuous. A [separate regression case](../tests/test_phase_sensitivity.py) demonstrates this on a larger pulse at length 24.

![Calibration error crosses a depth floor as the sample size grows](../results/sweeps/phase_tradeoff.png)

For the noisy test set $\phi^n e^3=1/4$, $\rho=0$, $\eta=1/8$ and $\sigma=\eta^2$. In each of 16 random seeds generate 16 independent sets of Gaussian **group means** with the distribution induced by the listed sample sizes. This is an exact sufficient statistic for the particular estimator. No enormous raw training set was generated. A clipped gain inverse followed by least squares supplies the coefficients, with unobserved $H$ set to zero. The test bank is small and deliberately sensitive. It contains 24 fixed inputs at each length, including six pulse sizes for each of the four probes. The scores pool draws and inputs before taking the square root.

| Equivalent label count, 36 commands | Sequential, Blind | Sequential, Cross | 1 round, Cross | 2 rounds, Cross | 3 rounds, Cross | 4 rounds, Cross |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $2^{12}$ | .0769 | .00323 | .0530 | .00323 | .00323 | .00323 |
| $2^{28}$ | .0770 | $1.26\times10^{-5}$ | .0529 | $9.54\times10^{-5}$ | $1.27\times10^{-5}$ | $1.26\times10^{-5}$ |
| $2^{44}$ | .0770 | $4.93\times10^{-8}$ | .0529 | $9.45\times10^{-5}$ | $9.65\times10^{-7}$ | $4.93\times10^{-8}$ |
| $2^{60}$ | .0770 | $1.93\times10^{-10}$ | .0529 | $9.45\times10^{-5}$ | $9.63\times10^{-7}$ | $5.89\times10^{-10}$ |

The [finite panel derivation](phase_tradeoff.md#the-constants-on-the-finite-test-bank) predicts a noise contribution $.19724/\sqrt N$ and a depth contribution $D_r e^{r-1}$ for $r\ge2$. At 36 commands these are equal at predicted $\log_2 N$ of 22.16, 35.31 and 57.79 for two through four rounds. On the grid spaced by four, RMSE first came within a factor $\sqrt2$ of the true-coefficient error at 24, 36 and 60. This is a post hoc comparison after the original data. In particular at 18 commands the prediction for round four was 32.8 and the measurement was 28. The large-noise limit also fails at the smallest budget because the estimator clips noisier inputs.

The [extension](phase_constants_test.md) recomputed all original oracle outputs at higher precision. The largest change was $3.59\times10^{-12}$. It also tested five new lengths. The fourth-round coefficient relative to the prediction was 5.686 at length 18, 1.413 at 36, 1.023 at 54, and 1.00049 at 78. The slope in $e$ between consecutive lengths approached the predicted three, from 3.397 at 36 to 3.006 at 78 and 3.0001 at 114. At 156 commands the largest relative coefficient error over all four depths was $1.81\times10^{-9}$. The precision and small timing changes are essential to this test. No test here uses a learned neural layer or justifies attributing its performance to these asymptotic formulas.

[288 sensitivities](../results/sweeps/phase_sensitivity/scores.csv) · [10,220 scores](../results/sweeps/phase_tradeoff/scores.csv) · [Original inputs](../results/sweeps/phase_tradeoff/inputs.csv) · [128 precision checks](../results/sweeps/phase_tradeoff/checks.csv) · [Oracle limits](../results/sweeps/phase_constants/oracle.csv) · [All noise estimates](../results/sweeps/phase_constants/inversion.csv)

## Changing the system and the duration together

An operator often needs to use the history to infer *which system* a command addresses. In the [pilot](settings_pilot.md) and [replication](conditional_replication.md) every sequence starts with four noisy calibration readings in random key order. The query selects one through an unknown permutation. The hidden setting controls the angular velocity of a displaced oscillator. No sensor after calibration provides the current position. We fit only on short durations and narrow ranges of settings. The main test, Joint, asks for terminal position after two displacements, substantial extrapolation in the setting and a free wait of 16 to 32 time units. Different evaluation histories are drawn at every replication seed.

**Five failed probes from the pilot remain in the ledger.** All 80 networks finished 768 training steps. Five failed the batch-reversal check, all in a Gaussian basis calculation. The other 75 passed ID and all 2,175,360 saved predictions replayed exactly. Replaying the five failed probes reproduced the original errors. With those same weights the maximum difference between orders across 53 split checks was $2.87\times10^{-5}$ in binary32 and $2.44\times10^{-14}$ in binary64. Summing the 17 basis terms separately per coefficient gave zero difference in binary32 across all 53 checks. The [intervention table](../results/sweeps/settings_reduction/scores.csv) also shows up to $2.10\times10^{-5}$ change in individual predictions. We changed that reduction, keeping the evaluator, precision and tolerances fixed for the 16 fresh seeds.

### How much uncertainty comes from the reading?

The [known-law calculation](conditional_checks.md) gives the correct key and all parameters to a reference model. It integrates over the conditional distribution of the setting given the sensor value, using a uniform prior on the two test intervals. It treats the displayed reading as real and ignores rounding at sensor resolution. These are pooled root mean squares across 3,072 cases per system.

| Joint bank | Zero | Substitute noisy measurement | Conditional mean, realized | Conditional SD, pooled | Conditional SD on Far |
| --- | ---: | ---: | ---: | ---: | ---: |
| Level | .5272 | .0278 | .0271 | .0273 | .1032 |
| Slope | .5377 | .0586 | .0571 | .0608 | .2147 |
| Tilt | .5809 | .0329 | .0318 | .0323 | .1232 |
| Blind and Open | .6245 | .0651 | .0644 | .0689 | .2218 |
| Notch | .4679 | .0382 | .0370 | .0363 | .1307 |

The last two columns measure irreducible mean square uncertainty in this idealized known-law experiment, first for waits of 16–32 and then 64–128. A finite set of true hidden settings can give actual errors on either side of these references. [All 672 rows](../results/sweeps/conditional_reference/scores.csv) include seven test conditions. The largest discrepancy on changing quadrature from 64 to 96 points was below $5.28\times10^{-12}$.

**The choice of training settings can matter much more.** In Blind the settings are $\pm.4$. Adding, subtracting or omitting a term proportional to $c^2-.16$ gives identical observations for every possible training record. Even conditioning on all hidden test settings and allowing a free answer vector, the smallest RMSE ball containing these three Joint targets has radius **.51911** over the combined bank. The two opposite signs alone give .44248. This is an exact minimax value for those three arrays and a common answer vector, by the triangle calculation in [the reference code](../scripts/conditional_reference.py). It does not imply any particular error on the single chosen positive law. In Open the training population adds a center point and moves the extremes out to $\pm\sqrt2(.4)$, retaining the same second moment. The test histories and all three target arrays are identical to Blind. The **training labels** now distinguish the signs.

The [estimation result](settings.md) explains why a nonzero range can still be too small. With $r$ powers of the setting, sensor noise $\nu$ and training half-width $D$, one episode contributes information on the scale $D^{2r}(D^2/(D^2+\nu^2))^r$ in that experiment. For a quadratic, halving the range while the noise dominates can cost a factor of 256 in the required sample size. The [local design result](calibration_design.md) and [independent numerical checks](calibration_design_test.md) keep the allowed half-width fixed and change the probabilities. Once there are enough settings, redistributing mass gave at most 1.22% more information about the quadratic coefficient on the tested symmetric grid. For degree four, changing the locations as well raised the criterion by 15.61% at a noise ratio of .25.

![Optimal mass and its effect on leading coefficient information](../results/sweeps/calibration_design.png)

### Which networks learned the setting effect?

All 2,304 fits in the [16-seed replication](conditional_replication.md) passed the full ID trajectory gate on the first attempt. Checkpoint replay matched all 111,919,104 scalar predictions exactly. Each seed resamples training and test data. These are mean **terminal** RMSEs on Joint. The last five rows use a specialized two-coordinate system with known command geometry.

| Model | Level | Slope | Tilt | Blind | Open | Notch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw SwiGLU | .574 | .584 | .625 | .667 | .664 | .519 |
| Retrieval + SwiGLU | .548 | .555 | .597 | .642 | .642 | .495 |
| Retrieval + GRU | .560 | .564 | .605 | .653 | .651 | .499 |
| Retrieval + CfC | .554 | .558 | .601 | .647 | .648 | .502 |
| Retrieval + exponential affine | .546 | .555 | .599 | .648 | .649 | .495 |
| Retrieval + exponential feedback | .550 | .559 | .600 | .647 | .645 | .493 |
| Retrieval + rotation Transformer | .540 | .542 | .587 | .630 | .633 | .481 |
| Constant in energy | .028 | .775 | .646 | .757 | .747 | .773 |
| Line in energy | .098 | .105 | .739 | .807 | .818 | .745 |
| Basis, linear in setting | .124 | .130 | .073 | .934 | .934 | .769 |
| Quadratic in setting | .547 | .557 | .613 | .946 | .157 | .048 |
| Quadratic with soft read | .532 | .564 | .604 | .944 | .205 | .074 |

Of 162 planned comparisons, all were eligible and 30 passed the paired, practical, ID, shorter-wait and Holm requirements. No comparison favoring either the rotation Transformer or ordinary exponential feedback passed. A win by a specialized model can itself be misleading. For instance Quadratic beat two passes on Slope by .140 but only beat a zero prediction on 5 of 16 seeds.

**Open against Blind** changed just the distribution of training settings, holding the evaluation inputs and targets fixed. Quadratic improved by .789 [.743, .835] with 16 of 16 wins, adjusted $p=.00494$. The brackets are a marginal paired 95% Student interval. The two-pass and soft-read versions improved by .383 and .739. The input-only version worsened by .112. Blind terminal ID error of .0031 for Quadratic gave little warning of the .946 long-horizon failure. Even adding the informative settings did little for a model missing the effect entirely. Basis improved by .00006 [−.0151, .0153]. The success on Notch, with a different quadratic function and the opposite sign, also required fitting the dependence on the setting.

![Paired forecasts under two training designs and the fixed-parameter projection](../results/sweeps/conditional.png)

**Remove the curvature at deployment.** At the same learned coefficients, substitute $.16$ for $s^2$ in the clock, where $s$ is the retrieved setting. This preserves the clock at both clean binary training values. With measurement noise, it still changed ID terminal predictions by only .0006 to .0012 RMS on average on the four binary designs. It brought Quadratic from .613 to .071 on Tilt and .557 to .107 on Slope. It left Blind at .934. On Open and Notch it destroyed the benefit, moving errors from .157 and .048 to .932 and .827. This is a diagnostic using knowledge of the calibration design. Choosing a projection based on which of these tests looks best would use evaluation labels.

**Check the read and the propagation separately.** Quadratic, Basis, exponential feedback and the rotation Transformer each selected the correct key on all 384 fitted key queries. For Quadratic, 382 had exactly one-hot weights. Forcing the correct key changed its Joint RMSE by less than .000038 on every fit. Removing the sensor noise on Notch reduced it from .0478 to .0277. In contrast, hardening the soft read after fitting on Notch increased error from .0739 to .1077. On Open the change was from .2055 to .2490. Splitting the wait into 128 pieces changed the rotation Transformer's terminal predictions by .226 to .264 RMS across systems. The corresponding changes on Quadratic were below .000007.

Four passes on the fitted Gaussian clocks agreed with sequential feedback on every prefix of ID, Joint and Mild to within $7.50\times10^{-14}$ in binary64. On Third the rates can require six passes. In Open, using four at the same Quadratic weights changed terminal positions by .0350 RMS, yet none of the twelve trained comparisons of feedback against four passes on Third passed. A discrepancy between implementations need not improve the score against truth.

[Every fit and its costs](../results/sweeps/conditional_replication/report/trials.csv) · [162 comparisons](../results/sweeps/conditional_replication/contrasts.csv) · [2,592 pairs](../results/sweeps/conditional_replication/contrast_seeds.csv) · [Retrieval and propagation checks](../results/sweeps/conditional_scores/scores.csv)

## Compressing evidence of a changing sign

More tokens can mean **weaker observations**. Take a hidden sign that starts fair and flips with probability $(1-e^{-\kappa/n})/2$ per step. A sensor reports $\sqrt{q/n}$ times that sign plus independent standard Gaussian noise. The total duration is one. We aim to predict the last sign. The optimal answer for squared loss is its conditional mean $F$. For any forecast, the extra expected squared loss beyond this reference is exactly the mean squared distance to $F$.

**There are two exact implementations.** Multiply a scalar state by $e^{-\kappa/n}$, then apply the unit-time solution of $\dot h=\sqrt{q/n}\,X_i(1-h^2)$ for the new reading $X_i$. The latter is a bounded, state-dependent relaxation. Alternatively propagate two unnormalized probabilities via an input-dependent $2\times2$ matrix product. This admits parallel evaluation. Neither requires training when the parameters are known. Both rely on established [binary filtering and associative composition](evidence.md#reading-this-alongside-prior-work).

What if a network can ask for just $d$ weighted sums of the raw measurements before making its prediction? Choose each set of weights using all earlier answers, and allow any decoder. For fixed positive switching and signal levels, the [finite-record proof](evidence.md#the-dimension-theorem) gives the optimal excess squared loss as **$\Theta(d^{-3})$** for $1\le d\le\gamma n$, with constants depending on the two parameters. When the sign is fixed a single sum is exact. When $d=n$ all the samples are available. The positive lower bound comes from curvature in unobserved Gaussian directions. It covers final states of fixed linear recurrences on the readings. A general Transformer can inspect the entire history before choosing its attention weights, and the probability product multiplies the state by functions of each reading. Both can exceed this information budget.

A [constructive approximation](bridges.md) takes two sums per block, weighting towards its left and right endpoints. The hidden path inside is replaced by its conditional mean given the endpoints. The same noise enters both sums. Carrying one deterministic overlap coefficient into the Gaussian likelihood recovers the optimal order. Dropping that coefficient changes the effective switching rate by a first-order term in the block duration and limits the order to two. Restricting the measurements to ordinary sums on equal blocks also limits the order to two, even with the best possible decoder.

### Same measurement budget, different powers

The [predeclared calculation](bridge_test.md) used 16 seeds with 256 records each, separately at lengths 256, 1,024 and 2,048. At length 2,048, compare $m=128$ pairs of measurements with 256 ordinary sums, treating each ordinary block as observations of its final sign. The ratios divide the comparator's excess MSE by that of the corrected two-sum estimate. “Omit” drops just the overlap coefficient at the same weights. Exponents use the change from 32 to 128 pairs and the marginal 95% paired Student intervals across seeds.

| $(\kappa,q)$ | Full filter sign MSE | Two-sum excess MSE | Ordinary / two-sum | Omit / two-sum | Two-sum exponent | Omit exponent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (1, 1) | .719 | $3.53\times10^{-9}$ | 415.2 | 67.5 | 2.97 [2.92, 3.03] | 2.04 [2.02, 2.05] |
| (4, 4) | .712 | $2.71\times10^{-7}$ | 97.0 | 22.5 | 2.86 [2.77, 2.94] | 2.06 [2.03, 2.09] |
| (2, 8) | .444 | $9.34\times10^{-7}$ | 25.0 | 21.3 | 2.77 [2.72, 2.83] | 2.03 [2.00, 2.06] |
| (8, 2) | .898 | $5.76\times10^{-8}$ | 521.4 | 16.8 | 2.91 [2.83, 2.99] | 2.13 [2.11, 2.15] |

These large ratios concern a small excess risk. Noise dominates the total loss on the realized signs. Measured exponents at these resolutions can differ significantly from their asymptotic limits. Linear interpolation with a recomputed correction reached exponents of 2.77 to 3.26. At 128 blocks it cost 22% more excess MSE than hyperbolic interpolation in the fastest switching system. In the other three the difference was under 0.3%. Across all static and one-sample-per-block controls the largest absolute error was $4.45\times10^{-15}$ or less.

![Compression error against measurement count and observed exponents on four systems](../results/sweeps/bridges.png)

**Checking the mechanism.** At 128 blocks the predicted leading error from the change in rate had correlation .970 to .993 with the observed error from omitting the correction. Slopes through the origin ranged from .994 to 1.015. The residual accounted for 1.5% to 5.9% of the original squared error. At $(1,1)$ we also measured the curvature used in the lower bound. On the all-positive component the operator norm of the mean discrepancy of the scaled four-direction Hessian from its local formula fell from .686 to .057 as the final window shrank from 512 to 32 samples. This tests the local calculation. The uniform adaptive bound relies on the proof.

[10,240 seed records](../results/sweeps/bridges/scores.csv) · [640 comparisons](../results/sweeps/bridges/comparisons.csv) · [Intervals](../results/sweeps/bridges/intervals.csv) · [Derivative diagnostics](../results/sweeps/bridges/diagnostics.csv)

## From noisy signs to a learned filter

**Does a supervised sublayer learn the rule?** In the [pilot](evidence_pilot.md) a model sees a sensor ID, duration, reading and the reading times the square root of the duration. Its training labels are the actual hidden signs every step. Its terminal predictions are compared to the optimal conditional mean computed from these rounded inputs, treating them as real numbers. Sixteen training steps have independent durations from .04 to .085. Mild and Weak give 64 and 256 weaker samples in one time unit. Long gives 128 samples from the training range. Thus Weak probes the handling of weak evidence, and Long probes persistence across time. With fixed or changing signs a small error against the conditional mean can coexist with frequent sign mistakes.

There are three distinct comparisons.

* **Direct sublayers.** Keep the Transformer, its full observation stream, residual paths and output head common. In addition to the ordinary controls, three sublayers use the same initialized network on normalized context for the exponential decay $a$ and signed input $\ell$. Feedback uses the [exact bounded update](evidence.md#a-scalar-filter-and-an-exact-parallel-control). Bounded uses the affine rule $h\gets(1-|\tanh\ell|)a h+\tanh\ell$. Linear uses $h\gets a h+\ell$ and returns $\tanh h$. Each has 32 channels. The ordinary exponential feedback control predicts a rate and target using the last state. It is a different recurrence.
* **Prescribed scalar head.** A Transformer reading only the sensor identity and duration, or a learned table, predicts a gain and rate. The gain multiplies the signed, rescaled observation, and the single-channel update is the final answer. Sum removes the decay in Linear. Only the network parameters are trained. These models have substantial additional prior information.
* **Training-only calibration.** Regress the measurements on the sign times the square root of duration for each sensor. Match the expected number of flips to the training count to estimate a common rate. Use these coefficients in the prescribed head. These estimates are allowed the same labels. The known observation and switching families give them a major advantage over general-purpose networks.

### Pilot

All 63 fits replayed exactly over 7,999,488 outputs. Sixty met the full ID criterion. Table Sum missed it on Drift and Array. SwiGLU Sum missed it on Array. The table shows **terminal** Weak RMSE. In Still the sign is fixed. Drift changes the sign, and Array also changes the gain and its sign with the sensor.

| Architecture | Still | Drift | Array |
| --- | ---: | ---: | ---: |
| Direct SwiGLU | .4992 | .5205 | .5478 |
| Direct GRU | .5722 | .5062 | .5679 |
| Direct exponential affine | .4776 | .3545 | .3599 |
| Direct exponential feedback | .4733 | .3788 | .3517 |
| Direct Bounded | .4266 | .3404 | .3934 |
| Direct Linear | .2920 | .3825 | .3705 |
| Direct Feedback | .2821 | .3288 | .3487 |
| SwiGLU with scalar Sum | .0086 | .7156 | .6614† |
| SwiGLU with scalar Bounded | .7862 | .3556 | .3848 |
| SwiGLU with scalar Linear | .0116 | .0676 | .0713 |
| SwiGLU with scalar Feedback | .0116 | .0073 | .0150 |
| Training estimates with Feedback | .0011 | .0015 | .0018 |

† Did not meet ID. The ID criterion uses every step. For example the Still table with Bounded passed with .393 against a .401 threshold even though its ID terminal error was .550. In Still the direct Feedback error of .282 on Weak came with .156 on Long. Direct Linear reached .292 on Weak and .068 on Long.

The four different Transformer controllers of scalar Feedback were close, ranging from .0073 to .0095 on Drift. All prescribed heads negated their answers exactly on the mirrored bank. That symmetry alone cannot distinguish an estimate tracking the sign from one tracking only noise. The [intervention](evidence_checks.md) also removed the signal while retaining every noise draw. The [gain argument](weak_signals.md) explains why bounded relative smoothing and fixed normalized attention can lose the signal, and why the assumption on the gate matters. A [different bound](polytopes.md) allows fully coupled affine states in an invariant polytope with an arbitrary measurable dependence on each current reading. None of these results is a universal bound for input-dependent state-space models.

[All pilot scores](../results/sweeps/evidence_pilot_scores/scores.csv) · [Costs](../results/sweeps/evidence_pilot/report/trials.csv) · [Training-only references](../results/sweeps/evidence_pilot_moments/scores.csv)

### Independent sign-filter replication

![Weak prediction under different updates](../results/sweeps/evidence_replication.png)

[Sixteen new seeds](evidence_replication.md) give the same qualitative ordering. Of 1,600 fits, 1,498 passed the full ID gate. The exceptions were all Sum or Bounded scalar heads. Every saved prediction agreed on replay across 203,161,600 values. Mean Weak terminal RMSE across training seeds follows. All fitted arms in this table passed ID for every seed. Turn has rare changes and four different gains. Still has no changes.

| Architecture | Turn | Still | Drift | Array |
| --- | ---: | ---: | ---: | ---: |
| Direct SwiGLU | .6061 | .6056 | .5164 | .5074 |
| Direct GRU | .6497 | .6415 | .5110 | .5084 |
| Direct exponential affine | .4566 | .5207 | .3907 | .3665 |
| Direct exponential feedback | .4483 | .5022 | .3912 | .3607 |
| Direct Linear | .3527 | .3623 | .4601 | .3938 |
| Direct Feedback | .3394 | .3807 | .4096 | .3616 |
| SwiGLU controlling scalar Linear | .1053 | .0100 | .0645 | .0674 |
| SwiGLU controlling scalar Feedback | .0196 | .0107 | .0108 | .0176 |
| Exponential feedback controlling scalar Feedback | .0200 | .0116 | .0108 | .0183 |
| Original table controlling scalar Feedback | .1054 | .0509 | .0544 | .0656 |
| Fast table controlling scalar Linear | .1030 | .0127 | .0639 | .0651 |
| Fast table controlling scalar Feedback | .0144 | .0151 | .0104 | .0111 |
| Training estimates with one shared rate and Feedback | .0031 | .0026 | .0028 | .0027 |

**What held up.** Of 132 planned comparisons, 121 were eligible and 77 cleared the statistical and practical thresholds. Both direct exponential feedback and direct Feedback beat SwiGLU, GRU, CfC and delta on each system. Exponential feedback won **zero of four** against exponential affine. Compared with the direct Feedback layer, the SwiGLU controller and scalar Feedback head gave benefits from .320 to .399. This contrast changes the architecture, the path of the observation and the readout. It also helped on ID. On Drift the Weak benefit was .399 with a marginal 95% interval of [.373, .424], and the ID benefit was .067.

**What the controls explain.** The original table appeared much worse than a Transformer. Changing its parameter multiplier from four to 16 closed the gap without changing the function class. The SwiGLU controller won against the old Feedback table in all four systems, and against the Fast Feedback table in none. The liquid controller won **zero of 12** comparisons with the three ordinary controllers driving the same Feedback head. Even the best learned heads trailed the estimate using the known observation family and only training labels.

**When the rule matters.** The Fast Feedback table beat the Fast Linear table on every switching system. Turn's mean benefit of .0886 had interval [.0791, .0980], versus a .1015 advantage on ID. That is evidence for better prediction at both resolutions. On Still the sign is constant and summing the evidence is correct. Fast Linear won numerically there by .0024, below the .01 practical threshold. The small gap on Weak hid a large difference on Long. Fast Feedback gave .0643 error and Fast Linear rounded to .0000. Reporting the exact-filter discrepancy alongside realized sign errors also matters. On Drift a .0535 Weak RMSE benefit for Fast Feedback over Fast Linear accompanied only .0012 lower squared loss to the realized sign.

[Every paired contrast](../results/sweeps/evidence_replication/contrasts.csv) · [Training-seed differences](../results/sweeps/evidence_replication/contrast_seeds.csv) · [Predictions, sign losses and gain summaries](../results/sweeps/evidence_replication_scores/scores.csv) · [448 statistical controls](../results/sweeps/evidence_replication_moments/scores.csv) · [Compute](../results/sweeps/evidence_replication/report/trials.csv)

## Does the update need a sequential implementation?

![Forward and backward time and numerical agreement](../results/sweeps/filter_cost.png)

The scalar Feedback rule has an exact associative implementation. It reduces products of $2\times 2$ nonnegative matrices. Rescaling by a common positive scalar after each multiplication preserves the posterior. We measured [terminal outputs, gradients and costs](filter_cost.md) on all four ML2 cards using batches of 32. All 2,424 measurement records include repeated times. With 4,096 readings the normalized binary32 tree was 54.48 times faster for the forward call and 46.36 times faster including backward, taking medians of paired timing ratios across the six signal laws and four cards. At 16 readings the sequential code was faster. At 65,536 readings the tree medians were 1.52 ms forward and 8.31 ms including backward with peak allocated memory around 208 MiB. The test covers the scalar reduction alone. It excludes the Transformer, attention costs and producing every prefix.

All 32 nonfinite results came from the unnormalized product at the largest signal strength, $q=512$, in binary32 and bfloat16. With normalization the maximum absolute prediction error against the independent reference was $1.15\times10^{-5}$ or less in binary32 and $7.2\times10^{-13}$ or less in binary64. Maximum absolute binary32 input and parameter gradient errors were below $2.4\times10^{-8}$ and $1.1\times10^{-6}$. The bfloat16 maximum prediction error was .345 even after normalization. These errors include rounding the inputs and parameters to each precision.

[All timing and correctness rows](../results/sweeps/filter_cost/scores.csv) · [Archive receipt](../results/sweeps/filter_cost/ml2.json) · [Reference and implementations](../scripts/filter_cost.py)

## Can a bounded affine recurrence retain the evidence?

An exact [population calculation](polytopes.md#numerical-checks) gives one counterexample to a simple answer. At switching parameter and total squared signal both equal to one, rotating a point in the disk by $\pm .7/\sqrt n$ according to each observation's sign retains a reduction in sign MSE of .17635 at $n=2^{80}$. Interpolating each rotation within a fixed regular polygon gives a very different answer. With 32 vertices the reduction drops from .15306 at 256 steps to .00821 at 4,096. With 128 the drop takes longer, reaching .00815 at 65,536. This uses the best allowed scale from the population moments.

![A constant disk benefit and curves collapsing for fixed polygons, with the number of vertices for four modular constructions](../results/sweeps/polygon.png)

There is also a [general bound](polytopes.md). Suppose every affine update preserves a whole polytope with $V$ vertices. Allow fully coupled, time-varying coefficients and arbitrary measurable processing of the current reading. Suppose a degree-$r$ polynomial readout is bounded uniformly on the polytope. For any fixed nonvanishing reduction in squared loss from the zero forecast we must have
$$
 \binom{V+r-1}{r}\ \ge\ c\sqrt n .
$$
The proof uses an [existing lower bound for biased coins](https://www.ias.edu/sites/default/files/BrGaZa21.pdf) after reducing the switching experiment to a coin problem. Conversely $V=O(n^{1/(2r)})$ suffices at fixed degree for any fixed excess tolerance by combining modular rotations. At degree four the example in the figure needs only 7,091 vertices at $2^{80}$, compared with nearly ten trillion at degree one. The construction permits high precision. Direct floating-point rotation can fail badly at these lengths. These are population moments from small matrix powers, without generating a record of that size.

For a **fixed** polytope one also loses all positive limiting benefit with a uniformly Lipschitz readout. A disk, an unbounded affine state, a ratio of two arbitrarily small probabilities, a nonlinear update and a coefficient that reads the entire history each fall outside at least one hypothesis. In particular the comparison is sensitive to routing the observations through attention.

[All 1,560 designs](../results/sweeps/polygon/scores.csv) · [Precision checks](polygon_test.md) · [Proof and construction](polytopes.md)

## When to spend more measurements on the end

Suppose the signed sensor gain and the step duration can change arbitrarily on a **known external schedule**. The [irregular filter bound](irregular_filter.md) keeps the cubic excess-loss rate even for growing total squared signal, with bounded total switching parameter and bounded per-step signal. A determinant identity controls how quickly new evidence washes out an old error. The construction retains a recent suffix, then chooses block boundaries using both signal and transition probability. It can discard the beginning entirely at high signal.

![Errors at four signal levels and ratios of equal to recent allocation in three designs](../results/sweeps/irregular_filter.png)

In the [test](irregular_filter_test.md) of 4,096 readings with total transition parameter three, each column below uses a budget of 64 raw linear measurements. The entries show **equal-block MSE divided by MSE from spending more near the end**, measured against the full posterior. Above one favors the latter. Signed sensors change in the irregular test. The last quarter of the third test has 4% of the original gain before rescaling.

| Total squared signal | Even | Irregular | Weak near the end |
| ---: | ---: | ---: | ---: |
| 1 | 1.00 | .690 | 1.02 |
| 8 | .381 | 1.59 | 1.28 |
| 64 | 5.07 | 41.3 | 10.7 |
| 512 | 159 | 20.3 | 41.4 |

At signal eight on the even design the change **hurt**. The paired increase in excess loss was .000097 [ .000069, .000126 ]. At 512 the decrease was .00735 [ .00277, .0119 ]. In this case the filter retained just 9.77% of the duration and its excess MSE was .0000465. In the weak-tail case the last part of the record was much less informative. At 512, even knowing all readings and parameters the sign MSE was .727. An excess MSE of .0000245 here is consistent with great uncertainty about the sign. Depending on singleton blocks, the new schedule used 49 to 64 independent linear measurements at this budget.

**Checking the determinant identity.** Fifteen of 18 marginal intervals covered zero for the difference of two estimates of the same expectation. On [64 fresh seeds at signal eight](irregular_check.md), seven of nine covered zero. Both misses were positive on the even schedule. An independent evaluation of the underlying pointwise equality on 165,888 record and cut combinations found a maximum absolute discrepancy below $4.53\times10^{-14}$. This checks the calculation directly and leaves the Monte Carlo misses visible.

[All 5,760 scores](../results/sweeps/irregular_filter/scores.csv) · [Paired differences](../results/sweeps/irregular_filter/differences.csv) · [First identity estimates](../results/sweeps/irregular_filter/identity.csv) · [Independent check](../results/sweeps/irregular_check/differences.csv) · [Measurement counts](../results/sweeps/irregular_check/ranks.csv)

## How much can the decoder improve at a fixed measurement budget?

The [two weighted sums](bridges.md) each serve one end of the block. When the sign changes inside the block, the readings also contain information about **where** it changed. The unresolved timing has a covariance with entries $4(\min(s,t)-st)$ for within-block positions $s,t$ between zero and one. Reweight the sign-change likelihood by a centered quadratic computed from just the two sums. The [leading error calculation](bridge_constant.md) predicts removal of $13/20$ of the excess loss as both block count and block size grow. It also says **no decoder of those same measurements can asymptotically remove more**. The remaining fraction depends on the subspace measured.

![The original decoder, the two-measurement quadratic correction and the correction with an extra nonlinear statistic](../results/sweeps/bridge_constant.png)

On [fresh data](bridge_constant_test.md) the mean paired reductions were 64.0% to 66.0% across the four laws. The prediction at 16 readings per block was 65.55%, within all four marginal 95% intervals. Taking a ratio of pooled squared errors instead gives 64.3% to 67.1%. The mean ratios of the original errors to their finite leading predictions ranged from .958 to 1.100. The correction is accurate for this **small** source of error. At 1,024 blocks the original excess MSE was between $8.0\times10^{-12}$ and $2.04\times10^{-9}$ against full-filter sign MSE between .46 and .89.

One extra nonlinear measurement per block, the variance of the cumulative readings, allows a better correction. The [fourth-order bound](bridge_constant.md#conclusions) then applies. At fixed record length, increasing block count from 128 to 512 gave mean exponents of 3.97 to 4.03 compared with 2.92 to 3.04 for the quadratic from two sums. This extra measurement is outside the linear measurement model.

**Exact check on short blocks.** At four observations per block we computed the best possible conditional answer by enumerating local sign paths. At 256 blocks the predicted removable fraction is 73.54%. The best decoder reduced error by 70.3% to 72.4%, the proposed quadratic by 69.9% to 72.3%. Two of the four best-decoder intervals miss the prediction. Two intervals for the original error relative to its leading approximation also exclude one, with means .876 and .883. These are asymptotic formulas. The observed exponents for the squared distance of the approximate answer to the exact conditional answer were 3.80 to 3.93.

[All 704 settings and seeds](../results/sweeps/bridge_constant/scores.csv) · [104 marginal intervals](../results/sweeps/bridge_constant/intervals.csv)

## What adaptive measurements buy

We can sharpen the measurement bound to [two asymptotically exact constants](adaptive.md), one for fixed directions, one for directions chosen using earlier measurements. Here both $d$ and $n/d$ tend to infinity. The sign of the effect of a change in the hidden sign is important. Given a coarse first pass the remaining leading error is a signed quadratic of approximately Gaussian noise. To measure contributions $p x^2-b y^2$ with $p,b>0$, query $\sqrt p\,x-\sqrt b\,y$. The contribution is this answer times the linear form $\sqrt p\,x+\sqrt b\,y$. **After all pairs have been queried, their products sum to a single linear measurement** because the first factors are known. The final measurement also picks up the remaining linear term.

Compressing a symmetric quadratic matrix to an unmeasured subspace of codimension $k$ leaves at least the positive spectrum after the first $k$ eigenvalues and, separately, the negative spectrum after the first $k$ magnitudes. The pairing calculation attains the corresponding squared-error tail within one question. The [proof](adaptive.md#first-reduce-to-a-gaussian-quadratic-problem) supplies the reduction from filtering and transfers the result back to the actual law. Adaptive access strictly lowers the limiting constant. This is a result about the count of linear answers at exact precision. It uses multiple passes and can take more computation.

![Paired measurement results with lower quadratic errors but mixed full posterior errors](../results/sweeps/adaptive.png)

The [finite experiment](adaptive_test.md) used independent first-pass weights for fixed mode selection. All preliminary, supplementary and final measurements count toward the budget. Against the complete quadratic answer, signed pairing gave lower error in all 16 settings than choosing the largest magnitudes without pairing. The pooled ratios ranged from 1.18 to 1.73. Using only the noise in the remaining directions, independent of the initial measurements, all 16 intervals for the pairing variance ratio included one, as did 60 of 64 for the other estimators. The analytic residual variance with pairing was only .15–.68% above the conditional lower bound for these particular initial measurements.

**The approximation itself can dominate.** With 1,024 measurements, using 256 blocks for the preliminary pass gave 5.15–13.55 times smaller error to the full posterior than the two-sum decoder with 512 blocks. Using just 64 preliminary blocks instead made the signed method **worse** by about 7.7 to 42 times. For example at $(2,8)$ even evaluating the quadratic using every coordinate with 64 blocks left excess MSE $2.38\times10^{-7}$. The simpler decoder already reached $5.67\times10^{-9}$.

With the actual posterior as target, the 16 marginal paired intervals favored signed pairing over magnitude in five settings and included zero in eleven. Against the fixed two-sum quadratic decoder they favored pairing in five, favored the fixed decoder in eight and included zero in three. The last observation was decisive against omitting it in every setting. These comparisons were descriptive and unadjusted.

[All 256 records](../results/sweeps/adaptive/scores.csv) · [224 intervals](../results/sweeps/adaptive/intervals.csv) · [Proof](adaptive.md)

## Averaging over possible change times

![One-change approximation and signed measurement comparison](../results/sweeps/one_change.png)

In the [next experiment](one_change_test.md) we integrate over every possible location of a single change inside each block. For a like-sign endpoint pair we use the conditional mean path. The unrestricted product has access to all readings. A second version expands its dependence on the unmeasured coordinates block by block. The [derivation](one_change.md) gives an explicit estimate from preliminary measurements, a second batch and one final linear response. It also explains which measurements can be reused from the earlier quadratic rule.

**Before compression.** At 12,288 readings the unrestricted product's empirical squared error exponent between 128 and 512 blocks ranged from 5.94 to 6.02 over the four systems. The corresponding ranges were 3.99 to 4.06 for the full quadratic approximation and 2.99 to 3.04 for the conditional two-sum approximation. Fixing block size at eight also gave product exponents from 5.93 to 6.11. These are means of log slopes over 16 independent simulation seeds. The initial bound was of order $m^{-5}$. The [subsequent proof](one_change_rate.md) gives matching bounds of order **$m^{-6}$** at fixed positive signal and switching parameters. The leading local likelihood error scales both sign masses together and cancels on normalization. A [separate cubic check](one_change_cubic.md) evaluated the witness directly from small path spaces. Across 16 settings its scaled value differed from its positive limiting coefficient by at most .089% at 8,192 blocks and up to 42.5% at 16 blocks. This is a check of one term in a lower bound.

**After compression.** Across 36 combinations of system, measurement budget and preliminary grid, the new signed rule beat the earlier signed quadratic approximation, both fixed two-sum decoders, omitting the last measurement and a comparison with one extra measurement. Every paired marginal 95% interval for these differences excluded zero. Choosing directions by magnitude instead of signed pairing was better in ten comparisons, worse in 21, and inconclusive in five. There is a visible reversal as the first pass gets finer. At $(\kappa,q)=(2,8)$ with 2,048 measurements and 256 blocks, signed and magnitude gave excess squared errors $7.95\times10^{-12}$ and $2.98\times10^{-12}$. With 512 blocks the values were $4.07\times10^{-12}$ and $4.70\times10^{-12}$. These differences are tiny on the scale of the sign losses. Neither the unrestricted exponent nor the asymptotically optimal measurement rule implies a fixed-budget advantage on every grid.

[All adaptive scores](../results/sweeps/one_change/scores.csv) · [All block diagnostics](../results/sweeps/one_change/checks.csv) · [436 marginal intervals](../results/sweeps/one_change/intervals.csv) · [Cubic moments](../results/sweeps/one_change_cubic/scores.csv)

## More calibration examples or more test measurements?

Let the observation magnitude vary like a power $p$ of duration. Fix the gain at one calibration duration $h_0$, use the correct positive switching parameter, and suppose the true power is one half. Then a deployment error of $\delta$ in the power gives [excess mean squared error](signal_power.md#how-accurately-must-the-power-be-known) of order
$$
 \min\{1, \delta^2\log^2(nh_0)\}.
$$
A power that is too high gives a vanishing estimate as $n$ grows. A power that is too low can instead produce strong **noise**. At 16,384 steps, with $g=2,\kappa=2,h_0=1/16$, using $p=0$ gave output second moment .770 and sign covariance .147. Using $p=1$ gave .00270 and .0306. The correct values were .417 and .422. The risk of using the fixed power zero exceeded the risk of predicting zero. The model with fixed power one still had a small positive benefit. The large-gain conclusion depends on a positive fitted rate.

For a learner, give $N$ independent labeled training measurements at log durations up to $D$ away from the center. Half the observations at each extreme suffice. Allow arbitrary estimation, including adaptive training locations for the lower bound. Allow the learner $d$ adaptive linear measurements of the test data. Over $p\in[0,1]$ and a positive compact gain range, the [minimax rate](irregular_filter.md#uniform-training-and-deployment-bound) is
$$
 \min\left\{1,\ \frac{\log^2(nh_0)}{ND^2} + d^{-3}\right\}
$$
up to constants in the stated range of lengths, spans and budgets. The second term disappears when $d=n$. This is an experiment with an unknown calibration law and a known positive switching parameter.

![Coverage changes how quickly the loss comes down. The number of test measurements determines where it flattens.](../results/sweeps/power.png)

The [simulation](power_test.md) draws the two Gaussian sufficient statistics directly, including at the largest nominal sample sizes. It uses 256 independent calibrations and 2,048 test histories at each setting. At $n=16{,}384$, $p=.5$ and $N=2^{20}$, changing $D$ from .035 to .35 reduced mean full-filter excess loss from .01327 to .000153. The paired difference was .0131 [.0100, .0162] across 32 seeds. At $N=2^{36}$ and $D=.35$, the full-filter value was $2.35\times10^{-9}$. At 8, 32 and 128 equal-block measurements it was .00214, .0000812 and .00000152.

At $N=2^{36}$ the eight ratios of mean log-gain squared error to its first-order variance prediction ranged from 1.03 to 1.07. For the corresponding posterior error the mean seed ratios ranged from .992 to 1.16. All 16 marginal intervals contained one. For a **fixed** power mistake of .01 the small-error expansion underpredicted the loss by .8–1.9% in the high-gain direction, and overpredicted by .8–1.8% in the low-gain direction. All eight intervals for these deterministic perturbations excluded one. The finite correction has a consistent direction even close to the truth.

**Limits of the allocation.** At true power zero and $n=16{,}384$, $D=.35$, $N=2^{32}$, the recent allocation cut 128-measurement excess loss from .00466 to $2.60\times10^{-7}$. At power .5 a failure appeared near a signal threshold. With known parameters both allocations reached $1.52\times10^{-6}$. Even at $N=2^{36}$ and $D=.35$, the recent allocation reached only $5.61\times10^{-6}$ compared with $1.52\times10^{-6}$ for equal spacing. A small overestimate of the gain can create a tiny additional group at the beginning and divert many measurements there.

[21,120 scores](../results/sweeps/power/scores.csv) · [512 intervals](../results/sweeps/power/intervals.csv) · [Analysis of the boundary](power_allocation.md)

### Changing the spacing continuously

On a uniform sensor we can avoid this boundary by [spacing blocks smoothly](power_allocation.md) in a coordinate that counts signal and switching mass backwards from the end. The ideal cuts vary continuously with the calibration, then round to integer steps. The [fresh test](spacing_test.md) used a prespecified spacing scale of eight and included sensitivity checks at 2, 4, 16 and 32.

At $p=.5$ with just **0.1% excess gain** and 128 measurements, the earlier allocation devoted 20 of 64 blocks entirely to the first 1% of the record. Its excess MSE was .0000266. Equal spacing gave .00000158 and smooth spacing .000000576. With learned calibration at $D=.35,N=2^{36}$ the mean changed from $6.44\times10^{-6}$ to $5.16\times10^{-7}$. The paired decrease was $5.92\times10^{-6}$ [ $4.92\times10^{-6}$, $6.93\times10^{-6}$ ].

| Settings | Comparator | Smooth lower | Smooth higher | Interval includes zero |
| --- | --- | ---: | ---: | ---: |
| 15 known laws and budgets | Equal | 14 | 0 | 1 |
| | Original recent | 12 | 0 | 3 |
| 54 fitted settings | Equal | 39 | 0 | 15 |
| | Original recent | 29 | 5 | 20 |
| 42 fixed perturbations | Equal | 41 | 0 | 1 |
| | Original recent | 41 | 1 | 0 |

These are counts of marginal 95% paired intervals on 32 seeds. They share random data across settings. At known power zero a few histories can dominate the comparison. For example with 128 measurements the smooth mean loss was $3.36\times10^{-7}$, higher than $1.99\times10^{-8}$ for the earlier allocation. Keeping the earlier suffix and changing only spacing gave $1.44\times10^{-9}$. The choice of suffix matters independently of the spacing. Some values of the spacing scale also performed better than eight, with no separate selection stage.

[28,416 scores](../results/sweeps/spacing/scores.csv) · [All 222 paired intervals](../results/sweeps/spacing/intervals.csv)
