# Architecture experiments after the harness release

The [released evaluator](harness.md) is ready. This page covers the new studies only. The [earlier 4,296 attempts](study_results.md) and their original locked comparisons remain separate. All new evidence on this page uses development data except where an independent test is explicitly identified.

[Experiment index](../results/sweeps/index.csv) · [Design and budget](sweep_protocol.md) · [Run log](sweep_log.md)

| Question | Jump to the evidence |
| --- | --- |
| What can a state-dependent rate represent? | [Memory precision](#can-independent-clocks-remember-a-peak) · [Motion within a hold](#does-the-rate-need-to-change-within-a-movement) · [Extra training](#does-the-forecast-gain-survive-more-training) |
| Can short switches teach longer patterns? | [Exact trace count](#how-many-switches-teach-a-longer-mode-pattern) · [Choosing among 601 million schedules](#can-one-noisy-return-tell-us-which-order-to-use) |
| When does a magnetic forecast improve? | [Four reserved materials](#can-a-transformer-predict-magnetic-hysteresis-at-longer-intervals) · [Matching the training frequencies](#matching-the-frequency-band-mattered-more-than-adding-feedback) · [Compare histories](../results/sweeps/magnetic.html) |
| Which systems benefit from the graft? | [32-draw forecast test](#which-delayed-readings-benefit-on-new-systems) · [Order selection](#better-forecasts-and-better-orders-can-come-apart) · [Try the six choices](../results/sweeps/requests.html) |
| Does the decision require memory and time? | [Identical final readings](#can-history-tell-us-which-way-to-move) · [Replaying the last wait](#when-the-last-wait-is-unusually-long) · [State intervention](#how-does-the-midpoint-reach-the-prediction) · [Changing the deadline](#does-the-choice-actually-need-the-deadline) |
| What causes the model to get the sign wrong? | [Short wait after long holds](#when-a-short-wait-follows-a-long-history) · [Changing only the clock at rest](#can-the-clock-alone-reverse-a-prediction-at-rest) · [Matching the internal state](#can-different-histories-reach-the-same-state) |
| Can one network adapt to new devices? | [Twelve measurements](#can-one-trained-transformer-use-twelve-observations-from-a-new-device) · [Intervals in attention](#does-attention-alone-need-a-different-clock) · [Water levels](#can-a-single-shared-encoder-forecast-the-measured-tanks) · [Choosing an order](#choosing-a-program-for-a-device-the-model-has-never-seen) |
| When do the choices transfer? | [405 pairs offline](../results/sweeps/devices.html) · [New response shapes](#does-delayed-onset-itself-explain-the-five-wins) · [One sign](#choosing-one-measurement-for-a-future-question) · [Preference changes](#can-the-model-tell-when-to-switch-inputs) |
| What happens on other instruments? | [Temperatures and pressures](#a-different-result-with-several-changing-inputs) · [Water tracking](#ranking-two-measured-water-responses) |
| What did these experiments cost? | [GPU ledger](../results/telemetry/README.md) · [Interactive breakdown](../results/telemetry/usage.html) · [Matched model costs](#what-did-each-replacement-cost) |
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
| Does the reading have to pass through attention? | [Placement and architecture](#when-to-show-the-model-the-measurement) · [An exponent intervention](#a-small-error-in-the-exponent) |
| Can the model learn the measurement itself? | [Raw channels](#learning-the-measurement-from-two-raw-channels) · [A small intercept](#what-a-small-intercept-costs) · [Initialization](#when-the-easiest-shape-to-fit-is-wrong) · [Model selection](#can-short-validation-pick-the-observation-map) |
| What if the instruments change? | [Additive offset](#switching-the-polarity-before-recording) · [Known calibration times](#relearning-monotone-sensor-scales) · [A marginal signal](#when-one-channel-carries-the-signal) · [Unknown calibration times](hidden_changes.md) |
| Can a fitted measurement survive recalibration? | [Interaction replication](#learning-interactions-under-changes-to-sensor-scales) · [Long records](#balance-at-acquisition) · [Hidden change times](#without-change-locations) · [Learning the law and clock](learning_changes.md) |
| How much nonlinear feedback is necessary? | [Interaction order](order_filter.md) · [Leading coefficient](order_constant.md) · [All short sequences](#how-well-could-any-linear-memory-have-done) · [Prior work](clock_related.md) |
| What can short data establish about a long prediction? | [Transfer from two grids](clock_certificate.md) · [Validation sample size](short_validation.md) · [Designing the training clocks](extrapolation_design.md) |
| Can the same model learn two very different clocks? | [Reference duration](#a-different-reference-duration-in-exactly-the-same-model) · [Short validation](#choosing-a-filter-without-looking-at-long-records) · [Changing input scales](#when-each-input-channel-changes-calibration) |
| Which data break a timing ambiguity? | [Training intervals](#how-far-can-a-better-model-get-with-the-same-two-durations) · [Independent test on 256 sensors](#the-independent-test-on-256-sensors) · [Unlabelled target histories](#when-earlier-unlabelled-records-are-available) · [Learning rates](target_repeats.md) |
| Does the optimization effect generalize? | [96 new sensor laws](#changing-the-reference-on-96-new-sensors) · [Corrected controls](#two-controls-at-the-wrong-reference) · [One-parameter refit](#what-repairing-one-parameter-can-do) |
| What if the detector response is unknown? | [Whole and fractional iterations](unknown_link.md) · [Near alignment](near_alignment.md) · [A million labels](#a-million-labels-at-the-wrong-intervals) · [Random spacing](random_spacing.md) · [Finite accuracy](#testing-three-training-designs) |
| Which durations can a fit certify? | [Learned time coordinate](#learning-a-change-of-time-between-two-fitted-functions) · [Frequency criterion](duration_spectrum.md) · [Unequal steps](unequal_durations.md) · [One extra duration](frequency_design.md) · [128 new systems](#which-extra-duration-should-we-measure) |
| Which times identify a general flow? | [Full-state transfer](#predicting-a-new-time-with-an-ordinary-flow) · [Sampling design](flow_design.md) · [Noisy observations](#noisy-transitions-and-the-choice-of-design) · [512 draws](#testing-the-worst-case-prediction-against-noisy-training) |
| What changes when we integrate in learned coordinates? | [A paired ambiguity](#learning-from-two-identical-training-worlds) · [Matched solvers](orbit_integrators.md) · [8,448 fits](#when-the-same-equations-learn-different-motion) · [Reverse lookup](#a-shorter-prediction-from-an-observed-forward-step) |
| How can the solver itself introduce an error? | [Numerical resonance](#a-wrong-answer-at-a-time-of-perfect-cancellation) · [Sharp rates](solver_transfer.md) · [Solver literature](solver_related.md) |
| When does changing solvers help? | [Training or deployment](#changing-the-solver-before-and-after-training) · [New equations](#a-test-in-physical-coordinates) |
| How can a long observation support a shorter forecast? | [Unknown velocity](#learning-physical-motion-from-longer-observations) · [One optical projection](#one-scalar-from-a-measured-rotation) · [Independent summaries](rotation_order.md) |
| What persists in a new model of physics? | [Frozen velocities](#changing-the-physical-solver-after-fitting) · [Calibration after compression](#calibrating-motion-after-compression) · [Nine numbers](#testing-how-to-spend-nine-numbers) |
| How much can a single late reading tell us? | [Fitting the field](#fitting-the-field-from-late-measurements) · [Recovery equation](endpoint_identity.md) · [Forecast risk](endpoint_rates.md) · [Testing](endpoint_validation.md) · [Model choice](endpoint_selection.md) |
| What can a single sensor learn? | [Two hidden choices](#learning-from-a-sensor-that-sees-one-coordinate) · [20 architectures](#what-the-architecture-learned) · [Probe failures](#checks-and-disqualifications) |
| Can a single scalar after one command teach a switch? | [Model comparison](#learning-a-new-command-order-from-one-final-reading) · [Unknown sensor](endpoint_sensor.md) · [Which motion it can see](readout_rank.md) · [Training-only fit](readout_identification.md) · [A fixed budget](#spending-a-fixed-number-of-scalar-readings) |
| What survives changing the estimation method? | [Lifting the motion assumptions](#which-motion-assumptions-did-the-recovery-need) · [Same physical cell](#copying-the-estimated-motion-into-an-unchanged-model) · [Penalty for one trajectory](readout_invariants.md) |
| How much space does an uncertain velocity need? | [Sharp memory rates](readout_memory.md) · [Two readouts](#approximating-the-mean-and-predicting-the-world) · [Optimized weights](#when-a-weighted-average-competes-with-interpolation) |
| Which model component needs the command history? | [18 architectures](#keeping-a-physical-state-through-a-switch) · [Controller interventions](#giving-the-controller-just-one-command) · [Estimating the sensor shift](#removing-the-controller-after-fitting) · [Changing how we fit the field](#fitting-the-same-106-parameters-from-the-same-labels) |
| Would the same intervention fix an ordinary Transformer? | [4,672 saved models](#hiding-the-switch-inside-a-direct-transformer) |
| How much is norm preservation worth? | [Orthogonal updates](#keeping-the-recurrent-state-orthogonal) · [Switch coverage](switch_orders.md) · [Scalar reset design](switch_resets.md) · [Linear estimation](switch_fit.md) |
| How much initial variation is needed? | [Fixed starts](switch_scalar.md) · [Partial starts](switch_partial.md) · [A fractional law](switch_odd.md) · [Unequal speeds](switch_multiscale.md) |
| Can we choose the next command? | [One reading per parameter](switch_active.md) · [Fixed versus adaptive](switch_adaptation.md) · [Which lengths to test](switch_depth.md) · [All 108 hidden pairs](switch_active.md#an-exhaustive-clock-check) · [Equal noisy budgets](#choosing-the-next-measurement) |
| Can we learn a command order from just one other order? | [Matched orders](#when-the-missing-pattern-first-appears) · [Fitting the same physical model](#fitting-the-generators-from-integrated-equations) · [Population test](switch_instance.md) |
| Is the fitting procedure decisive? | [Optimizer comparison](#what-another-optimizer-can-do) · [Noisy proposals](#averaging-before-enforcing-stability) · [Why damping appears](switch_projection.md) · [96 fresh draws](#what-replicated-on-96-fresh-draws) |
| What if the input features are unknown? | [Alignment](switch_encoder.md) · [The missing rotation column](switch_metric.md) · [Statistical rates](switch_smooth.md) · [Repeat counts](switch_repeats.md) · [Two-world experiment](#how-often-to-repeat-a-starting-point) |
| Can we learn the initial coordinates? | [17 architectures](#learning-the-coordinates-of-the-reset) · [Joint estimates](#fitting-the-coordinates-and-motion-together) |
| How far should a forecast be trusted? | [Random shears](mixing.md) · [18 architectures](#random-commands-and-a-single-noisy-reading) · [When to reduce the forecast](#predicting-through-uncertainty) · [Numerical stability](#the-same-path-in-a-different-batch) |
| Can the next command improve the forecast? | [Choosing measurements](#choosing-the-next-command-using-earlier-answers) · [Adaptive bound](mixing_design.md) · [Four directions](#four-directions-and-one-reading) · [Actuator noise](#when-the-apparatus-changes-a-command) |
| How much of a random sequence did the learner use? | [A million fixed features](#what-a-million-features-of-the-start-can-predict) · [Replacing the commands](#holding-the-start-and-question-fixed) · [Interaction order](mixing_interactions.md) |
| What explains the gain from using state? | [Changing the evaluation point](#updating-the-predicted-position-or-changing-the-cell) · [Reducing the network](impact_reduction_pilot.md) · [Unknown motion laws](curves.md) · [Sensitivity and input errors](curves_robust.md) |
| Which word lengths can expose a hidden displacement? | [Exact and stable recovery](count_design.md) · [Noisy measurements](count_noise.md) · [All 255 supports](count_spectrum.md) · [Optimal fractions](count_spectrum.md#if-we-can-choose-fractions-of-the-training-data) · [A matched experiment](#seven-or-eight-tokens-for-the-same-observation) |
| How well can long labels evaluate an unobserved time? | [Shifted weights](#estimating-a-short-step-without-a-velocity-fit) · [Blind selection](#selecting-a-model-without-seeing-any-short-labels) · [Equal budgets](#paying-for-validation-with-training-observations) · [Speed floor](endpoint_speed.md) |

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

## A clock and state feedback in the Transformer

**On one switching system, the advantage is strongest when each long hold must be processed in one update.** A feedback relaxation in the second feedforward slot reduced mean open-loop error from .08056 for the ordinary Transformer to .02788. It beat a GRU replacement, and even a GRU that uses the same exponential dependence on elapsed time. At three updates per hold the ordinary GRU averaged .01003 and feedback .01037. No difference between the latter two cleared our decision rule there.

We [searched three peak learning rates](graft_tuning.md) for each of 24 architectures on four paired draws. All 288 fits qualified. Each model chose .003 on ordinary-duration validation, at the top of the search range. This gives a shared rate with no guarantee of optimal tuning. We then drew [24 fresh paired training and evaluation seeds](graft_replication.md). All 576 new fits passed ID at the first attempt and replay exactly matched **56,623,104** scalar predictions. The simulation law had been used before. This tests replication on new examples of a known problem.

| Second feedforward sublayer unless indicated | Parameters | Ordinary | Mild | Longer | Longer, three updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | 84,097 | .01267 | .03691 | .08056 | .03215 |
| SwiGLU, elapsed time only | 84,097 | .01274 | .03738 | .08188 | .03340 |
| SwiGLU, timed carry | 84,097 | .00673 | .02834 | .07696 | .01887 |
| SwiGLU, timed carry with feedback | 84,097 | .00669 | .02619 | .06492 | .01672 |
| CfC | 84,097 | .00560 | .03041 | .07440 | .01146 |
| GRU | 84,161 | .00401 | .02911 | .06570 | .01003 |
| GRU with power gate | 84,161 | .00344 | .01427 | .03379 | .00934 |
| GRU with odds gate | 84,161 | .00351 | .01486 | .03439 | .00912 |
| Timed affine | 84,033 | .00510 | .02166 | .05392 | .01369 |
| Feedback, fixed interval in gate | 84,001 | .00423 | .02526 | .05319 | .00995 |
| Timed feedback | 84,001 | .00355 | .01294 | .02788 | .01037 |
| Low-rank feedback | 83,961 | .00335 | .01185 | .02709 | .00946 |
| Two-stage, both blocks | 83,969 | .00462 | .01539 | .03184 | .01225 |

All models have two causal attention blocks of width 64 and four heads. They receive elapsed time in their inputs and multiply the output residual by duration. Training intervals range from .15 to .35. Mild holds last .40–.50 and longer holds .55–.65. After the initial observation the model supplies its own predicted sensor readings. All three updates score the original physical endpoints and receive no additional measurements. Each row averages 24 per-seed RMSEs. Every long-hold seed has 256 paths and 24 endpoints per path.

![Paired RMSE reductions from clock, feedback and placement interventions](../results/sweeps/graft.png)

* **Direct comparison.** Feedback reduced long-hold error by .05267 with paired 95% interval [.04612, .05922] versus SwiGLU, .03782 [.03115, .04450] versus GRU and .02603 [.02236, .02971] versus affine. It won 24/24 on each, with Holm-adjusted two-sided sign probability .000263 across all 2,208 planned tests. Relative to affine, the improvement after subtracting the ordinary-duration gap was .02448 [.02080, .02817]. Both parts of the primary test passed.
* **Clock control.** Against the power GRU, feedback reduced mean long-hold error by .00591 [.00377, .00805], 22/24 wins, adjusted probability .02799, and the improvement survived subtracting the ordinary gap. Against the odds GRU, the mean reduction was .00651 but 20/24 wins did not suffice (adjusted probability .874). The low-rank variant had the lowest mean. Its difference from full feedback was .00079 [−.00084, .00242]. No unique winner follows.
* **Same SwiGLU weights.** The [new intervention](../grafts/__init__.py) uses the same initial weights and exact nominal first-step map. Simply putting time into the feedforward gate gave 11/24 wins. Adding the previous state's hyperbolic tangent to the gate of timed carry reduced long-hold error by .01204 [.00881, .01527], 24/24 wins and adjusted probability .000263. The gain over timed carry survived subtracting ID. Against plain SwiGLU the timed feedback version improved absolute error but its advantage after ID adjustment did not qualify. It also remained much worse than the larger recurrent change at almost the same parameter count.

The feedback and affine cells differ in how their coefficient networks are wired. The parameter-matched SwiGLU experiment isolates an additional state-dependent rate in a second design. No broad advantage follows for every liquid cell. In particular the standard CfC did not clear the long-hold comparison with SwiGLU. Subdivision changes computational cost, so [cached rollout timing](graft_timing.md) and [tests on different systems](plant_pilot.md) address separate questions.

[Learning-rate decisions](../results/sweeps/graft_tuning.csv) · [All 24 means](../results/sweeps/graft_means.csv) · [All 576 fits](../results/sweeps/graft_fits.csv) · [All 2,208 contrasts](../results/sweeps/graft_contrasts.csv) · [All 1,478 positive or negative decisions are in the direction column](../scripts/graft_replication.py) · [Study receipt](../results/sweeps/graft_rep_high/ml2.json)

### Two updates can beat three

On the original switching simulation **all 168 fitted models had lower error with two updates per hold than with three**. The comparison uses the same weights, durations, commands, starting measurements and physical endpoints. Two equal steps per long hold give individual durations .275–.325. Three give .183–.217. Both subdivisions bring the interval into the training range. Taking more steps also increases the length of the attention history and the number of times the model feeds back its own output.

![Timing and error at one, two and three updates](../results/sweeps/graft_cost.png)

| Feedforward sublayer | One update | Two | Three | Time, one | Time, two | Time, three |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | .08056 | .02740 | .03215 | 6.93 | 13.83 | 20.65 |
| GRU | .06570 | .00815 | .01003 | 7.71 | 15.31 | 22.80 |
| Timed affine | .05392 | .01135 | .01369 | 7.92 | 15.68 | 23.58 |
| Two-stage, last | .04872 | .01007 | .01291 | 8.86 | 17.61 | 26.34 |
| Two-stage, both | .03184 | .01037 | .01225 | 10.49 | 20.98 | 31.27 |
| Timed feedback | .02788 | .00726 | .01037 | 8.08 | 16.13 | 23.99 |
| Low-rank feedback | .02709 | .00685 | .00946 | 8.29 | 16.49 | 24.63 |

Times are milliseconds for a full 24-command rollout, batch of 128 on an RTX PRO 6000 Blackwell, with keys, values and recurrent state cached. Each entry averages 24 per-model medians, seven timed rounds after two warmups. Mean RMSE uses all 256 paths per seed. For one path, one feedback update per command cost 7.29 ms versus 12.37 ms for two SwiGLU updates. Maximum discrepancies from prefix recomputation and from changing batch size were $9.09\times10^{-7}$ and $3.28\times10^{-7}$ respectively.

At batch size 128, taking one feedback update instead of two SwiGLU updates saved **5.75 ms** on average and was faster on every draw. Mean error increased by .00048, paired 95% interval [−.00101, .00197]. This does not establish equivalence. At two updates the ordinary GRU came within .00088 of feedback and was .82 ms faster. The previous one-update error gap was .03782. A fair comparison needs both the desired accuracy and the available time. Rankings may change with a different implementation or device.

The one- and three-update results were known when this [descriptive study](graft_timing.md) was planned. [Every timing round and parent trial](../results/sweeps/graft_timing/scores.csv) · [Pooled times, memory and errors](../results/sweeps/graft_timing/means.csv) · [Verification and private archive receipt](../results/sweeps/graft_timing/ml2.json)

## Can independent clocks remember a peak?

Think of a mechanism with clearance. A brief push can change its position. An arbitrarily long sequence of smaller pushes can leave that position unchanged. Learn to follow the position, including when the direction reverses. The question is whether the per-channel rate has to consult the stored position.

For the idealized task [the best uniform error with $d$ independent input-only relaxation channels is exactly $1/[2(d+1)]$](peak_bound.md). The channels can even close completely. This allows a fixed window of context for each gate, arbitrary functions of that context and a continuous decoder. The proof uses a sequence of successively smaller pulses. A new maximum can be distinguished in the long-hold limit only if at least one channel starts writing at that level for the first time. A bank of threshold switches achieves the matching upper bound, including under reversals.

With a single state-dependent rate a scalar can stop anywhere inside an interval. The exact flow gives a uniform error at most $e^{-T/2}$ when every hold lasts at least $T$. In a separate [finite test](../results/sweeps/peak_finite.csv), with one perturbation up to 1/64 per normalized channel at readout, eight input-only channels must incur at least .05555 worst-case error. A specified liquid channel at duration 16 stays below .015961. This construction gives an existence result. Instantaneous clipping also solves the ideal task. The proof does not cover arbitrary GRUs, matrix state updates or global attention. The [learned comparison](peak_pilot.md) includes these alternatives where applicable, short transients, unknown sensor mixing and separate models with and without self-attention.

### Does the rate need to change within a movement?

[The optimum fixed-rate curve](rate_floor.md) is a different comparison from the memory bound. It tests the transient, where instant clipping should fail. An affine system with $d$ states receives a constant command and may choose its best coefficients after seeing all $2d+2$ equally spaced target positions. If the true increases are moments of a positive mixture of more than $d$ exponential relaxations, [we can calculate the smallest possible worst error](../results/sweeps/rate_floor.csv) exactly. We give a matching construction with stable exponential terms. An individual liquid channel with a rate that changes with distance can have infinitely many terms in that mixture.

For one specified liquid movement, the best fixed rate at times 0, 1, 2, 3 misses by .00779 of the full excursion. Move the last two measurements to 4 and 64. The error rises to .04969 with [the same four readings at different times](../results/sweeps/rate_spacing.csv). These bounds allow an affine readout and a free intercept. A nonlinear decoder can change the result. The gap in the equally spaced tests can also be very small with a few fixed rates. The [trained-weight tests](peak_verify.md) distinguish finite examples from claims about all finite command histories.

## Does a steel loop require a changing relaxation rate?

[Protocol](ring_pilot.md) · [All models](../results/sweeps/ring_pilot/means.csv) · [Per fit](../results/sweeps/ring_pilot/fits.csv) · [Per recording](../results/sweeps/ring_pilot/cases.csv) · [Physical controls](../results/sweeps/ring_controls.csv)

In [recorded steel loops](https://zenodo.org/records/17579041), the same magnetic flux can require a different applied field depending on which direction the flux is moving. The most direct test for our simulated actuator result uses only flux and elapsed time. We trained on 42 sinusoidal drives at 50–400 Hz and asked for the field during the second cycle at **10 and 20 Hz**. The table averages four training seeds. The first three columns are RMSE in A/m. The last is absolute error in energy per cycle divided by total absolute measured energy on the six slow drives, using the original dense measurements as reference.

| Time encoding | ID | Slow | 1,000 Hz | Slow work |
|---|---:|---:|---:|---:|
| Ordinary SwiGLU | 7.08 | 50.78 | 54.44 | 44.4% |
| Input-dependent rate | 10.69 | 25.34 | 87.57 | 28.3% |
| Strictly positive rate | 12.19 | 34.36 | 83.81 | 60.7% |
| Rate frozen for each step | 11.92 | 32.09 | 80.21 | 57.9% |
| Adaptive liquid | 10.24 | 13.05 | 70.71 | 9.0% |
| Timed GRU in the same branch | 7.21 | 12.03 | 85.46 | 11.8% |
| Exponential motion toward the nearest edge | 10.89 | 8.83 | 73.22 | 2.7% |
| Instant projection onto a learned interval | 12.65 | 8.51 | 77.45 | 5.1% |
| Fitted stop operators and slope features | 4.92 | 5.77 | 28.89 | 2.8% |

Adaptive beat the first four models on slow field error for every seed. It lost to the timed GRU on three and to each of the next two models on all four. Predicting a curve of zero area on every slow loop costs at least 39.04 A/m. Of the 104 fits using this encoding, 72 went below that limit. Instant projection retains state even though it takes no time to move. The [regression](ring_controls.md) gets an explicit slope and uses known hysteresis features. A good fit needs a way to distinguish direction. The study leaves open whether a continuous change in rate adds anything once that information is available. Adaptive cost 67.2 seconds per fit, compared with 19.8 for Frozen, 24.9 for Instant and 1.9 for ordinary SwiGLU.

All 416 fits passed the ordinary qualification. Adding a backward slope feature gave 21.57 A/m on Slow for Adaptive. With the slope and a clock based on distance traveled in flux, a standalone GRU reached 6.60. With slope and a unit clock, Instant reached 26.82 on the fast drives, close to 26.25 for the combined physical basis. The best settings depend on the direction of extrapolation.

On the 35 modulated drives even the true 32-point field values gave **58.4% error** against the original loop work. This compares with .62% on Slow. The models bunched together near 38 A/m on that panel. A conclusion about energy under modulation needs better resolution. This is one .35 mm specimen. No result here uses the other thickness or the reserved waveforms.

## What remembers the direction of the last movement?

The [reversal pilot](stick_pilot.md) asks what stays put when an actuator reverses and then holds the same setting. We trained on .1–.25 s commands. The primary test pairs opposite histories and scores both short and 128 s final holds. Each condition uses four new simulated devices, 192 paired histories per device and 37 architectures. Slide has a band of stopping positions. Drag slows algebraically as it approaches that band. Delayed adds a sensor after Slide. Drift and Linear allow the initial difference to die out.

**The result depends on what should persist.** A Transformer whose two feedforward layers can stop moving at different positions beat the frozen, always-positive and input-only alternatives on every Drag draw. With the same four devices that inductive bias hurt on Drift. Among the models tested, the most accurate solution on each of the first three tasks dispensed with attention.

Mean terminal RMSE on the four readings per history pair follows. Bold values mark the lowest mean among all 37 models. Costs refer to Drag. Latency is the mean across seeds of the median time for one ordinary 12-token sequence on ML2, in milliseconds.

| Model | Slide | Drag | Delayed | Drift | Linear | Parameters | Fit s | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Interval SwiGLU | .1450 | .1422 | .1457 | .0396 | .0138 | 21,613 | 3.73 | .46 |
| Timed GRU | .1058 | .1051 | .1195 | .0589 | .0175 | 25,837 | 11.73 | 2.19 |
| Full feedback | .0477 | .0514 | .0692 | .1166 | .0154 | 25,677 | 11.66 | 2.03 |
| Adaptive | .0427 | .0335 | .0709 | .0828 | .0145 | 21,613 | 21.82 | 4.63 |
| Frozen | .1407 | .0815 | .1429 | .0277 | .0151 | 21,613 | 9.09 | 1.76 |
| Frozen with four updates | .1282 | .0746 | .1410 | .0293 | .0158 | 21,613 | 22.37 | 4.97 |
| Input only | .0797 | .0519 | .0858 | .0743 | .0114 | 21,613 | 9.05 | 1.74 |
| Always positive | .1422 | .1366 | .1428 | .0162 | .0138 | 21,613 | 22.71 | 4.97 |
| Viscous | .0184 | .0387 | .0312 | .1151 | .0132 | 21,613 | 10.47 | 2.05 |
| Quadratic | .0182 | .0404 | .0317 | .1191 | .0152 | 21,613 | 19.82 | 3.74 |
| Local Viscous | **.0054** | .0442 | **.0260** | .1273 | .0376 | 7,553 | 4.33 | .79 |
| Adaptive bank | .0898 | **.0213** | .1111 | .0649 | .0630 | 128 | 9.13 | 1.89 |
| Last layer positive | .1424 | .1369 | .1432 | **.0136** | .0103 | 21,613 | 13.41 | 2.78 |
| Local affine | .1469 | .1526 | .1487 | .0515 | **.0044** | 7,553 | 2.47 | .30 |

The first ten rows use the same interval attention. Adaptive changes its rate with the state and can stop. In Drag, its ordinary trajectory error was .00794, compared with .00866 for four-step Frozen, .00814 for full feedback and .01108 for timed GRU. Its primary error was below the best possible predictor missing either history, time or their interaction on three devices. All three separately trained rate ablations crossed on zero. The 128-parameter bank using the same Adaptive law crossed on three too. Its ordinary error was higher at .01599. In Slide, the simpler Viscous law matches the generator after correcting the command center. The Viscous branch without attention passed all four tests. The instantaneous physical bank failed the ordinary qualification on all four Delayed devices. Those were the only four ordinary failures among 740 fits.

### Change the time constant without retraining

![Paired changes to Adaptive and the effect of spending up to 2,048 updates on three models trained with four updates](../results/sweeps/stick_motion.png)

We then [held the weights fixed](stick_intervene.md) and intervened only at the last command. In Drag, freezing the initial Adaptive rate in both blocks increased the four-reading error from .03347 to .08240. Removing the stopping band gave .15781. Jumping directly to the asymptotic position kept the long-only error near .04642, but increased the short-only error from .00908 to .04104. All three interventions lost every crossing.

Swapping both incoming recurrent states between opposite histories produced the opposite long prediction exactly in float32 in all 60 model–device combinations tested. On Drag, Adaptive predictions originally differed by .42890 RMS on average. Swapping the first block alone left .28253 RMS to the other prediction, and swapping just the second left .15163. This locates the distinction at that long horizon. The attention stream may still influence the readout of a joint state and predictions at shorter times.

The extra computation matters. The four-step Frozen fit reevaluates its rate at each internal step. Repeating the long command in 512 pieces raised its cost to 2,048 recurrent updates per block on the final command. Drag error dropped from .07455 to **.0328**, with three crossings. The exact Adaptive update needed one transition and had .03347 error. The 512-piece procedure gave .1387 on four-step timed GRU and .1513 on four-step full feedback. Splitting the trained one-step versions gave .1406 and .1402. Those comparisons hold the earlier history fixed. They isolate recurrent computation and do not time a fully expanded Transformer.

This is development evidence for a state-dependent stopping rule and for resolving that rule as motion proceeds. We cannot claim that the Transformer or a particular solver is necessary. We cannot infer a unique physical time constant from the output. See [all seeds](../results/sweeps/stick_pilot/fits.csv), [all means](../results/sweeps/stick_pilot/means.csv), [interventions](../results/sweeps/stick_pilot/intervention_means.csv), [channel states](../results/sweeps/stick_pilot/motion_means.csv) and [replay receipt](../results/sweeps/stick_pilot/ml2.json).

## When an actuator is hidden behind a sensor

Use the [held-duration prediction](held_duration.md) to choose systems in advance. Each of four new draws specifies a plant, an initialization and new histories. Fit a separate model per plant. The [pilot](plant_pilot.md) crossed twenty Transformer variants with four laws and two or three observation schemes. All 800 fits passed the short test. All 48,168,960 predictions reproduced exactly. Here are mean first-channel rollout errors on unfamiliar long holds. Low is better.

| System and observation | SwiGLU | GRU | Timed GRU | Affine | Feedback | Two-stage both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lag, hidden | .1156 | .1317 | .0621 | .0573 | .0498 | .0450 |
| Lag, visible | .0925 | .1288 | .0735 | .0793 | .0757 | .0730 |
| Lag, direct | .0546 | .0646 | .0583 | .0451 | .0544 | .0573 |
| Valve, hidden | .1125 | .1287 | .0592 | .0568 | .0503 | .0374 |
| Valve, visible | .0838 | .1345 | .0768 | .0807 | .0788 | .0754 |
| Valve, direct | .0623 | .0768 | .0706 | .0567 | .0618 | .0561 |
| Exchange, hidden | .1059 | .1392 | .0712 | .0685 | .0674 | .0626 |
| Exchange, visible | .0783 | .1392 | .0973 | .0788 | .0781 | .0931 |
| Spring, hidden | .3044 | .4188 | .2109 | .1083 | .2218 | .0922 |
| Spring, visible | .3280 | .5010 | .3390 | .3129 | .3235 | .1838 |

Feedback reduced mean error relative to SwiGLU by **57% and 55%** when the reading lagged an unseen linear or nonlinear actuator. The same comparison gave 18% and 6% when also learning to predict the actuator, and less than one percent on each direct actuator reading. The direct intervention changes the target. The visible intervention keeps the target for scoring but gives the model a second channel to predict. A more informative training signal can make the joint task harder.

Each preplanned clock intervention beat its corresponding fixed gate on both absolute error and the increase over ID for all three hidden relaxing systems, in the four-seed means. Nevertheless the timed affine cell beat feedback by a factor of two on hidden Spring. When splitting the long holds into two equal parts, plain SwiGLU reached .0415 on hidden Lag and .0402 on hidden Valve, ahead of one-update feedback on each. At the same number of updates, uneven divisions added .0268 and .0264 for SwiGLU compared with .0238 and .0218 for feedback. These are distinct questions from success on one long hold.

This is a four-seed screen. The proposed use is predicting delayed readings under a strict limit on updates. Whether the effect replicates and whether it buys a better [choice of commands](scheduling.md) are separate tests. [Every draw](../results/sweeps/plant_pilot/fits.csv) · [All means](../results/sweeps/plant_pilot/means.csv) · [Replay and archive](../results/sweeps/plant_pilot/ml2.json)

### Do better forecasts change a choice of commands?

The [ordering pilot](schedule_pilot.md) used a new set of four draws and larger models. All 480 first attempts passed the joint validation gate and reproduced all 80,510,976 predictions. Each model picked an order for three commands to hit a requested reading. We tested each possible request separately. Targets and commands were identical within a problem. None of the longer command orders gave exactly tied readings. This measures a decision made with a forecast model, without training a policy.

**On hidden Lag and Valve, two-stage recurrence in both Transformer blocks changed the fraction of requests that came within tolerance from 28% to 54% and from 33% to 58%.** These are four-draw means. Tolerance is 5% of the attainable range. Each row below shows mean absolute error of the chosen order as a fraction of the range. Zero means all choices were perfect.

| Observation on long holds | SwiGLU | GRU | Power GRU | Feedback | Two-stage both | Quadratic filter | Fitted dynamics |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lag, hidden | .2558 | .2767 | .1526 | .1601 | .1028 | .0000 | .0000 |
| Valve, hidden | .2392 | .2986 | .1421 | .1275 | .1004 | .0010 | .0262 |
| Exchange, hidden | .1950 | .2719 | .1363 | .1514 | .1428 | .2530 | .0000 |
| Spring, hidden | .0926 | .1724 | .1769 | .2128 | .0811 | .0028 | .0000 |
| Lag, direct | .0003 | .0009 | .0099 | .0093 | .0138 | .0000 | .0000 |
| Valve, direct | .0020 | .0030 | .0097 | .0072 | .0113 | .0000 | .0132 |

Three qualifications change the interpretation.

* **Extrapolation versus ordinary performance.** On hidden Exchange, feedback reduced long-hold regret relative to SwiGLU by .0436. Its lead on ordinary holds was even larger at .0773. It therefore lost ground with increasing duration, despite having the lower error. On Spring it was much worse, and the sign of the comparison changed between the two exploratory cohorts on forecast error.
* **Cost of a second step.** Splitting just the three longer commands into equal halves without further observation took feedback to .0018 on hidden Lag and .0035 on hidden Valve. Even the ordinary GRU reached .0298 and .0313. The 8-command prefix was unchanged.
* **Appropriate controls.** The [eight-filter regression](scheduling.md#linear-and-quadratic-response-filters) lost on Exchange where it could not change the rate of a previous memory in response to the current mode. The [additional physical model](second_order.md) explicitly allows the mode to change coefficients. It was added after observing the pilot. It used only the first transitions of the training histories, fitted at most four coefficients and knew the form of the equilibrium. Its error on Exchange was below $10^{-8}$ and it chose every order correctly. The same model was less accurate on nonlinear Valve where its assumptions fail. The quadratic regression was strongest there.

These results motivate a narrow claim about how neural predictors use a known time budget. On all four systems there was an established alternative that did better than the one-step feedback Transformer. The [32-draw study](schedule_confirmation.md) was specified before inspecting this pilot and keeps its original hypotheses and baselines.

[All 480 fits](../results/sweeps/schedule_pilot/fits.csv) · [Means on all ten tasks](../results/sweeps/schedule_pilot/means.csv) · [Regression controls](../results/sweeps/schedule_pilot/filters.csv) · [Fitted dynamics](../results/sweeps/schedule_pilot/second_order.csv) · [Verified archive](../results/sweeps/schedule_pilot/ml2.json)

### Holding one response fixed while erasing the memory of earlier commands

The [command memory test](command_memory.md) changed the observed fraction of the delayed signal. On **Keep** the hidden actuator continued to evolve naturally. On **Reset** the hidden state at every switch was replaced by an equilibrium consistent with the same visible reading. The intervention preserves the response of the sensor from rest for every individual command and duration. It changes which histories can precede a switch, so the two trajectories need not have the same distribution. Models were trained separately in each condition.

![All four draws for each sensor mixture, with and without a reset](../results/sweeps/command_memory.png)

| Signal | State at switch | SwiGLU | Feedback | Two-stage in both | Feedback wins | Median reduction |
|---|---|---:|---:|---:|---:|---:|
| Lag, 100% delayed | Keep | .2557 | .0331 | .0306 | 4/4 | 58.3% |
| Lag, 100% delayed | Reset | .0937 | .1005 | .0496 | 1/4 | −7.6% |
| Valve, 100% delayed | Keep | .0908 | .0330 | .0303 | 4/4 | 63.0% |
| Valve, 100% delayed | Reset | .0838 | .0863 | .0490 | 1/4 | −5.6% |
| Lag, 75% delayed | Keep | .0351 | .0299 | .0323 | 3/4 | 13.9% |
| Valve, 75% delayed | Keep | .0394 | .0428 | .0452 | 2/4 | −3.3% |

Errors are means on Longer. A win in this pilot table counts only whether the feedback fit beat the ordinary Transformer on one draw. Percentages use each draw's own SwiGLU denominator. All 816 fits passed both ordinary checks, with exact replays. For fully delayed Lag the .7893 SwiGLU error on draw 74200 dominates the untrimmed mean. Removing that one pair for sensitivity gives .0778 versus .0350 on the other three. All four remain in the study. For the valve, the advantage on the fully delayed sensor fell from .0578 to −.0025 under reset. The same comparison after subtracting ordinary error went from .0510 to −.0021. On both laws the effect of the intervention had the predicted sign on all four draws for raw, scale-adjusted and excess error.

Several details argue against a simple memory slogan. At the 75% mixture the gain after subtracting the ordinary gap was only .0005 on Lag and −.0071 on Valve. The actuator is still hidden. At the exact cancellation of the hidden term (50% on Lag), feedback gave .0242 against .0167. Two-stage remained useful at full delay even **after reset**. Time-dependent response inside a single hold and memory across switches can matter separately. Additional substeps on Reset can be hard because training almost never repeats the previous continuous command, while splitting one hold does so every time.

The [next rule](response_rule.md) makes a concrete prediction from ordinary training histories alone. Fit a linear filter on the command sequence. Choose feedback only if the previous command has at least a 25% stronger effect than the current command and there is little reversal in the remaining tail. The precise test uses a strict inequality. On the 768 [prospective choices](../results/sweeps/response_predictions.csv), this selects feedback for all 64 Keep 95 cases but only one of 64 Keep 85 cases. These predictions were fixed before training. They can be wrong even if feedback has a lower overall mean.

**A separate check of what the rule measures.** On the 512 linear cases we can [integrate the response over the training intervals](response_identity.md) and calculate the sixteen command coefficients from the underlying equations. This independent calculation gives the same architecture choice as the training records in all 512. The largest absolute coefficient error was .00414. The nonlinear Valve cases remain outside the calculation. Agreement checks the measurement. Only later performance comparisons can show whether to act on it.

[All seed results](../results/sweeps/memory_pilot/fits.csv) · [All means](../results/sweeps/memory_pilot/means.csv) · [Pilot filter coefficients](../results/sweeps/response_pilots.csv) · [Calculated responses](../results/sweeps/response_identity.csv)

## Which delayed readings benefit on new systems?

**Before training, we predicted a benefit on three types of hidden sensor. Timed feedback beat the ordinary Transformer on every new draw of each type.** When training also exposed the actuator, the mean advantage went away in all three. The difference between those two observation schemes passed both predeclared forecast tests on each law. What the model observes changes the answer even on the same system.

[Prediction](held_duration.md) · [Systems](plant_pilot.md) · [Confirmation design](schedule_confirmation.md) · [First 16 draws](../results/sweeps/schedule_confirm_a/fits.csv) · [Last 16 draws](../results/sweeps/schedule_confirm_b/fits.csv) · [Means](../results/sweeps/schedule_means.csv) · [All tests](../results/sweeps/schedule_contrasts.csv)

![Forecasting and choosing an order on all ten designs](../results/sweeps/schedule_map.png)

Across 32 new draws and ten observation designs, all 5,760 fits passed both ordinary accuracy checks. All 966,131,712 saved prediction values reproduced exactly. Each Transformer learned to predict one system for 768 updates at width 48. All 18 variants got the command, duration, past readings and any relevant mode. For each test path we provided just the initial measurement and the future commands. Each long command of .56–.64 time units calls the model once. Training holds lasted .175–.325.

| System and channel | Ordinary SwiGLU | Ordinary feedback | Longer SwiGLU | Longer feedback | Longer power GRU | Longer two-stage both |
|---|---:|---:|---:|---:|---:|---:|
| Lag, hidden | .0139 | .0046 | .1005 | .0419 | .0482 | .0354 |
| Valve, hidden | .0135 | .0047 | .1264 | .0434 | .0482 | .0380 |
| Exchange, hidden | .0151 | .0059 | .0723 | .0362 | .0410 | .0364 |
| Lag, visible | .0042 | .0045 | .0384 | .0409 | .0533 | .0442 |
| Valve, visible | .0046 | .0050 | .0389 | .0438 | .0536 | .0462 |
| Exchange, visible | .0050 | .0061 | .0373 | .0412 | .0510 | .0533 |
| Lag, direct | .0029 | .0043 | .0223 | .0300 | .0386 | .0419 |
| Valve, direct | .0040 | .0050 | .0311 | .0372 | .0424 | .0455 |
| Spring, hidden | .0208 | .0100 | .2119 | .2785 | .2101 | .0845 |
| Spring, visible | .0069 | .0088 | .1326 | .2161 | .2154 | .1711 |

Mean first-channel rollout RMSE, lower is better. Hidden gives the sensor. Visible supplies both channels during training and requires both to be predicted in rollout. Direct measures the actuator alone, changing the target. Only the hidden versus direct interactions divide errors by signal RMS. Spring can overshoot and reverse. One draw includes fresh system parameters, initialization, training and evaluation examples. Conditions within a draw are dependent. The test has 32 independent draws per law.

### What the confirmation establishes

* **Forecasting.** Compared with SwiGLU, timed feedback reduced mean long-interval error by **58.3%, 65.7% and 50.0%** on hidden Lag, Valve and Exchange. The paired mean reductions and ordinary 95% Student intervals were .05863 [.05067, .06659], .08307 [.02342, .14272] and .03617 [.03285, .03950]. After subtracting the corresponding advantages on ordinary durations, the reductions were .04934, .07426 and .02696. Each of the six tests had 32/32 wins and Holm-adjusted two-sided sign probability .00000184. The same six wins held against ordinary GRU and fixed-clock feedback. The latter still received elapsed time in its input.
* **Sensitivity.** Draw 71331 had SwiGLU error 1.01853 on hidden Valve. This inflates the reduction in the mean. Removing each draw in turn gave a range of 55.3–66.7% for Valve, 57.5–59.2% for Lag and 49.6–51.1% for Exchange. The median reduction relative to each seed's own SwiGLU error was 56.8%, 55.7% and 53.8% respectively. These are descriptive checks added after seeing the results. We retained every draw in every test.
* **Localization.** The drop in benefit from hidden to visible was .06104, .08805 and .04012 RMSE. After subtracting the ordinary gap it was .05142, .07883 and .02976. All six passed, as did both measures against the direct reading for Lag and Valve. The visible means favored SwiGLU, but the visible comparisons alone did not establish a reversal. The direct Lag reversal did pass. The joint training target changes, so this does not isolate how much history a predictor needs.
* **Mechanism.** Feedback beat the timed affine cell by .02099 on Exchange with 31 wins, adjusted probability .000051. The advantage after subtracting the ordinary gap also passed. Neither Lag nor Valve cleared this comparison. Against a GRU whose retention is raised to elapsed time, feedback won 22, 21 and 19 draws. None qualified. The same-weight feedback intervention in SwiGLU failed to separate from timed carry on these three laws. A clock in the recurrence is better supported than a unique benefit from nonlinear state feedback.
* **When subdivision is affordable.** Two equal updates of plain SwiGLU reached .0296, .0315 and .0352. Each is below the corresponding mean for a single feedback update. At two updates each, feedback reached .0100, .0102 and .0123. Its absolute advantage over SwiGLU passed on Equal, while its change from Equal to Uneven did not. The clock and the number of model calls matter separately. Actual training costs differ at equal update counts. See the [extra training comparison](training_budget.md).

Of 3,960 comparisons, 667 passed in the stated direction and 437 in reverse. This count includes correlated tests of severity, controls and interactions. For a within-task forecast difference we required successful ordinary checks, adjusted probability at most .05, a strict majority, a paired mean interval excluding zero in the same direction, .001 absolute change and 10% of the worse mean. The plotted filled points also require success on the change from ordinary duration. Bars show unadjusted intervals.

### Does the forecast gain survive more training?

**Yes on the same three hidden systems.** The feedback Transformer trained for 768 updates. Both baseline Transformers trained for 2,688. We tried two ways to spend the extra updates, repeating the same 24,576 histories or adding new short histories from the same device. Across these three systems the SwiGLU fits took 97.5–101.6% of the feedback training time and the GRU fits took 108.7–113.6%. Every model still had one call per command at test time.

[Design](training_budget.md) · [Forecast and regret means](../results/sweeps/budget_means.csv) · [Time ratios](../results/sweeps/budget_timing.csv) · [All 3,192 tests](../results/sweeps/budget_contrasts.csv) · [Joint decisions](../results/sweeps/budget_outcomes.csv) · [Input verification](../results/sweeps/budget_inputs.json)

| Long-hold RMSE | Feedback | SwiGLU repeated | SwiGLU extra | GRU repeated | GRU extra | Reduction vs better GRU |
|---|---:|---:|---:|---:|---:|---:|
| Lag, hidden | .0419 | .1517 | .1384 | .0743 | .0741 | 43.5% |
| Valve, hidden | .0434 | .2043 | .1956 | .0744 | .0742 | 41.6% |
| Exchange, hidden | .0362 | .0675 | .0680 | .0583 | .0580 | 37.7% |
| Spring, hidden | .2785 | .5570 | .5577 | .2407 | .2406 | −15.7% |

The first three rows each passed all eight comparisons against these controls. These are four comparisons of error on long holds and four after subtracting the ordinary error gap. The smallest win count was 30 of 32, with Holm-adjusted sign probabilities at most .000506. All eight hidden-versus-visible forecast contrasts per law passed too. Both direct systems favored both longer-trained controls over the feedback graft. The choice of sensors, supervision and targets changes with these comparisons. The timed GRU from the original study remains competitive.

![Ratios of long-hold errors after increasing the training budgets](../results/sweeps/budget_forecasts.png)

The two-stage Transformer had a separate group of baselines trained 1,920 steps. At matched training times it passed against both controls on hidden Exchange and Spring. The Lag GRUs exceeded the time tolerance. On hidden Valve the two-stage advantage over SwiGLU passed only two of the four required tests. No graft beat both longer-trained baselines on the joint command-order criterion in any design. Longer training improved some models and hurt others. In particular the ordinary Transformer's mean hidden Valve error rose from .1264 to .1956 with extra examples. This experiment tests one fixed optimization schedule for each training length.

All 2,560 extra fits passed the ordinary gate and the two GPU replays reproduced 429,391,872 values exactly. The 32 paired draws and test cases come from the same studies above. This is a sensitivity test on those draws. We checked all training prefixes, extra data and evaluation sets on ML2 before inspecting either budget. Of 80 task-specific time ratios, 75 fell in [.85, 1.15]. All 3,192 new contrasts were corrected together. The [forecast and decision summary](../results/sweeps/budget_outcomes.csv) counts joint advantages over one baseline family in 13 of 80 cells and advantages for those baselines in 21. This count mixes related questions. Use the task-specific results above for interpretation.

### What did each replacement cost?

Pool the two Schedule cohorts. Each row covers the same 320 fits and 188,743,680 training tokens. The six rows had identical forward matrix operation counts on each task (2.442–2.449 million per ordinary example). Parameter counts span 47,569–47,858. These similarities do not constrain the runtime of a Python loop, a parallel scan or a fused GRU.

| Transformer sublayer | Mean training seconds per fit | Median forward ms | Peak MiB | Trial GPU-hours |
|---|---:|---:|---:|---:|
| SwiGLU | 1.660 | .304 | 82.9 | .169 |
| GRU | 1.860 | .357 | 103.9 | .191 |
| Timed affine | 3.842 | 1.173 | 81.5 | .390 |
| Two-stage both | 4.217 | 1.307 | 82.9 | .433 |
| Timed GRU | 5.866 | 1.889 | 81.5 | .593 |
| Feedback | 5.885 | 1.729 | 81.5 | .591 |

Forward time is the median of per-trial medians on one full ordinary example. The maximum allocation includes evaluation. Trial GPU-hours sum each attempt's full timer, including evaluation. The [compute ledger](../results/telemetry/usage.html) accounts separately for verification. The [raw trial tables for A](../results/sweeps/schedule_confirm_a/report/attempts.csv) and [B](../results/sweeps/schedule_confirm_b/report/attempts.csv) give the individual costs. Only supported forward operations enter the counts. The measured training time ratio of 3.54 between feedback and SwiGLU motivates the [additional training study](training_budget.md).

### Better forecasts and better orders can come apart

After eight ordinary commands, the model had to put three predetermined command levels in the order that came closest to a target. It evaluated all six orders without further observations. Each of the six attainable readings served once as the target. No long-hold targets coincided. We measured absolute error divided by the attainable span, averaged first over 128 problems and all six requests. A tolerance hit was within 5% of that span. The [ordering rule](scheduling.md) uses no reward training.

| Hidden sensor | SwiGLU regret | Feedback regret | Two-stage regret | SwiGLU hit | Feedback hit | Two-stage hit |
|---|---:|---:|---:|---:|---:|---:|
| Lag | .1616 | .1112 | .0794 | 44.3% | 48.5% | 62.6% |
| Valve | .1546 | .1111 | .0854 | 46.2% | 49.1% | 62.2% |
| Exchange | .1987 | .1406 | .1481 | 43.6% | 49.8% | 53.6% |
| Spring | .1020 | .1902 | .0592 | 57.6% | 39.0% | 67.8% |

**The primary decision hypothesis failed.** Feedback won 22, 23 and 27 draws on longer regret versus SwiGLU on the three predicted systems. None passed after correction. Two-stage in both blocks did reduce longer regret, tolerance misses and exact-order misses on each. For example on Valve, it cut regret by .06918 [.05041, .08796], 31/32 wins. After subtracting its ordinary advantage, the reduction fell to .04325 [.02522, .06129], with 28 wins and adjusted probability .05391. The corresponding adjusted probabilities for Lag and Exchange were both 1. On Exchange the mean lead shrank at longer durations. On Spring feedback significantly worsened regret, including after the ordinary adjustment.

There are strong alternatives on these simulators. On hidden Lag and Valve a quadratic regression on filtered commands reached about .0008 and .0070 forecast error and less than .0012 regret. It failed on Exchange, with .2567 regret. A [second-order model](second_order.md) that allows mode-dependent coefficients recovered Lag, Exchange and Spring to below $1.3\times10^{-8}$ mean RMSE and picked every correct order on each. It reached .0270 RMSE and .0248 regret on hidden Valve. These controls use the same training histories and know useful structure about the systems. None of the evidence requires a Transformer to solve these simulators.

[Filters A](../results/sweeps/schedule_confirm_a/filters.csv) · [Filters B](../results/sweeps/schedule_confirm_b/filters.csv) · [Physical controls A](../results/sweeps/schedule_confirm_a/second_order.csv) · [Physical controls B](../results/sweeps/schedule_confirm_b/second_order.csv)

### Which requests benefit from better ordering?

[Try individual examples](../results/sweeps/requests.html) · [Protocol](requests.md) · [Per draw](../results/sweeps/request_scores.csv) · [Means](../results/sweeps/request_means.csv) · [1,220 comparisons](../results/sweeps/request_contrasts.csv)

Now issue an arbitrary request. Charge only the extra error beyond what the best order could have achieved. For one distribution choose uniformly between the minimum and maximum true reading of each case. For another choose uniformly on the same interval [−.3,.3] for every case. The true bounds never go to the model. We integrated over every target between the stated limits on the same cases, before rounding any displayed results.

| Hidden sensor | Request | SwiGLU | Feedback | Two-stage | Two-stage wins on longer | Wins on increase |
|---|---|---:|---:|---:|---:|---:|
| Lag | Within span | .1401 | .1013 | .0715 | 30/32 | 25/32 |
| Valve | Within span | .1352 | .0988 | .0771 | 31/32 | 25/32 |
| Lag | Fixed | .1137 | .0527 | .0350 | 29/32 | 29/32 |
| Valve | Fixed | .1061 | .0545 | .0381 | 30/32 | 30/32 |

At fixed requests the two-stage reduction versus SwiGLU passed both tests on Lag and Valve, with adjusted probabilities .00197 and .000202 respectively. The within-span result passed for longer regret alone. No positive claim independent of the request distribution follows. On the 15 possible action pairs the fraction ranked incorrectly fell from 16.8% to 6.1% on Lag and from 16.2% to 6.2% on Valve. Supplying the true mean of the six readings still left a substantial within-span advantage on both. That last check uses information unavailable to a planner. It suggests better forecasts of *differences* between orders matter.

**Where does the fixed-request advantage come from?** After observing this distinction, we [split the integral](../scripts/request_regions.py) at each true extreme. Only 33.3% and 33.0% of fixed requests fall inside the span for long Lag and Valve. Outside the span the best action simply produces the largest or smallest reading. Those requests account for 72.6% of the reduction on each system, close to their large share of all requests. Inside the span the two-stage advantage contributes another .0216 and .0186 to the whole-distribution reduction. Thus the total can change substantially just by changing how often users ask for extreme readings.

[Contributions for every method and draw](../results/sweeps/request_regions.csv). Each row's inside and outside contributions sum to its fixed regret. Rebuild these diagnostics with the private endpoints and verified filter predictions using `python -m scripts.request_regions`. The [example viewer](../results/sweeps/requests.html) shows the first problem on each draw, with the full span available for selecting a target. Its aggregate bars use all cases within span.

## Can history tell us which way to move?

**One corrective move is a different problem from planning three moves.** On Spring the feedback Transformer made worse open-loop ordering decisions than SwiGLU. When it had eight actual readings and needed a single correction, its error rate was 2.25% against 10.07% for SwiGLU. Here even the latest command was identical across the paired histories. A rule that could not tell those histories apart would have made at least 7.98% errors. Timed GRU reached 2.67% and a fitted equation chose correctly in every case.

[Design and derivation](history_transfer.md) · [Individual scores A](../results/sweeps/history_a_scores.csv) · [Individual scores B](../results/sweeps/history_b_scores.csv) · [Controls](../results/sweeps/history_controls.csv) · [Means](../results/sweeps/history_means.csv) · [4,944 contrasts](../results/sweeps/history_contrasts.csv)

![Two physical spring histories meeting at one reading, with opposite optimal actions and error rates across 32 draws](../results/sweeps/history_choice.png)

The first example requiring different actions on draw 71327 illustrates why. Both histories end at .29725, after a command of .2049 for .2110 time units. Their hidden velocities have opposite signs. The available commands are .04725 and .54725 for .6391 units of time. With negative velocity, raising the setting reaches .37158 and lowering it reaches .11810. With positive velocity, lowering it reaches .22345 and raising it reaches .47694. The objective is to finish close to .29725.

### A matched pair and its limits

For each of the four hidden systems and 32 draws, reuse the 18 trained Transformers. Give them **new** inputs. In each of 128 problems, construct two possible histories ending at one observation. Keep every clock, mode, candidate setting and goal identical. These are paired counterfactuals. Evaluate a corrective move with measured history and no new learning. Changing the observation schedule, the horizon and the decision together precludes attributing their effect to any one of those changes. This is a follow-up on existing networks.

In the primary design, the two most recent commands may differ. In the harder test they differ earlier, and the last command is identical. For each pair and each candidate, even the best forecaster forced to give the same answer to both histories incurs an error. Its optimal answer is the weighted mean of the two true outcomes. Divide each model's RMSE by the corresponding minimum RMSE on that draw. Similarly, choose the better common decision for the pair to get a lower bound on regret or on wrong directions. The bounds can use information unavailable to the model. A model above a bound might still use history.

| Sensor | Last command | Blind minimum | SwiGLU | GRU | Timed GRU | Feedback | Two-stage | Equation | RMSE ratio | After swap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lag | Varies | 27.43% | 12.73% | 8.02% | 3.66% | 4.82% | 5.65% | 0.00% | 0.481 | 1.985 |
| Valve | Varies | 25.64% | 13.90% | 8.96% | 4.01% | 4.91% | 6.14% | 1.41% | 0.486 | 1.980 |
| Exchange | Varies | 21.25% | 17.07% | 9.18% | 6.68% | 6.41% | 8.53% | 0.00% | 0.476 | 1.933 |
| Spring | Varies | 20.18% | 9.56% | 6.07% | 2.56% | 2.28% | 3.04% | 0.00% | 0.372 | 1.953 |
| Lag | Same | 5.54% | 12.12% | 7.86% | 3.55% | 4.43% | 6.20% | 0.00% | 1.622 | 2.096 |
| Valve | Same | 5.42% | 13.85% | 8.95% | 3.74% | 4.74% | 6.13% | 1.25% | 1.634 | 2.101 |
| Exchange | Same | 5.14% | 16.96% | 8.96% | 6.52% | 6.45% | 8.57% | 0.00% | 1.979 | 2.335 |
| Spring | Same | 7.98% | 10.07% | 6.04% | 2.67% | 2.25% | 3.00% | 0.00% | 0.766 | 1.836 |

Mean long-hold results. Percentages count strictly worse choices. The final two columns are forecast error ratios for the feedback Transformer before and after replacing its incoming feedforward state with that of the partner. Two-stage uses both blocks. An entry of 1 in a ratio column would equal the best common prediction.

* **Primary test.** With the last command allowed to differ, feedback beat the blind forecast and regret bounds on all 32 draws each for Lag, Valve and Exchange. Each of these six required tests had an adjusted sign probability below .000003. Against SwiGLU the long-hold reductions in raw RMSE and in regret passed on all three. The corresponding changes from ordinary duration passed on just Exchange for RMSE and on all three for regret. Comparing both decision measures and their changes, only Lag and Exchange passed among the three. SwiGLU also used history, beating the blind RMSE bound on Lag and Valve and the regret bound on all three.
* **Sharing the last command.** The difference between possible outcomes shrinks, improving the bound. On all three primary systems, feedback now failed to beat the blind RMSE and regret bounds. On Spring it still passed both. Its advantage over SwiGLU in wrong directions was 7.82 percentage points [5.66, 9.99], 32/32 wins, adjusted probability below .000003. Subtracting the ordinary advantage left 7.04 points [4.85, 9.24], 28 wins, adjusted probability .000230. Against timed GRU, the difference was .43 points [−.05, .90] with 17 wins. The intervals are unadjusted. Linear filters achieved 1.17% error on this case.
* **Where is the history kept?** Swap only the recurrent state at the final prediction, keeping the original attention history. On the three primary systems with varying last command, feedback lost to its unmodified version 32/32 times on normalized RMSE. Project the difference of the two regular forecasts and the difference after swapping onto the true outcome difference. Half the change gives a signed coefficient for incoming recurrence. Half the sum gives a coefficient for the other history paths. The coefficients were 1.144 versus .191, 1.135 versus .195 and 1.063 versus .175. On Spring with a shared last command they were .873 versus .216. Every one of these comparisons passed. Earlier attention can read previous recurrent outputs. The intervention identifies dependence at the query and can create unusual internal states.
* **What improved?** Error can be split into an error common to the two histories and an error in how far apart their outcomes are. On the three primary systems the common term decreased against SwiGLU, but the error in the difference was numerically larger in all three for feedback. None of the latter changes passed. Two-stage reduced the difference error on Exchange and Spring. Thus the swap reveals a reliance on recurrent memory even where separating the two histories more accurately does not explain the forecast advantage.

On both cohorts the full predictions, swaps and scores replayed exactly in CPU double precision. All 32 draws qualified. The 4,944 tests include every model against the bounds and selected paired contrasts. There were 2,364 positive decisions and 736 in reverse. They share examples and trained weights.

## When the last wait is unusually long

[Protocol](pause_transfer.md) · [Means](../results/sweeps/pause_means.csv) · [All 20,700 tests](../results/sweeps/pause_contrasts.csv) · [First receipt](../results/sweeps/pause_a_receipt.json) · [Second receipt](../results/sweeps/pause_b_receipt.json) · [Fitted controls](../results/sweeps/pause_controls.csv)

We asked whether the result on the paired spring histories would persist when we removed the matching constraint, changed the goal or changed how often measurements arrived. Use the same frozen Schedule fits on **128 new, unpaired histories per training draw**. Eight observed commands from rest, with the last zero, one or eight set to long durations, precede a single decision. Hold uses the same corrective commands as before. Zero uses fixed alternatives −.5 and .5 and aims for zero regardless of the final measurement. We predicted the outcomes of both commands at an ordinary and a long duration. Decisions count errors on each history once. Regret is distance from the target in excess of the best available action. All 1,496 combinations passed the eligibility check on all 32 draws.

**The single correction repeated.** On Spring, Hold after eight ordinary commands, switching from SwiGLU to feedback cut the wrong choice rate from 9.72% to 2.47% at the long horizon. The paired reduction of 7.25 percentage points had a 95% interval of 5.03 to 9.47, with 31 wins and one tie. Ordinary mistakes fell from 1.32% to .46%. Subtracting the ordinary benefit left 6.40 points (4.13 to 8.66). Long regret fell from .00935 to .00052, leaving .00874 benefit after subtracting the ordinary gap. All four tests passed. They also passed on Zero, where long errors fell from 8.76% to 2.20%. The fitted equation made no mistakes. The feedback comparison did not establish the advantage over timed GRU or timed affine. Neither did the original four-test criterion pass against SwiGLU on any other sensor for either goal.

| Spring, Hold after a long query | 0 long waits | 1 long wait | 8 long waits | 8, split last | 8, true midpoint |
|---|---:|---:|---:|---:|---:|
| SwiGLU | 9.72% | 6.86% | 13.01% | 12.13% | 14.79% |
| GRU | 5.64% | 5.64% | 11.91% | 5.69% | 6.47% |
| Timed GRU | 2.17% | 3.61% | 7.01% | 2.71% | 3.17% |
| Timed affine | 4.39% | 5.13% | 7.54% | 3.54% | 4.17% |
| Feedback | 2.47% | 2.81% | 8.06% | 3.61% | 3.91% |
| Two-stage both | 2.78% | 7.47% | 7.81% | 3.42% | 4.00% |
| Linear filters | 1.46% | 1.03% | 2.29% | 2.29% | 2.29% |
| Equation | 0 | 0 | 0 | 0 | 0 |

**Did repeated long waits reduce the advantage?** The required interactions failed. From zero to eight previous long waits, the reduction in wrong directions shrank by 2.29 points (−.20 to 4.79). The advantage in regret *grew* by .00176 in the mean. Neither shift passed. The long comparisons between feedback and SwiGLU alone also failed after eight long waits. Changing the past durations changes the true response. Even the ideal mean distance from the target grew from .0940 to .1444. With eight long waits, feedback had worse mean forecast RMSE than SwiGLU (.1616 vs .1424) while making fewer wrong choices in the mean.

**Can we use the same readings more effectively?** Keep the eight long waits and their measurements fixed. Give the model the last wait in two equal pieces, with its own forecast as the reading at the midpoint. It still gets the true reading at the end. On Spring, Hold, feedback now missed 3.61% instead of 8.06%. Regret fell from .00756 to .00189. Every draw improved on both measures. The paired reduction in mistakes was 4.44 points (3.72 to 5.17). Timed GRU and two-stage both also passed both tests. No gain on both measures followed from replacing the forecast by the true midpoint on these three models. For SwiGLU it made both worse. Splitting the last wait uses another forward pass and changes the attention history.

**How much does the latest measurement matter?** On Zero, the sensor reading is absent from both the goal and command levels. After eight long waits on Spring, using feedback's forecast in place of this measurement raised error from 3.93% to 8.45% and regret from .00321 to .01376. Both passed in favor of measuring the current position. All tests concern one decision at a time. Past commands are assigned externally.

### How does the midpoint reach the prediction?

[Substitution design](splice_transfer.md) · [All means](../results/sweeps/splice_means.csv) · [3,780 comparisons](../results/sweeps/splice_contrasts.csv) · [First receipt](../results/sweeps/splice_a_receipt.json) · [Second receipt](../results/sweeps/splice_b_receipt.json)

![Paired changes after splitting the last wait and the controlled substitution study](../results/sweeps/splice_paths.png)

Use the same weights on 256 **new** histories per draw. Only the Hold problem, with eight long waits before the decision. Split revisits the last wait as two half commands. The reading at their boundary comes from the model's prediction using earlier history alone. Measured retains the original single token. For a final-block recurrent sublayer, $z$ denotes the current residual after attention, $x$ its normalized form and $h$ the recurrent state before the query. Each model sees the original current reading. In State we use $(z,x)$ from Measured and $h$ from Split. In Context we use $(z,x)$ from Split and $h$ from Measured. The head then sees $z+F(x,h,t)$. The crossed representations may be unfamiliar to the network. Earlier attention can influence the recurrent state.

| Spring, timed feedback | Wrong, ordinary | Wrong, long | Regret, long | Outcome RMSE, long |
|---|---:|---:|---:|---:|
| Measured | 10.53% | 7.71% | .00771 | .1621 |
| Split | 3.19% | 3.28% | .00165 | .0680 |
| State | 4.93% | 4.47% | .00259 | .0640 |
| Context | 8.67% | 6.30% | .00567 | .1675 |
| Two internal steps | 7.76% | 8.28% | .00841 | .1103 |
| Linear midpoint | 5.99% | 5.58% | .00378 | .0605 |
| Repeat old reading | 8.14% | 8.68% | .00914 | .1226 |

* **Replication.** Splitting cut long mistakes by 4.43 points (3.77 to 5.10) and long regret by .00607 (.00421 to .00792). Again both improved in 32 of 32 draws. On an ordinary query after the same eight long waits, mistakes fell even further, by 7.35 points. This is evidence about encoding the *preceding* wait. It fails the test for a gain specific to lengthening the final query.
* **Route.** With the original context, changing the state reduced long errors by 3.25 points (2.46 to 4.04). With the split context, it reduced them by 3.02 points (2.36 to 3.67). Both comparisons passed on both decision measures. State alone beat Context alone on regret. Its reduction of 1.83 points in errors was below the 2-point threshold and missed the Holm criterion (25 wins, 3 ties, adjusted probability .218). Thus the specified claim that one route dominates the other failed.
* **Computation.** Halving the internal interval and using the same normalized input twice did reduce forecast RMSE. It did not reduce mistakes or regret. Instead use the mean of the start and end readings, which are already available, as the midpoint. This costs a prefix token and needs access to the recent history. It cut errors by 2.14 points (1.54 to 2.73, adjusted probability .0112) and regret by .00393. The predicted midpoint still beat this alternative on both measures. Repeating the start reading failed. The timed affine sublayer reproduced its original predictions to within $2\cdot10^{-12}$ when given two identical internal half steps, as required algebraically.
* **Controls.** With one token and with Split respectively, long mistakes were 12.10% and 11.80% for SwiGLU, 6.65% and 2.64% for timed GRU, and 6.81% and 3.97% for timed affine. The split gain passed on both decision measures for both recurrent controls. On the other three simulated systems with timed feedback, the forecast RMSE gain from Split passed everywhere but the joint decision criterion passed nowhere. The model can rely on memory without its advantage requiring a particular parameterization of that memory.

A long query can be easier to rank than a short query because the alternatives have more time to separate. Our comparisons of changes across durations preserve the command candidates and compare models within each problem. They cannot treat the absolute difficulty of the two queries as fixed.

## Does the choice actually need the deadline?

[Derivation](horizon.md) · [True choice changes](../results/sweeps/horizon_actions.csv) · [Scores](../results/sweeps/horizon_scores.csv) · [Means](../results/sweeps/horizon_means.csv) · [All 6,696 tests](../results/sweeps/horizon_contrasts.csv) · [Ordering diagnostic](../results/sweeps/horizon_order.csv)

On Spring, the next position for a given command $u$ is $Ay+Bz+(1-A)u$, where $y$ is position and $z$ is velocity in scaled units. Both $B$ and $1-A$ are positive on the tested intervals. For symmetric commands about $y$, the optimal move toward $y$ therefore depends only on the sign of $z$. In 4,096 Pause cases with ordinary histories, 87 had clipped centers. Only eight had a change in the optimal command between deadlines and all eight involved clipping. The observed success at correcting a spring can partly reflect recovery of velocity.

**A different test on the same forecasts.** Offer the fixed settings −.5 and .5. Aiming for zero changes the true answer on 616 of the 4,096 cases. Now vary the target continuously over [−1,1]. The model uses one forecast per setting at each of two equiprobable deadlines and picks the setting closer to the target. A policy forced to choose the same setting at both times, even with perfect knowledge of the outcomes, must make an error on at least one deadline whenever the correct setting changes. This region has probability $W$, half the distance between the two true midpoints clipped to the target range. The two error floors are $W$ for any error and $W/2$ for mean error. Integrate over the target analytically, including possible reversed forecast orders.

![Probability of missing at least one decision and performance relative to both limits](../results/sweeps/horizon_choices.png)

**The primary follow-up passed.** On Spring with an ordinary history, timed feedback made .87% mean errors and 1.72% errors on at least one question versus the limits of 2.98% and 5.96%. The paired reductions were 2.11 points (1.91 to 2.32) and 4.24 points (3.83 to 4.65). Both had 32 wins. Long mistakes fell from 3.27% for SwiGLU to 1.57% for feedback and the increase from short fell by 1.58 points. Both tests passed. Both models also beat the limits. Timed GRU reached 1.40% long error, timed affine 1.12% and two-stage .91%. The stronger comparison to the timed recurrent alternatives failed. On goals requiring a change the feedback model missed at least one decision in 11.98% of cases versus 20.39% for SwiGLU.

**What generalizes?** Over the four systems and three history presentations, timed affine and two-stage in both blocks passed both limits on 12 of 12. Timed feedback, low-rank and timed GRU each passed 11. Fixed-clock feedback passed four, SwiGLU three and GRU two. The fitted equation passed all twelve. None of the eight methods scaling its own short-time displacement by the duration ratio passed both tests anywhere. Even scaling the exact short-time displacement passed nowhere. On the primary case, feedback's own scaling control gave 6.14% long error and 6.25% paired error. The direct forecasts passed against this comparison on long, average and paired errors.

These twelve are correlated conditions on the same weights. They compare each method with a limit. Requiring also a win over SwiGLU on long errors and the increase from ordinary left just three conditions for two-stage and one for feedback. With eight long waits in the history, the largest failures for SwiGLU came when the next wait was **ordinary**. For example on Lag it missed 32.82% of ordinary and 2.78% of long queries. Subtracting its ordinary error gives a negative change despite large absolute errors.

### How much did getting the direction wrong cost?

All four systems respond more to the higher command, but many forecasts reversed that order. After seeing this we [sorted the two predictions](../scripts/horizon_order.py) to give every model that information. This fixes the direction and leaves the predicted midpoint unchanged. We checked the raw and sorted risks independently using only the true and forecast midpoints and the order of the forecasts. No new significance tests. The table concerns eight previous long waits and the original unsplit history.

| System | SwiGLU reversed on short | Reversed on long | Paired error | After sorting | Fixed-choice floor | Timed affine | Two-stage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lag | 31.93% | 0 | 34.60% | 4.16% | 3.04% | 1.38% | 1.54% |
| Valve | 30.59% | 0 | 33.14% | 4.02% | 3.01% | 1.39% | 1.57% |
| Exchange | 23.02% | 0 | 25.07% | 2.86% | 2.40% | 1.10% | 1.23% |
| Spring | 19.41% | 0 | 25.66% | 8.34% | 8.50% | 5.40% | 4.30% |

Sorting eliminated most of the error on the relaxing systems, but the mean paired loss still exceeded the floor there. On Spring, the sorted paired error fell just below its floor. The mean of both errors was still 4.56% versus the limit of 4.25%. The [new-law test](inversion.md) fixes a prediction about reversal on fresh input histories before inspecting any Chain forecast scores.

## Can we tell where feedback helps before training?

[Protocol](response_rule.md) · [Algebra and check](response_identity.md) · [Predictions](../results/sweeps/response_predictions.csv) · [Every decision](../results/sweeps/response_decisions.csv) · [Counts](../results/sweeps/response_confusion.csv) · [All 4,185 contrasts](../results/sweeps/response_contrasts.csv)

For each new system we have ordinary measurements of the effects of independent commands. How much more does the same command matter a step later? Fit a filter on the first 2,048 training paths. Choose feedback if the next effect exceeds 1.25 times the immediate positive effect and the filter has no substantial negative tail. All 768 decisions were saved in advance. Every network in the new 4,608-fit study passed the ordinary check. One draw includes multiple tasks, and the unit for inference is one of 32 paired training draws. The count of correct decisions is descriptive.

![Which feedback gains did the rule find?](../results/sweeps/response_selection.png)

The rule gives a precise but incomplete description. In the six original Schedule conditions it found 96 wins in 96 selections and missed 12. On the 18 new conditions it found **249 wins in 256 selections** and missed **192**. A win required at least 10% and .001 improvement in long-interval RMSE and at least .001 after subtracting the ordinary-interval advantage. On the 85% sensors the mean ratio was just 1.21. That alone accounts for 60 misses. At the difference of stages two and three the long-run response to a constant setting is zero. The rule missed 29 more wins there.

| Geometric mean of long-interval RMSE | Rule | SwiGLU | Feedback | Timed GRU | Timed affine | Two-stage |
|---|---:|---:|---:|---:|---:|---:|
| Schedule, six conditions | .04436 | .06720 | .05021 | .05455 | .05394 | .04256 |
| Chain, all eighteen | .05072 | .07459 | .04456 | .04774 | .04959 | .04034 |
| Twelve Lag and Valve variants | .04593 | .07453 | .03886 | .04308 | .04656 | .04005 |
| Six new three-stage conditions | .06186 | .07473 | .05859 | .05864 | .05625 | .04092 |

**The proposed selection policy failed.** It improved on both constant choices in the first row. On Chain always choosing feedback beat the rule on 30 draws, with an adjusted probability of .00071. Two stages in both blocks beat the rule on all 32 draws of the new three-stage system. Training all eight choices and selecting by ordinary rollout error gave .04281 on Chain. On this panel a practitioner with those resources can improve on the cheap selector.

**The memory prediction held.** In Lag and Valve, resetting the unobserved actuator to the measured reading at every switch preserves the immediate response to a new command from equilibrium. This removes some dependence on earlier commands. The advantage of feedback over ordinary SwiGLU shrank by .0571 [.0347, .0795] and .0790 [.0274, .1306] in long-interval RMSE. Subtracting ordinary performance first gave .0485 [.0260, .0710] and .0707 [.0190, .1225]. All four tests passed, with two-sided adjusted probabilities ≤ .0068. Intervals are paired 95% Student intervals before correction. The analogous comparison with a half reset did not pass. A complete reset also affects correlations in the trajectories.

The third-order law feeds the command through three identical lags. Asking for the first coordinate favored ordinary SwiGLU over two-stage, .0257 to .0605. Asking for the third reversed this comparison, .1615 to .0374. The latter also beat feedback and timed GRU, while its advantage over timed affine did not pass. Asking for the **difference** of the last two gave .0309 for two-stage, .0936 for ordinary SwiGLU, .0513 for feedback, .0449 for timed GRU and .0492 for timed affine. All four two-stage comparisons passed on both long error and growth in error. Changing what a sensor reports can change which sublayer works well, even within a single physical law.

## When will two items reverse order?

[Matched deadlines](deadlines_transfer.md) · [Every mean](../results/sweeps/deadlines_means.csv) · [All 8,880 contrasts](../results/sweeps/deadlines_contrasts.csv)

Two devices with different command histories give identical readings now. Which will read higher after the next wait? Present two versions of the problem with the same future command and identical true readings at the short deadline. In one the answer changes by the long deadline. In the other it stays the same. Any policy using only those common inputs makes 50% mistakes on the balanced long question even if it gets both true short readings. We asked each model for a single forecast per item at each deadline, using the observed history. Ties cost half a mistake. No model saw the other history or the correct short readings.

![Errors on stable and reversing cases across all eight neural predictors and two fitted controls](../results/sweeps/deadlines_rank.png)

**The primary result was negative.** With just the third stage observed, no Transformer passed the five-part decision rule. For example, the two-stage method averaged 13.0% wrong, but it missed 24.6% of reversals against 1.3% of stable cases. It could not clear every corrected comparison over the 32 training draws. With the difference of the last two stages observed, timed affine, feedback and two-stage all cleared the rule. Fitted filters solved all three problems with distinct last commands.

**The mixture of fast and slow readings is different.** On the mean of the first and third stages, feedback was the only neural model passing all five checks. Its long ranking was wrong on 3.00% of reversals and 1.10% of stable pairs. Timed GRU had trouble with reversals (57.8%), timed affine with stable pairs (55.9%). Feedback's overall 2.05% was lower by 26.89 points [20.99, 32.79] and 26.12 points [19.72, 32.53] respectively. Both comparisons passed on long error and the increase over short, as did those against fixed-clock feedback and two-stage. Ordinary SwiGLU averaged 23.10% wrong. Feedback won 24 draws against it, lost seven and tied once. Neither that comparison nor the change from short passed. The result is secondary. Two ordinary-sized updates also brought timed GRU to about 1.4% wrong.

The ranking and the size of the difference tell different stories. Feedback's error on the size of the gap was 1.25 times the RMS true gap, worse in the mean than predicting a tie. When the last historical command was shared, the same model made 41.1% ranking errors on this sensor. However, the mean absolute gap dropped from .0141 to about .0027. Also, in the original construction the sign of the last command difference alone predicts every short ranking on this sensor, and its magnitude is informative about whether a reversal is coming. The model sees one history at a time. A shortcut may still affect its forecast. The experiment separates which inputs suffice for the query, leaving open exactly how a network solves it.

### Can different histories reach the same state?

[Fresh histories](detour_transfer.md) · [Every mean](../results/sweeps/detour_means.csv) · [3,120 tests](../results/sweeps/detour_contrasts.csv)

On the same 32 training draws, generate 128 new pairs of reversals and stable cases per draw. Start with the previous construction but leave more room to vary the commands. Now shrink the command differences about fivefold. Next change only the past by removing the last command difference and compensating for that change with the earlier commands. All three current coordinates of each member are unchanged relative to the second condition. The readings for every possible continuation are therefore the same. Separately, add random changes to all eight earlier settings of each item. Project them onto the null space of the map from commands to final state and scale each to a maximum change of .32. The instrument actually experienced these inputs. Measurements are exact throughout.

| Average sensor, long mistakes | Feedback | Timed GRU | Timed affine | Two-stage | SwiGLU | Linear filters |
|---|---:|---:|---:|---:|---:|---:|
| Large gap | 2.27% | 28.41% | 27.26% | 16.60% | 24.62% | 0% |
| Large gap with random changes | 2.50% | 26.92% | 28.36% | 19.32% | 27.49% | 0% |
| Small gap | 2.70% | 27.93% | 27.03% | 17.16% | 26.37% | 0% |
| Small gap with random changes | 15.61% | 29.79% | 32.67% | 31.27% | 45.12% | .01% |
| Small gap, common final command | 41.64% | 40.30% | 36.98% | 37.95% | 49.58% | 1.67% |
| Same state, random changes to common ending | 37.44% | 35.00% | 39.22% | 40.69% | 51.31% | 1.65% |

The large-gap result held. Feedback passed all five criteria with and without random changes. Both versions retained its advantages over timed GRU, timed affine and two-stage, on long error and the increase from short. It also won on long error against SwiGLU. The corresponding increase from short did not pass. The large and small gaps averaged .0104 and .0020 in absolute value. Changing the scale alone did not show a clear cost.

**Changing the history at fixed physical state did show a cost.** For the small gap, requiring a common ending cost feedback 38.94 percentage points [35.45, 42.44]. Adding the random changes to the original small-gap histories cost 12.92 points [10.53, 15.30]. Both worsened all 32 draws, adjusted probability .00000145 each. With a common ending 43.60% of the individual long choices changed. It missed 82.93% of stable pairs and .34% of reversals. We can rule out the size of the signal alone. We cannot distinguish reliance on the last command from reliance on the earlier compensating changes.

No neural model passed all five checks on Third in any of the six conditions. On Difference, three methods passed with the large gap. No neural method passed on any sensor with a common ending. Both fitted filters passed in all 18 conditions. The test demonstrates why matched signals are important when deciding what a model has learned.

## When a short wait follows a long history

[Prediction and thresholds](inversion.md) · [Means](../results/sweeps/inversion_means.csv) · [5,320 decisions](../results/sweeps/inversion_contrasts.csv) · [First 16 draws](../results/sweeps/inversion_a_scores.csv) · [Second 16 draws](../results/sweeps/inversion_b_scores.csv)

For the same past measurements and one more wait, which command produces a higher reading, −.5 or +.5? All eighteen systems in Chain have a strictly positive response to this change. A rule that always answers +.5 is perfect here. We are testing whether the forecasts of models trained to predict the actual readings respect a physical constraint. Both command forecasts use the true previous readings. The simulations were checked independently for strict positivity. Ties count as violations.

![When an ordinary question causes a sign error](../results/sweeps/sign_return.png)

On the **third stage of the new cascade**, SwiGLU forecasts reversed the command effect in 2,954 of 4,096 cases (72.12%) when the query was back in the training range after eight long waits. With a long query after the same past, this fell to 7.86%. With only one previous long wait, ordinary questions already yielded 33.96% violations. When all durations were ordinary the figure was .78%.

The average physical change on the short query was +.0400. The ordinary Transformer predicted −.0135, with no ties. Feedback made three reversals, two-stage fourteen and timed GRU fifteen. All 32 training draws favored feedback. The gap of 72.05 percentage points had an unadjusted paired 95% interval of 62.16 to 81.93 points and Holm probability .00000248. Even the lowest per-draw SwiGLU violation rate was 11.72%. This was a secondary reading.

| Short query after eight long waits | SwiGLU | SwiGLU, split the last wait | Feedback | Timed GRU | Timed affine | Two-stage |
|---|---:|---:|---:|---:|---:|---:|
| Lag, pure sensor | 22.75% | 4.74% | 0% | 0% | 0% | 0% |
| Valve, pure sensor | 22.39% | 5.42% | 0% | 0% | .05% | 0% |
| Second stage | 11.72% | 1.17% | 0% | 0% | 0% | 0% |
| Third stage | 72.12% | 56.18% | .07% | .37% | 8.54% | .34% |

**The original replication rule failed.** In the first three rows, SwiGLU violated the sign more often than with an ordinary history or a long query, and more often than the four recurrent methods. All six comparisons passed in each row. But their SwiGLU violation rates exceeded 10% in only 19, 19 and 13 of 32 draws. None cleared the corrected test against .10. The split reduced violations in each row. It uses a model estimate of the last midpoint and retains the actual end reading. Reset eliminated the violations entirely on Lag, Valve and Second. The effect of lengthening the past also fell on all three. With 5% of the actuator mixed into the reading, the observed rates on Lag and Valve were just .44% and .88%.

**The sign does not solve target selection.** Ask instead which setting brings the reading closer to a target drawn uniformly from [−1, 1]. On Third, the best policy committed to the same choice at both deadlines gets at least one wrong 3.59% of the time. SwiGLU missed 72.95%. Sorting its forecasts by the known direction of response brought it to 5.10%, still above this limit in the mean. Feedback and timed GRU had 5.19% and 4.43% raw errors. Two-stage reached 2.21%, beating both the paired and average limits on this reading. With only the last previous wait split into two, timed feedback, timed GRU and low-rank feedback each beat both limits across **all 18** readings. The readings share training draws and related mechanisms. We cannot treat them as 18 independent applications.

## Can the clock alone reverse a prediction at rest?

[Protocol](rest_transfer.md) · [Interventions](../scripts/rest_transfer.py) · [Means](../results/sweeps/rest_means.csv) · [All 2,856 comparisons](../results/sweeps/rest_contrasts.csv) · [A](../results/sweeps/rest_a_scores.csv) · [B](../results/sweeps/rest_b_scores.csv)

Give a motionless device only zero commands. Its internal state, the measured response and each command stay exactly zero. Change only the eight durations. Then apply −.5 or +.5 for a common short wait. A higher setting always gives a higher reading. We used the same trained models and 128 fresh problems per training draw. The primary test was fixed on Third after seeing the preceding failure. Eight exact zeros in succession are unusual under the continuous training distribution.

![Interchanging the keys and values of a Transformer with all physical signals at zero](../results/sweeps/rest_keys.png)

On **Third**, the ordinary Transformer reversed the short response after long holds in **4,096 of 4,096** cases, with no ties. Its mean predicted effect was −.0802 against +.0404 physically. It made zero errors without history. With eight ordinary holds it missed 58.15%. Increasing only the last wait brought the figure to 98.71%. With eight long holds and a long query it missed 60.13%. The increase from changing the past eight waits alone was 41.85 percentage points, with a paired 95% interval of [33.50, 50.19], 31 draws worse and one tie. The Holm probability was .00000239.

| Short query from rest | Ordinary past | Long past | Long past split | Replace keys | Replace values | Feedback, long past | Timed GRU, long past | Two-stage, long past |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lag | 0% | 72.17% | .42% | 0% | 100% | 0% | 0% | 0% |
| Valve | .07% | 64.28% | .29% | 0% | 99.56% | 0% | 0% | 0% |
| Second | 0% | 47.02% | .07% | 0% | 96.29% | 0% | 0% | 0% |
| Third | 58.15% | 100% | 83.98% | 8.69% | 100% | .29% | .37% | .78% |

The first five columns use ordinary SwiGLU. Split divides each hold in half and reads a true zero at the midpoint. The primary criterion passed on Third. Feedback, timed GRU, two-stage and timed affine made 12, 15, 32 and 527 mistakes there. They all beat SwiGLU after correction. The design cannot establish a unique advantage of feedback. The full criterion also passed on Lag. Valve and Second showed an increase from lengthening the past but missed the separate test against .10.

**Which part of attention carries the error?** Use the ordinary history to supply selected past keys or values in each of the two blocks. Keep the final token and recompute its path. The two ends of the experiment reproduce the original forecasts. On Third, changing just the first block's past keys reduced violations to 56.52%. Changing just the second block's keys gave 54.10%. Each additional key change taking one of those settings to 8.69% passed the prespecified test ($p=.000274$ and $.000137$ adjusted, respectively). Changing either or both sets of values alone left the error at 100%. The direct jump from neither to both sets of keys is descriptive. Forcing ordinary values along with ordinary keys restored the ordinary 58.15% rate. The tensors interact. Hybrid combinations need not occur naturally and a correct sign does not imply a correct response magnitude. With both sets of keys changed the predicted effect averaged +.0719, still well above the true +.0404.

All 15,872 rows replayed exactly. Of 2,856 paired comparisons, 865 met the full rule in one direction. The independent units for each test are the **32 training draws**.

## Can the simulator result predict a recorded response?

[Split and timings](array_data.md) · [Methods locked before test](array_confirmation.md) · [Full table](../results/sweeps/array_contrasts.csv) · [Fixed regressions](../results/sweeps/array_response_test.csv)

In the [UCI mixture recordings](https://doi.org/10.24432/C5WP4C), a single observation of 16 channels precedes a known change in the settings by twelve seconds. The model must predict each channel at six post-change times. The last fifth of each recording supplies the 64 and 61 test changes. These are two schedules on the same platform. We know the future settings. This tests the ability to forecast the sensor response. It cannot establish an ability to infer the settings.

The training intervals are one, two or three seconds. Longer allows only a single update per six seconds. The physical endpoints and total horizon stay fixed. Each RMSE pools all six endpoints, events and channels standardized on training, then we average over 24 training draws. Changing the design of the time grid does not create new observations.

**The original claim failed.** With one-step training, the model sees the previous true readings at training time and recursively supplies predictions at test time. Every one of the twelve sublayers had worse average Longer error than persistence on both recordings. The best was two-stage in both blocks at .5881 and .5254, against .5761 and .4759 for copying the initial measurement. Full feedback reached .7419 and .7492. Just 85 of the 576 fits passed the joint one-step and path gate.

Training a forecast of the change from the initial vector gives the model the same inputs at training and inference. All direct models receive the current pair of settings and the interval. Elapsed adds cumulative time. Known adds the settings from before the change as well. Each model receives the same fixed-size input, filling unused columns with zero. This intervention changes both how the target is expressed and which information is available during training. The qualification threshold also changes. The same six endpoint errors let us compare the forecasting methods directly.

### The clock is easiest to see inside a two-stage graft

In one design the first recurrent state summarizes command history. A second recurrence sees the current representation and that summary. This pair of [affine updates](../hybrids/cells.py) replaces the feedforward sublayer in **both** attention blocks. To isolate the clock, compare to a twin that substitutes one for the scaled interval inside each update. Both networks can see the actual interval through the original embedding. Neither recurrence makes its own coefficients depend directly on its own previous state.

| Schedule and information | SwiGLU | Feedback | Two stages | Fixed clock twin | Two stages on Regular | Twin on Regular |
|---|---:|---:|---:|---:|---:|---:|
| CO, direct | .4319 | .3992 | **.3454** | .4908 | .3365 | .3397 |
| CO, elapsed | .3602 | .3642 | **.3412** | .4558 | .3313 | .3313 |
| CO, known | .3550 | .3641 | **.3382** | .4529 | .3295 | .3293 |
| Methane, direct | .3626 | .2993 | **.2421** | .4113 | .1935 | .1912 |
| Methane, elapsed | .2316 | .2246 | **.2117** | .3516 | .1889 | .1867 |
| Methane, known | .2343 | .2278 | **.2086** | .3578 | .1786 | .1771 |

The first four numerical columns show Longer. Two stages had the lowest mean among all twelve architectures in each row. The six rows reuse **two** schedule records, and several models are close. A rank alone does not establish a win. The timing comparison is much clearer. At ordinary times the twins differed by at most .0032. At six seconds using the actual interval reduced error by .1146 to .1691. Both the error and increase over Regular favored the clock in **all six comparisons** after correction, retention of every seed and removal of each consecutive eighth of the events in turn. Each contrast favored the clock on at least 23 of 24 seed pairs, with adjusted sign probabilities at most .00492. Substituting logged for nominal times changed the 72 direct-model means by less than .000009.

Against **ordinary SwiGLU** the two-stage result is weaker. At matched inputs without elapsed time it improved both outcomes in all 24 draws on both records. The methane comparisons passed. Two CO SwiGLU fits missed the validation gate, which disqualifies those comparisons. Once given elapsed time the ordinary Transformer closed much of the gap. For example, on methane the separation in means fell from .1205 to .0199. Neither record supported both improvements over this stronger control. Feedback improved absolute error on methane without elapsed time. Its change versus Regular missed the correction at .0563.

![Mean forecast errors over the 24 training draws on both later schedules](../results/sweeps/recordings.png)

Of 1,728 direct fits, 1,700 passed the ordinary validation check. Every forecast of the 2,304 neural fits across both methods replayed exactly. Of [1,896 paired comparisons](../results/sweeps/array_contrasts.csv), 289 passed all requirements in one direction. None of the comparisons of one-step training to direct learning passed, since the one-step fits failed their gate. Their large differences in average errors are descriptive.

**Application check.** The radial regression chosen by validation achieved .3117 and .1185 on the later events. Every neural mean was worse. The gaps to the best direct configuration were .0265 and .0900. Only the latter met the prespecified effect size. The first gap persisted in 23 draws out of 24 and under every one-group omission. Neither neural method had a practical advantage over this fixed-schedule predictor. The recordings test a very particular forecast with known settings and a single change. They do not support a general recommendation to replace a Transformer's feedforward layer.

[One-step fits](../results/sweeps/array_eval/fits.csv) · [Direct fits](../results/sweeps/response_eval/fits.csv) · [Direct means](../results/sweeps/response_eval/means.csv) · [First calibration](array_calibration.md) · [Second calibration](response_calibration.md) · [All hypotheses](array_confirmation.md)

## Can one trained Transformer use twelve observations from a new device?

In the [first calibration experiment](context_pilot.md), one model had to generalize across the devices of a given family. Every training episode used an independently drawn system, for 65,536 systems in all. Each test device had a twin. Both faced the same commands, timings, rates and noise. Only the meaning of a switch differed. The setting that made one actuate quickly made the other actuate slowly. Each returned twelve noisy readings. After restarting the device from rest, the predictor saw new commands, including their durations. It had to forecast twelve readings without seeing any of those outcomes.

If it disregards the calibration, it must issue the same forecast for the twins. Even an oracle given both possible outcomes $a,b$ could then do no better than their midpoint. The RMS of $(a-b)/2$ is an exact lower bound on that model's RMSE over the paired test set. Crossing it establishes useful use of calibration. Missing it can mean poor simulation even if the model uses some information. **Substituting the opposite device's calibration** offers a second check. This swaps the two predictions exactly because every other input agrees.

![First calibration pair and error for every trained model given readings](../results/sweeps/calibration_pairs.png)

### The delay changed whether the models learned from the readings

All **56 of 56** unblinded neural fits crossed the Longer bound on Direct and passed the ordinary error gate. On the three delayed measurements **0 of 168** crossed that bound and **0 of 168** passed the gate. The price of the wrong calibration was .223 to .347 RMSE at Direct. For every delayed fit the magnitude of the change was below .00048. Both explicitly blinded controls respected the lower bound in every condition. None qualified. These counts summarize 14 architectures on four shared training draws per family. They give four independent draws per architecture.

| Longer, mean RMSE | Blind floor | SwiGLU | Feedback | Power GRU | Two stages in both | Nearest of 180 | Informed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | .1858 | .1243 | .0540 | .0429 | .0574 | .0351 | .0070 |
| Lag | .1494 | .1924 | .1667 | .1643 | .1638 | .0308 | .0072 |
| Valve | .1484 | .1898 | .1649 | .1628 | .1627 | .0468 | .0071 |
| Exchange | .1355 | .1706 | .1497 | .1474 | .1480 | .0443 | .0058 |

The [numerical comparisons](context_controls.md) rule out an information deficit as a sufficient explanation. On these same episodes, a fixed menu of 180 systems using the measured calibration picked a good forecast without being told which family it was modeling. The informed estimator also knew the family, parameter distribution and noise scale. It approximated an average over the posterior. It serves as a reference for the cost of lacking that knowledge.

On Lag, feedback reduced mean error from .1924 to .1667 without ever passing the capability test. That distinction matters when interpreting an aggregate win. The four pilot draws test a limited training budget. [Training changes](course_pilot.md) and [learning an explicit basis](context_basis.md) reuse these draws for diagnosis. The [prospective test on combined instruments](blend_forecasts.md) was fixed before reading neural pilot scores.

[All fits](../results/sweeps/context_pilot/fits.csv) · [Means](../results/sweeps/context_pilot/means.csv) · [Calibration estimates](../results/sweeps/context_pilot_controls.csv) · [Related work](context_prior.md)

### The calibration method and the clock solve different problems

On the same four training draws and the same 256 test pairs per draw, make a Transformer predict **sixteen possible response features** from the history of commands alone. For each new device, use twelve earlier measurements to choose a combination. Start the physical system from rest on the new commands and use the same combination to forecast. In [Ridge](context_basis.md) the combination comes from least squares with a fixed ridge penalty. In Match it is a softmax on the calibration errors of sixteen learned trajectories. Both methods learn from errors on future responses of other devices during training. Neither takes a gradient step during the test.

![Paired floor crossings and response errors for five different Transformer sublayers](../results/sweeps/calibration_basis.png)

All **176 Ridge fits** passed the ordinary qualification gate, including the ordinary SwiGLU Transformer. All 132 Ridge fits on the three delayed families beat the blind floor at ordinary and mildly increased durations. At Longer, the ordinary Transformer dropped from 12 of 12 to **0 of 12**. Replacing its feedforward sublayer with a GRU, timed affine update or feedback restored **12 of 12**. CfC qualified in all twelve and beat the floor in eight. With two equal substeps, even ordinary SwiGLU beat the bound in all twelve. Uneven substeps also restored the crossings. This is a boundary on the update budget as well as on the response law. With Match just 7 of 80 fits qualified. Those seven were on Direct.

| Ridge encoder | Ordinary | Longer | Increase | Equal halves | Uneven | Wrong history at Longer | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| SwiGLU | .0484 | .1751 | .1267 | .1053 | .1034 | .3321 | .65 |
| GRU | .0223 | .0893 | .0670 | .0392 | .0541 | .2502 | .76 |
| Power GRU | .0215 | .0604 | .0389 | .0371 | .0484 | .2878 | 1.52 |
| Feedback | .0212 | .0633 | .0421 | .0365 | .0498 | .2918 | 1.46 |
| Fixed-clock feedback | .0230 | .0852 | .0622 | .0402 | .0554 | .2555 | 1.45 |
| Affine | .0292 | .0606 | .0314 | .0520 | .0532 | .3013 | 1.15 |
| Two stages in both blocks | .0211 | **.0434** | .0222 | .0368 | .0386 | .2807 | 1.36 |
| Standalone GRU | .0298 | .1228 | .0930 | .0510 | .0618 | .2770 | .40 |
| Standalone feedback | **.0170** | .0520 | .0350 | **.0294** | **.0379** | .2807 | 1.12 |

Arithmetic means over Lag, Valve and Exchange and four shared draws. Latency averages the median of 25 synchronized measurements of a single ordinary 12-reading calibration and 12-command forecast per trained model on ML2. It includes the readout solve. No claim of equal speed or a direct measurement of the cost of subdivision follows. This table concerns the delayed forecasts. On the direct actuator, affine had .0239 and the two-stage model .0302 at Longer.

The ordinary Transformer **did use the history** even on the failing Longer grid. Substituting the other device's readings took mean error from .1751 to .3321. The mean RMSE of the pair midpoint, .1425, already approached the entire blind bound. The RMSE of the half difference was another .1013. For the two-stage Transformer these components fell to .0338 and .0272. The earlier failures with direct prompting had a different signature, minimal sensitivity to swapping histories.

**Why stop short of a claim specific to liquid dynamics?** The best mean on longer delayed forecasts came from a two-stage cell using two successive affine scans. Its second scan sees the first scan's state. Power GRU and an affine cell tied or edged the single feedback graft in mean error. A standalone feedback network also beat the feedback Transformer. Finally, the fixed bank of 180 simulations reached .0407 on the same twelve delayed comparisons. It lost slightly to the two-stage model on Exchange (.0443 vs .0392) and Valve (.0468 vs .0450), and won on Lag (.0308 vs .0459). The physics-informed estimator was stronger still. A useful property of the learned basis is that the weights of a combination can be negative. The [fresh test on new measurements](blend_forecasts.md) asks when this matters.

[All 256 fits and repeated numerical comparisons](../results/sweeps/context_basis/fits.csv) · [All means](../results/sweeps/context_basis/means.csv) · [Models](../basisfit/__init__.py)

### Does attention alone need a different clock?

[Design and equations](interval_attention.md) · [32 configurations](../configs/context_time.json) · [All draws](../results/sweeps/context_time/fits.csv) · [Means](../results/sweeps/context_time/means.csv)

A command held twice as long is still one token. We changed the distance penalty on attention from a count of positions to the cumulative time between them. The readout is the same Ridge method as before. All 512 fits qualified. The original two models were included as checks. They reproduced all 16 sets of errors per model, including direct observations, exactly. These four training draws per family are the same as those in the two earlier pilots.

![Accuracy and costs of different ways to feed time to a calibrated Transformer](../results/sweeps/calibration_time.png)

**Relative time alone** took ordinary SwiGLU from 0 to 12 of 12 delayed fits below the blind limit at Longer. It reduced mean RMSE from .17510 to .10503. Adding elapsed time as a token feature alone gave .18222. Incorporating how long each command was active, a rest token and a learned rate driven by the command and mode improved the attention-only mean further. With standard contextual keys and values the result was .04440. Using local keys and values gave .05297. With the latter choice, splitting any one command into two identical pieces of different durations preserves contributions to the softmax numerator and denominator at all original endpoints. Observed maximum changes over equal and uneven splits of all commands were below .000002. Exact agreement between subdivisions can accompany less accurate forecasts.

**A second stage matters more here than nonlinear feedback.** With the same command-dependent attention, local keys and values and 48,508 parameters, we tried five replacements in both blocks. The exact nonlinear Warp and the affine control had mean errors .05106 and .05115. Freezing the rate for each command gave .05116. The [two-stage linear system](interval_attention.md) with a known exact solution reached **.03356**. Substituting the end of its first stage for the entire forcing history of the second gave .04054. Calculating the forcing integral exactly also kept individual endpoint changes below .000001 on all four families. These results favor the structure of a delay on this pilot. The informed numerical estimator still reached .00672.

| System | Index SwiGLU | Time bias | Best attention only | Original two-stage | Integrated lag, both blocks | 180 simulations |
|---|---:|---:|---:|---:|---:|---:|
| Exchange | .15300 | .08573 | .03790 | .03915 | .02974 | .04431 |
| Valve | .18648 | .11418 | .04835 | .04500 | .03718 | .04685 |
| Lag | .18584 | .11516 | .04696 | .04592 | .03376 | .03080 |
| Direct | .13929 | .11521 | .02672 | .03020 | .01882 | .03508 |

The attention-only column uses the single configuration with the lowest mean across the three delayed systems. The integrated lag beat it on every draw and also beat the fixed simulation bank on every Exchange, Valve and Direct draw. The bank won every Lag draw. For the delayed systems, one ordinary calibration and forecast took .80 ms for that attention baseline versus 2.30 ms for the integrated lag. The latter took 18.54 s to train versus 7.61 s. Putting the lag in only the last block reached .03471 at 1.58 ms and 13.55 s. These are averages of per-fit medians for inference, means for fitting. Giving the model the other device's calibration raised the both-block error to .28545. The benefit depends on observing the device.

The new [commissioning study](commission.md) uses one shared model and entirely new draws. Its comparison set was fixed in advance. It includes the integrated lag and the local attention control. The stronger contextual attention-only setting above was absent from that list. A [separate follow-up](delayed_attention.md) adds this control along with explicit delay kernels in attention. Both lists were fixed before starting the main fits.

### Forecasting a difference after training on one sensor at a time

[Design](blend_forecasts.md) · [3,072 neural fits and 384 physical controls](../results/sweeps/blend_fits.csv) · [Means](../results/sweeps/blend_means.csv) · [22,896 comparisons](../results/sweeps/blend_contrasts.csv) · [Try a mixture](../results/sweeps/wiring.html)

**A model can learn from individual devices and forecast the difference between two unfamiliar ones.** Each simulated sensor has its own rates. The model gets twelve noisy readings of the combined signal and no separate channel readings. The two devices restart from rest. Given only the new commands through each deadline, forecast twelve future readings. Every command lasts .56 to .64 time units, outside the training range .175 to .325. A separate model is trained for each family on ordinary single devices only.

The key comparison holds the calibration method fixed. A Transformer computes sixteen response features separately for the calibration and the forecast commands. Ridge fits their combination to the twelve measurements. If those readings are $(r_A-r_B)/2$, linearity makes the answer half the difference of the individual predictions. The same holds even for nonlinear devices. Linearity **alone** says nothing about how accurate the difference will be. The earlier individual prediction errors could be large relative to the small difference that remains after subtraction.

![Forecasting an unseen differential response with fixed calibration](../results/sweeps/mixed_sensors.png)

**The winner among learned encoders on the three delayed measurements** used [two stages in both feedforward positions](../hybrids/cells.py). Its first state relaxes toward a learned target. That state together with the current token determines the target and rate of the second relaxation. Both updates use elapsed time. A separate liquid model feeds the previous state into its own rate and target. Both retained attention. The results below are mean RMSEs for half the difference, across 32 new draws. Here Direct names the comparison sensor with no downstream delay.

| Family | Two stages | Ordinary SwiGLU | Timed GRU | Liquid | Affine | Standalone liquid | 180 filters | Known prior | Blind floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exchange | .02196 | .07037 | .02941 | .02967 | .02986 | .02511 | .03223 | .00888 | .09556 |
| Valve | .02659 | .08858 | .03685 | .03718 | .03976 | .03036 | .03784 | .01025 | .10495 |
| Lag | .02622 | .09132 | .03760 | .03795 | .04076 | .03058 | .03431 | .01006 | .10560 |
| Direct | .01671 | .07079 | .02043 | .01890 | .01522 | .01756 | .02576 | .00457 | .13233 |

* **Against alternatives using the same solver.** Across the three delayed systems the two-stage model cut differential error by 69–71% against SwiGLU, 25–30% against timed GRU and 24–32% against 180 fixed physical filters. It won all 32 paired comparisons on each of the three systems against each of these competitors (Holm $p=1.07\times10^{-5}$ for each). Against the filters the mean improvements were .01028, .01126 and .00809. Unadjusted paired 95% intervals were [.00969, .01086], [.01070, .01181] and [.00750, .00868]. The smaller increase in normalized error from single to differential sensing passed against all three competitors on all three systems. Ordinary validation passed in all draws shown. Comparisons share training draws and device banks.
* **Delay matters for which cell to choose.** The two-stage model beat timed affine and liquid feedback on both differential error and its normalized increase for all three delayed systems. With the direct signal, affine had the smallest learned mean and no clear difference from two stages on this endpoint. The standalone liquid model also beat the filters on both measures in each delayed family. Two stages beat the standalone model on absolute error, but the comparison on the normalized increase passed only on Exchange. A solution given the true family, noise and training prior was much better. No unique need for a feedback-dependent time constant follows.
* **What the shift tested.** At the longer holds, two stages beat the calibration-blind bound on individual and differential signals on all four laws. Ordinary SwiGLU beat it on the difference but missed on the three individual delayed signals. On individual devices with unfamiliar rates, two stages still beat the calibration-blind bound. Its lead over the filters disappeared. On Lag, for example, RMSE was .0951 against .0861. On the separate Uneven grid, two stages beat SwiGLU on all four systems, but the change from two equal substeps showed no consistent advantage across delayed systems.
* **Limits of the calibration claim.** In the delayed families, every prompt and soft matching control passed the short-interval validation in at most one draw. This precludes the specified inference against those controls. On Direct, all seven nonblind prompting methods passed validation on every draw. For all seven, Ridge beat the same prompted encoder on both differential measures. Choosing one physical template by matching the past also failed badly on a difference. Its errors were .196, .202, .203 and .226. A candidate set that only represents individual systems has to extrapolate outside the set.
* **Cost.** On Exchange, two stages had 48,400 parameters and trained in 10.29 seconds per fit, versus 48,496 and 6.23 seconds for the calibrated SwiGLU Transformer and 48,544 and 11.84 seconds for the calibrated timed GRU. Mean forward timings were 1.31, .64 and 1.48 ms. Parameter and sample matching leave a compute difference. The two-stage model also changes both feedforward layers, whereas the timed GRU changes one. The [attention controls](#does-attention-alone-need-a-different-clock) used different draws and single devices.

### Can a frozen Transformer use a longer clock?

[Derivation and predictions before testing](folding.md) · [Nine changes to inference](../folding/__init__.py) · [All 2,048 evaluations](../results/sweeps/fold_fits.csv) · [Paired comparisons](../results/sweeps/fold_contrasts.csv) · [Checks on the original weights](../results/sweeps/fold_weights.json)

An ordinary Transformer already trained with the Ridge readout failed to beat the bound for models that ignore calibration when the commands got longer. Repeating every long command as two equal subintervals helped. Can we keep one update per command in both blocks? We froze the previous [32 fits per family and model](blend_forecasts.md), retained their calibration solver, and tested on a new bank of 512 pairs per system. The two members have the same commands and different mappings from settings to rates. Only the twelve calibration measurements distinguish them. As before, we can compute a lower bound on error without measurements from the difference between their true futures.

**Change the clock in two places.** Give each step longer than .325 a count of two. Embed the original command with duration divided by the count. Change each attention block's distance penalty to count both copies of the step, including their combined weight. On the main test every count equals two, so the attention change reduces to doubling the ALiBi slopes. Keep the full duration for scoring. Use only the end representation in each block. Call this rule End. Only the first attention block is exactly equivalent to repetition. The second would see two different representations of a command if it were repeated.

![The same frozen model beats a calibration bound on longer commands. With new rates it remains above the bound on all three delayed systems.](../results/sweeps/frozen_clock.png)

| RMSE on long commands | Exchange | Valve | Lag | Direct |
|---|---:|---:|---:|---:|
| Lower bound without measurements | .1355 | .1485 | .1494 | .1858 |
| Ordinary Transformer | .1584 | .1921 | .1989 | .1354 |
| Duration input only | .1547 | .1835 | .1869 | .1449 |
| Attention only | .1388 | .1669 | .1738 | .1654 |
| Duration and first block | .1338 | .1568 | .1597 | .1102 |
| Duration and last block | .1128 | .1417 | .1448 | .1208 |
| **End** | **.0930** | **.1156** | **.1177** | **.0863** |
| Exact equivalent of repetition | .0925 | .1166 | .1192 | .0853 |
| Trained two-stage Transformer | .0374 | .0445 | .0437 | .0294 |

Relative to the very same weights, End reduced long-step error by **41.3%, 39.8% and 40.8%** on Exchange, Valve and Lag. The absolute paired 95% intervals were .0619–.0689, .0714–.0817 and .0767–.0857. Each test had 32 wins and Holm $p=.0000037$ across 7,936 comparisons. End also improved growth from ordinary durations, beat each of the four partial clock changes and passed both lower-bound tests on all three delayed laws. On the combined difference reading the original model was already below its bound. On Direct it was below both. The new crossing is specific to individual delayed readings on the long schedule. Failure to cross would be inconclusive about use of calibration.

**Is an extra internal state necessary?** We reconstructed both first-block hidden states from one attention row per command and ran the first feedforward layer on each. Using those two states as separate keys and values in block two, the maximum discrepancy from literal repetition was $7.16\times 10^{-7}$ or less. Retaining that extra state, pooling the two or approximating the missing state gave no qualifying advantage over End on the long test. Exact agreement with repetition is a different goal. All nine changes left ID and Equal forecasts within $1.74\times10^{-6}$ of the original. The [44,040,192 numerical checks](../results/sweeps/fold_weights.json) preceded the comparisons.

**Limits.** End lowered error with shifted rates in every family but failed to beat the calibration-free bound there on the three delayed systems. With unequal subdivision (one eighth and seven eighths) it lost to the original on Exchange and gave no qualifying difference elsewhere. Every tested recurrent alternative trained from scratch beat End on long steps in the delayed systems. Two-stage recurrence still beat it by 60–63% and crossed the bound with new rates. The inference change adds no learned parameters. The mean single-example timing rose from about .64 to 1.06 ms on ordinary inputs. This test establishes no speedup. Exact replay covered all 301,989,888 outputs. We varied the original fits on new shared simulations, so the comparisons are conditional on those inputs.

### Can a trained Transformer teach its own new sublayer?

[Pilot design](retrofit.md) · [Related work](retro_related.md) · [27 methods](../results/sweeps/retro_pilot/means.csv) · [Per-draw results](../results/sweeps/retro_pilot/fits.csv) · [Independent checks](../results/sweeps/retro_pilot_check.json)

Freeze every one of the 48,496 weights in a small SwiGLU Transformer that learned the calibration task at intervals of .175 to .325. Add a parallel correction inside each feedforward residual. Initialize its output to zero. Can the model teach the correction itself? We generated 12,288 new sequences of twelve random commands with intervals .35 to .48. The teacher saw each command twice, for half as long each time. Its sixteen output features at the ends of the pairs became targets for the new branch. The student sees one token per command. Neither saw any sensor response during adaptation. Once adapted, the network uses the original twelve calibration readings and the original solver for a new device. All its forecasts for commands in the ordinary duration range use the old model when the whole history stays in range.

**Pilot result.** The timed feedback branch added 2,392 parameters. On the three delayed systems, the original Transformer beat the bound for ignoring calibration in 0 of 24 cases at .56 to .64. With the new branch it beat that bound in **24 of 24**. Error fell by 36.1% on Exchange, 36.6% on Valve and 35.5% on Lag. On Direct the original model was already below its bound and the branch improved it by 32.7%. We used eight previous training draws per law and 128 fresh simulated pairs. The same draw numbers were used across laws. These are exploratory comparisons.

| Mean RMSE across the delayed systems | Two pieces | Four pieces | Eight pieces | New rates at two | Difference at two |
|---|---:|---:|---:|---:|---:|
| Original | .1861 | .3501 | .4934 | .1878 | .0899 |
| Add a linear map | .1214 | .2692 | .4578 | .1388 | .0576 |
| Add a GRU | .1191 | .2860 | .4677 | .1374 | .0562 |
| Add fixed-clock feedback | .1212 | .2914 | .4739 | .1384 | .0564 |
| **Add timed feedback** | **.1190** | **.2757** | **.4621** | **.1368** | **.0557** |
| Add two stages | .1166 | .2659 | .4538 | .1357 | .0549 |
| End, change only the clock | .1131 | .1663 | .2080 | .1304 | .0498 |
| End plus timed feedback | .1135 | .1665 | .2081 | .1331 | .0487 |
| Two stages trained from scratch | .0420 | .0988 | .2386 | .0841 | .0235 |

Each forecast uses **one** token per command. One piece lasts .28 to .32. With timed feedback at the first block only or the last block only, two-piece errors averaged .1217 and .1306 respectively. Each had half the trainable size of the two-branch version. The GRU and linear additions in the table are competitive. The liquid addition took 3.14 seconds of training per trial, and mean timed forward latency rose from .66 to 2.64 ms. For the GRU these figures were 1.28 seconds and 1.34 ms. These times include the short sequences and the original calibration solve during inference.

**A better copy need not be a better forecaster.** With End, the feedback branch reduced discrepancy against the original model on literal repeats on every delayed draw, from .0244 to .0075 on average at two pieces. Forecast error improved on only eight of the 24. At eight pieces, none of the 27 methods beat the bound on any of the four systems in any draw. Yet the two-stage Transformer trained from scratch averaged .0800 across delayed systems if actually given eight updates per command, compared with .2386 at one update. The corresponding ordinary Transformer's repeated forecast averaged .2148. A teacher can itself lose the capability we want to copy.

The 576 adaptations and 288 controls reproduced all 69,009,408 output values exactly. The original weights stayed bit-identical in each student. Among 29,491,200 additional comparisons of the unchanged short inputs with their original forecasts, the largest drift was $1.32\times10^{-6}$ or less. These checks include paths with 12, 24, 48 and 96 query positions.

### A branch learned from repeated commands crosses the calibration bound

[Protocol before confirmation](retro_confirm.md) · [Means](../results/sweeps/retro_means.csv) · [Every fit](../results/sweeps/retro_fits.csv) · [All paired tests](../results/sweeps/retro_contrasts.csv) · [Equivalence intervals](../results/sweeps/retro_equivalence.csv)

The advantage survived on 24 further training draws and a new simulated panel of 256 pairs per law. Across the three delayed systems, at two pieces the original Transformer beat the limit for ignoring the measurements in **0 of 72** comparisons and the self-taught feedback branch in **72 of 72**. Both sides of that crossing met the fixed criteria in every delayed system. The same 24 training seeds occur on each system. The intervals describe training variation on the fixed case panel. Direct already beat its bound in 23 draws and improved by 30% on average.

| Two-piece RMSE | Original | Limit without readings | Feedback branch | GRU branch | End alone | Two stages trained from scratch |
|---|---:|---:|---:|---:|---:|---:|
| Exchange | .1620 | .1299 | .0956 | .0951 | .0918 | .0367 |
| Valve | .1921 | .1426 | .1214 | .1227 | .1146 | .0442 |
| Lag | .2018 | .1436 | .1256 | .1261 | .1178 | .0433 |
| Direct | .1358 | .1815 | .0949 | .0916 | .0861 | .0280 |

On the three delayed systems, adding both feedback branches lowered mean error by 41.0%, 36.8% and 37.7%. Each won all 24 comparisons in absolute error and growth. Against the last block alone, both placements won on all four laws. Against the first alone the comparison was inconclusive. On all four laws the feedback branch was equivalent within .010 RMSE to GRU, affine, linear, fixed feedback and two-stage branches. The GRU-minus-feedback simultaneous intervals were [−.0046, .0036], [−.0020, .0046], [−.0031, .0041] and [−.0066, .0001], rounded outwards. The GRU branch took 1.28 seconds of training versus 3.15 for feedback. End alone had lower means in all four systems. We found no case here for requiring the liquid dynamics.

![Which forecasters beat the no-measurements limit at two, four and eight short intervals](../results/sweeps/teaching.png)

**Imitation and prediction diverged.** Adding the feedback branch to End cut its discrepancy from actual repetition by 68%, averaged over the delayed systems, from .02293 to .00736. All 72 comparisons improved. Forecast error improved on only nine and the mean changed from .10808 to .10980. The simultaneous interval for the change in mean error lay inside the .010 tolerance for each law.

**Where the crossing stopped.** With changed rates the feedback branch still improved over the original by 23–25% on the delayed systems, yet it missed every bound. At four pieces it won on both error and growth on those systems, 23 draws each, while missing every bound again. The model trained with two stages instead crossed all 72 bounds in each setting. At eight pieces none of these 22 methods beat the bound even once in a single update. Giving the two-stage model all eight tokens recovered 72 of 72 on the delayed systems and 24 of 24 on Direct. On those three delayed systems the eight-token errors averaged .0784 against .2371 for one token.

The 1,344 adaptations and 768 controls passed all familiar-input gates. Every one of 337,379,328 replayed values matched. The independent [first](../results/sweeps/retro_a_check.json) and [second](../results/sweeps/retro_b_check.json) checks found maximum drift under .0000024 across 132,710,400 ordinary values. Two analyses matched on all 12,452 paired tests and 32 equivalence intervals. We report 7,657 decisions and 26 equivalences across the full families.

### Which clock should advance on a long command?

[Design and formula](hold_pilot.md) · [Eight draws per law](../results/sweeps/hold_pilot/fits.csv) · [Means](../results/sweeps/hold_pilot/means.csv) · [Checks](../results/sweeps/hold_pilot_check.json) · [Replication plan](hold_confirm.md)

The trained two-stage Transformer used duration twice. It included the interval in the input embedding and used it to advance both recurrent sublayers. After training, we can send them different values. The embedding saw inputs between .175 and .325 during training. For an interval $d$ of 2.24 to 2.56, entering $d/8$ in the embedding restores its familiar range. The recurrent updates still need to advance by $d$.

**In the pilot this recovered the ability to use the calibration at eight pieces.** On all three delayed systems the two-stage Transformer now beat the measurement-blind limit in all eight training draws, up from zero. The improvement held for Direct as well. No weight changed. Giving the shortened time to both mechanisms broke this result. Changing only the attention penalties gave almost no improvement. The cost of a simple duration change showed up at two pieces, where the original predicted more accurately in all 24 delayed comparisons.

| Two-stage Transformer with the same weights | Two pieces | Four pieces | Eight pieces |
|---|---:|---:|---:|
| Original | .0420 | .0988 | .2386 |
| Only change attention | .0405 | .0934 | .2327 |
| **Only change embedded duration** | .0452 | .0678 | .0862 |
| Change both, retain full recurrent time | .0466 | .0689 | .0812 |
| Also shorten recurrent time | .1479 | .3004 | .4267 |
| Full recurrent time with uniform average | .0363 | .0606 | .1034 |
| Full recurrent time with decay weights | .0377 | .0564 | .0785 |
| Evaluate all internal copies at a fixed block input | .0376 | .0563 | .0786 |
| Repeat the input through the entire model | .0359 | .0542 | .0800 |
| Limit without calibration | .1459 | .1568 | .1126 |

These are mean RMSEs of the three delayed laws. Weighting each first-stage contribution by the retention of its receiving coordinate gave similar errors to recomputing the response on every internal copy. The weighted calculation requires work quadratic in feature width. These averages give no speed or equivalence guarantee.

At eight pieces the same embedding and attention change gave .2080 with SwiGLU, .4219 with GRU, .3141 with timed GRU, .3219 with feedback and .1026 with input-only affine recurrence. Affine passed on eight, six and one of eight draws on Exchange, Valve and Lag respectively. The two-stage result is a lead on a specific architecture. It does not isolate state-dependent rates. On true repetition the standalone feedback cell averaged .0612. Some simple filters also do better, as shown below.

The 1,120 evaluations used 224 distinct original models and no training. All 89,456,640 recorded outputs replayed exactly. A separate comparison of 41,287,680 ordinary forecasts against their original models gave maximum drift below .000004. Every recorded control metric checked against the preceding pilot was identical.

### Keeping full recurrent time recovered eightfold forecasts

[Fixed decisions](hold_confirm.md) · [Means](../results/sweeps/hold_means.csv) · [Per draw](../results/sweeps/hold_fits.csv) · [Paired tests](../results/sweeps/hold_contrasts.csv) · [Equivalence](../results/sweeps/hold_equivalence.csv) · [Eight filter controls](../results/sweeps/hold_filters.csv)

We applied all 35 interventions to the 24 remaining training draws. Each of four laws has 256 new simulated pairs, shared across draws and with the [branch confirmation](#a-branch-learned-from-repeated-commands-crosses-the-calibration-bound). These models were already trained. We changed no weights and used no additional readings. With each hold lasting 2.24 to 2.56, the original two-stage model and its attention-only change each missed the bound in every draw. **Dividing the embedded duration by eight while letting the state advance for the full duration beat it in every draw**. The prediction succeeded on Direct too. Thus the benefit at this length is broader than the delayed systems that originally motivated the change.

| Eight-piece RMSE | Original | Attention only | Short state and input, expanded attention | Input only | Input and attention | With decay | Eight tokens | Bound | Fixed unit gain¹ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exchange | .2267 | .2201 | .4009 | .0846 | .0791 | .0765 | .0781 | .1217 | .0464 |
| Valve | .2447 | .2383 | .4351 | .0864 | .0814 | .0793 | .0798 | .1020 | .0707 |
| Lag | .2398 | .2336 | .4435 | .0807 | .0744 | .0752 | .0774 | .0940 | .0418 |
| Direct | .1853 | .1857 | .3273 | .0400 | .0381 | .0388 | .0382 | .0687 | .0370 |

¹ A bank of 180 untrained filters with coefficients summing to one and ridge penalty equal to the calibration noise variance. The bound is a limit on predictors denied the calibration readings. Every other column uses the same two-stage weights for its respective law and draw.

![Ablation of the embedded duration and recurrent interval with simultaneous RMSE intervals for all four laws](../results/sweeps/long_clocks.png)

**Which intervention mattered.** Across the three delayed laws mean RMSE fell 64.6%, from .23706 to .08392. The embedded duration edit beat the original and changing attention alone, and changing both input and attention beat shortening the state interval too. Both absolute error and growth over ID passed in all three laws at eight and four pieces. At four pieces the original already crossed the calibration bound. At two pieces the input edit actually raised the mean from .04142 to .04425, with just four improvements in 72 forecasts. Only Valve and Lag passed the worsening criterion on growth. All three comparisons on absolute error were inconclusive at that length.

**How much of this needs the two-stage architecture?** With the input change alone at eight pieces, two stages beat the comparably edited GRU, power GRU, affine and feedback replacements on both absolute error and growth in each delayed system. The original SwiGLU with both clock changes, rescaling GRU gates and shortening just the input to standalone feedback also lost both comparisons. With both clock changes the two-stage model beat all these controls on absolute error. The growth comparison with affine on Exchange fell short at 21 of 24 wins. The feedback replacement with both changes averaged .32216, well above .07831 for two stages.

**A simple edit was sufficient for similar error at eight pieces.** The full 48-interval family compared four edits to literal repetition at two, four and eight pieces. All sixteen eight-piece intervals lay strictly inside ±.010 mean RMSE, including changing only the embedding. The Decay and Local edits also met this tolerance for every other setting. Overall 39 intervals qualified. This is agreement in mean error over training draws. The resulting forecasts can differ and a timing comparison requires [separate long-input measurements](span_pilot.md).

At eight pieces Decay beat a uniform average on both the forecast and discrepancy tests in each delayed system. Compared with End, Decay tracked the repeated forecasts more closely, but the improvement in actual RMSE fell short. At two and four pieces it beat End on both measures. We cannot attribute a benefit to correcting both placements. Correcting only the first was competitive.

**Which simple baselines won?** At eight pieces Decay beat unconstrained ridge with .001 regularization on 65 of the 72 delayed comparisons. Changing that penalty to the known noise variance gave 24 wins, all on Valve. Selecting one dictionary member gave mean RMSE .05897. Enforcing unit gain at the known noise variance gave .05293. Decay beat neither in a single delayed comparison. The same deterministic controls are reused for 24 draws, so these counts describe this one panel. The [gain constraint](hold_filters.md) supplies a physical assumption absent from the neural models.

The [first](../results/sweeps/hold_a_check.json) and [second](../results/sweeps/hold_b_check.json) checks covered all 672 source models and 247,726,080 unchanged short outputs. Maximum drift was below .00000413. Previously reported control scores had zero drift. All 3,360 evaluations replayed with zero difference across 536,739,840 values. Two rebuilds agreed on 31,640 paired tests, 24,688 directional decisions, 48 equivalence intervals and 3,360 descriptive filter comparisons.

### Can a small timing change avoid a jump in the forecast?

[Design](span_pilot.md) · [1,248 evaluations](../results/sweeps/span_pilot/fits.csv) · [Means](../results/sweeps/span_pilot/means.csv) · [Frozen-weight and timing check](../results/sweeps/span_pilot_check.json)

The earlier edit doubles the effective number of updates as a hold crosses each of .325, .65 and 1.30. Change all twelve intervals from .0001 below a threshold to .0001 above it. With a two-stage Transformer and the decay rule, the RMS forecast changes were .01025, .01506 and .01840, averaged over eight training draws and three delayed laws. The actual changes were only .00012, .00008 and .00004.

A continuous replacement sets the count to the larger of 1 and duration divided by .325. Keep full time in the recurrence. Evaluate the mass, position and decay formulas at this fractional count. The ratios have finite continuous limits. The three model changes now match the true changes at the precision shown. These are averages over six particular paths per pair of simulated devices.

| Across the three delayed laws | Spread | Growth from ID | Uniform | Alternate | Eight | Forward ms |
|---|---:|---:|---:|---:|---:|---:|
| Original two stages | .11404 | .09064 | .15024 | .19000 | .23604 | 1.28 |
| Integer doubling, decay | .05703 | .03363 | .06592 | .06944 | .07831 | 3.03 |
| Continuous clipping, decay | .05598 | .03258 | .06479 | .06959 | .07842 | 3.00 |
| Continuous slow count, decay | .05605 | .03266 | .06484 | .06945 | .07830 | 3.05 |
| Explicit repetition, two stages | .05527 | .03187 | .06405 | .07104 | .07932 | 4.91 |
| Explicit repetition, liquid | .05597 | .03366 | .06534 | .07284 | .08066 | 7.26 |

Spread draws the interval logarithmically and Uniform linearly from the same range. Alternate interleaves short and eight-piece holds. The continuous clipped rule beat the calibration-free limit on Spread and Eight in all 32 comparisons including Direct. Explicit repetition helped the liquid Transformer on Spread, taking it from .16499 to .05597 on the three delayed laws. Keeping one liquid update with the continuous slow clock instead gave .16956. On Direct, literal repetition with liquid reached .0295 against .0305 with two stages, a small difference with five wins out of eight.

Forward timings include calibration and 12 requests of duration 2.4. The variable repeat implementation includes expansion, padding and gathering. Feeding the 96 short tokens directly took 4.70 ms with two stages and 7.04 with feedback. Every variant passed ID. ML2 checked 192 original weights, 36,000 timing samples and 3,244,032 ordinary predictions within .000001. All 49,840,128 replayed values matched exactly. These are checkpoint evaluations on a new case bank, with no training or formal significance claim.

### Does knowing the final reading help?

[Untrained references](hold_filters.md) · [Per-law scores](../results/sweeps/hold_filters_pilot.csv) · [Both restrictions in a Transformer](settle_pilot.md)

Suppose that if we wait long enough at a fixed command $u$, a single sensor approaches $u$. How much does that tell us about the transient? On the same pilot cases, reporting $u$ immediately gave an eight-piece RMSE of .1860 averaged over the three delayed systems. The paired limit for predictions without calibration was .1126. Reporting the final level too early misses how the device gets there.

We fitted 180 fixed response functions to each set of twelve measurements. Every function goes to $u$. A weighted sum goes to $u$ only if its weights add up to one. We can impose this condition in the existing least-squares solve without another measurement.

| Eight-piece pilot RMSE | Exchange | Valve | Lag | Direct |
|---|---:|---:|---:|---:|
| Limit without measurements | .1289 | .1090 | .1000 | .0744 |
| Predict the command | .2188 | .1791 | .1601 | .1059 |
| Best single filter on the calibration | .0734 | .0664 | .0436 | .0317 |
| Unrestricted weights | .0874 | .0869 | .0712 | .0523 |
| **Weights sum to one** | **.0592** | **.0612** | **.0428** | **.0339** |
| Unrestricted, known noise variance | .0693 | .0998 | .0619 | .0582 |
| Weights sum to one, known noise variance | .0480 | .0665 | .0398 | .0365 |
| Prior moments of the actual equations | .0223 | .0216 | .0214 | .0071 |
| Likelihood average with actual equations | .0111 | .0114 | .0127 | .0070 |

The constraint helped all four at either penalty. Lowering the penalty to the noise variance itself **hurt** Valve and Direct. The last two controls know the system family and the training ranges. Even that prior can hurt when conditions change. At the new rates and two pieces, mean delayed error was .1077 for the likelihood average compared with .0654 for the single filter chosen from the generic bank. The [same two-piece test within the rate range](../results/sweeps/hold_filters_pilot.csv) gave .0070 versus .0402.

We checked all 48 corresponding reference levels and zero-predictor errors against the neural pilot. They matched exactly. There is only one deterministic fit per record. Repeating its score for each neural training draw would not provide additional evidence about the device population.

### What happens when a Transformer knows the limiting response?

[Protocol](settle_pilot.md) · [688 fits](../results/sweeps/settle_pilot/fits.csv) · [Means](../results/sweeps/settle_pilot/means.csv) · [Four-reading stress test](../results/sweeps/four_limits/paired.csv)

Impose the physical restriction twice. Shift each learned feature to approach the command after a long wait. At calibration force its combination weights to sum to one. Either modification alone leaves the limit undetermined. Training still uses only durations .175 through .325. All 688 fits passed the ordinary test and replay reproduced 65,519,616 scalar predictions exactly. Each cell below is the mean over four training draws.

| Eight-piece RMSE | Exchange | Valve | Lag | Direct |
|---|---:|---:|---:|---:|
| Original two-stage Transformer | .2071 | .2253 | .2361 | .1864 |
| Interval attention, two stages | .0658 | .0770 | .0676 | .0393 |
| Same, only feature limit fixed | .0927 | .0924 | .0804 | .0406 |
| Same, only sum of weights fixed | .0466 | .0567 | .0478 | .0292 |
| Both restrictions | .0421 | .0463 | .0393 | .0213 |
| Both, penalty set to noise variance | .0401 | .0481 | .0366 | .0197 |
| Same conditions, ordinary SwiGLU | .0618 | .0738 | .0617 | .0449 |
| Same conditions, affine recurrence | .0597 | .0737 | .0724 | .0213 |
| Same conditions, state-dependent rate | .0606 | .0710 | .0731 | .0216 |

Two stages with the smaller penalty beat the corresponding SwiGLU and the update using the first stage's endpoint throughout the interval on all 16 paired fits. On the three delayed systems their mean RMSE of .04162 also improved on the fixed unit-gain filters at that penalty (.05144). The informed numerical controls above still won. The benefit comes from representing both stages. Letting the relaxation rate vary with the hidden state gave **.06824 versus .06861** for the affine control. This is little evidence for a liquid-specific benefit. A single familiar forward call took 2.64 ms with the two-stage model, 1.12 with SwiGLU, 2.91 with the state-dependent rate and 1.77 with affine recurrence.

**The wrong limiting value can be expensive.** Multiply all readings by three. The constrained two-stage model averaged .8073 RMSE across the delayed systems at eight pieces. Removing both constraints gave .1975. Supplying the true gain and correcting the fitted intercept reduced the constrained result to .1249. For a half difference the corresponding constrained scores were .0316 without and .0263 with the gain. The limit should be treated as physical information.

With just four calibration readings, [every one of the 688 networks](four_forecasts.md) failed the .05 worst-error target described below, even with the gain bit. The best worst error was between .07928 and .08012 with one update, and between .07698 and .07779 with eight. The bounds refer to separately chosen fits. The four-draw averages and post-training checks are exploratory.

### How many commands reveal the sensor wiring?

[Derivation and assumptions](gain_probe.md) · [Integer certificate](../results/sweeps/gain_probe.json) · [Verifier](../scripts/gain_probe.py) · [Independent checks](../tests/test_gain_probe.py)

If a sensor reports the average of several devices, holding the input at +1 eventually gives +1. If it reports half the difference of two such averages the reading eventually returns to zero. Can short measurements tell us which instrument we have?

![Two readings agree while the command is short. A four-command test separates the possible final readings.](../results/sweeps/gain_probe.png)

For convex combinations of direct exponential responses and two-stage cascades in the specified speed ranges, **four short commands are necessary and sufficient** with absolute measurement error bounded by .005. Each command is at most .325 long and has magnitude at most one. All devices start from rest. We constructed two instruments with outputs less than .007654 apart for every program with three or fewer commands. Both can report the same noisy answers even if later commands depend on earlier readings. Under a fresh unit step of length 2.4 their responses differ by .23707. At length 20 the difference exceeds .99922.

One program suffices across the whole range of rates. Use the same mode and hold each of **1, 1, −.69, .365** for .325. The final reading will exceed .09 for every positive average and lie below .09 for every half difference. Use 1 and 0 respectively as predictions for the noiseless level after a fresh unit step lasting 20. Their worst possible error is below .00056. With only three commands the worst error must exceed .4996. This separation concerns the data a learner can obtain. It uses bounded noise and a specific class of filters. The earlier experiments use Gaussian noise and a different range of devices.

### Four short commands predict an unfinished response

[Proof](transient_bound.md) · [Integer bounds](../results/sweeps/transient_bound.json) · [Independent numerical check](../tests/test_transient_bound.py)

For the same mixture family, fix a mode, restart at rest and ask for the reading after a command of +1 lasting 2.4. The slowest response is still far from its limit. Four short holds are necessary and sufficient for worst-case absolute error below .05. With three holds even a predictor told that the channel is a positive average must risk more than .05168. With the wiring unknown the lower bound is .11853. Both allow the experimenter to choose durations, modes and levels in response to past readings.

Use the four commands above in the query mode. Let $s$ be one for a positive average and zero for a half difference, as determined from the last noisy reading. Predict $.22782s+.64250y_2+.40846y_3+1.45541y_4$. A grid check with a curvature bound guarantees error below .047952 across **all** allowed mixtures, including the effect of .005 errors in the input readings. Another indistinguishable pair still forces error above .03013 for every strategy with four measurements, even with known positive gain. The exact four-command optimum remains open. This result concerns bounded errors and a specific question on a new path, with no feedback from its target.

### Which part of the model must change?

[Proof](affine_obstruction.md) · [Frozen test](four_forecasts.md) · [All 1,280 fits](../results/sweeps/four_originals/paired.csv) · [Per-mode witnesses](../results/sweeps/four_originals/forecasts.csv)

For **any four commands fixed in advance**, a forecast that is affine in the measured readings risks error above .05859. A single decision about the gain, made from the last reading, suffices to escape that limit. These are worst-case absolute errors at duration 2.4 with bounded measurement errors. The lower bound leaves adaptive command selection open.

This matters for the Transformers here. They transform the command sequence first. The ridge step then multiplies the readings by weights determined by these features. Even a perfect encoder cannot bring that whole class of readouts under .05. We constructed three devices for which the noisy readings of one equal a weighted average of the other two. Their future targets violate the same identity by more than .11718.

| Forecast with the four specified commands | Lower bound on worst error | Upper bound |
|---|---:|---:|
| Best original network, single update | .33341 | .33463 |
| Best original network, eight updates | .13408 | .13522 |
| 180 filters, ordinary ridge | .12632 | .12746 |
| Same filters, known gain and noise penalty | .05479 | .05575 |
| Threshold on the last reading and three weighted readings | .04700 | .04796 |

For each presentation, the first two rows take the minimum over fits after maximizing over the two possible modes. We also require a predictor to work on every allowed mixture. **All 1,280 original networks failed both presentations** after shortening calibration from twelve to four readings. In the last row, removing the gain adjustment gives a lower bound of .27482. All functions tested here use coefficients rounded to five decimal places. The constructive rule and lower bounds are statements about this sensor family. They do not certify real instruments.

### The whole response from three samples per reference

[Derivation](probe_curve.md) · [Fitting](../scripts/probe_curve.py) · [Integer verifier](../scripts/check_curve.py) · [All 65 bounds](../results/sweeps/probe_curve/bounds.csv) · [Signed path checks](../tests/test_probe_curve.py)

![Short reference observations and uniform error after resetting a new sensor](../results/sweeps/probe_curve.png)

Three clean samples from each of 150 elementary filters suffice to fit a four-command experiment and a readout for a new mixture or half difference. The last observation from a reference is at .975. The learner continues the residuals using a second-order recurrence, chooses commands to separate the wiring types and fits a robust readout at each desired time. It receives no individual rates or later labels.

The new sensor sees four holds of length .325 with levels 1, 1, −.694 and .365 in the same mode. The final reading determines whether to include the fitted intercept. **Throughout the interval from 0 to 2.4 after a reset**, the fitted rule guarantees absolute error below .048725 in the noiseless response to a unit step. The guarantee covers all rates between grid points and errors up to .005 on each actual calibration reading. Superposition extends it to all fixed-mode paths with total variation at most one, counting the initial change from zero. The number of holds is unrestricted.

The clean references, known order bound and steady-state gain are strong assumptions. This is a constructed example of extrapolation with a classical recurrence. The proof certifies the returned rule. It gives no estimate of how often a noisy training set or neural model would recover it.

### What if the reference readings are noisy?

[Protocol](probe_pilot.md) · [Physical fits](probe_physical.md) · [All rates](../results/sweeps/probe_rates.csv) · [Bounds on every curve](../results/sweeps/probe_physical_curves.csv)

Giving the early references noisy measurements causes a different failure from noise in the four observations on the new device. Classical continuation from the .325-spaced trace yielded nonreal decay estimates on some references in **all eight** noisy training draws. This particular method could no longer supply a complete bank of predicted responses.

Instead, on each individual channel fit a direct response and a two-stage response to the nine short readings, and choose the lower training error. The labels are three unit-step samples on each of the .125, .225 and .325 grids. Errors are uniform between −.005 and .005, independently drawn once per observation. Both models learn the rates by nonlinear least squares. Neither knows the individual rates or sensor types.

With the true population bounds on rates, **eight of eight** fitted rules passed the .05 criterion at every time from zero to 2.4. With a wider prior, .05 to 20, **three of eight** passed. Five had a provable error at least .05 on some device at the final time. The tighter [continuous check](../scripts/curve_panel.py) settled the one borderline result in the original check. The guarantee for each rule covers every allowed test device and every permitted measurement error on it. The count of eight concerns only these training draws.

### How many switches teach a longer mode pattern?

[Construction and proof](return_basis.md) · [Exact pair](../results/sweeps/return_witness.json) · [Rank checks](../results/sweeps/return_basis.csv)

Consider a linear filter with one speed in each of two operating modes, followed by a second filter with a speed independent of the mode. The output can average arbitrarily many of these paths, including direct paths that skip the second stage. We ask how many different mode sequences are needed to determine every future response at a fixed time horizon.

Some devices differ only in which rate is associated with which mode. For our [eight-component pair](return_basis.md#a-pair-that-hides-a-return), any experiment with **at most one mode change** gives identical readings. This holds for all durations, command levels, and continuous observations from rest. Switching back to the starting mode makes a difference. With a unit command and modes 010 for .325 each, the final outputs are .557397 and .541485. The simple threshold .55 separates the devices with up to .005 absolute error. The [integer check](../scripts/return_witness.py) and [time-stepping tests](../tests/test_return_witness.py) agree.

For this class the complete fixed-grid experiment takes all binary patterns whose ones form a single interval, including no ones. Drive from rest with a unit step. Observe every prefix. For instance, the response to 101 equals the response to 011 plus that to 100 minus that to 010. Every sequence has such a construction. At length 32 this takes only **529 traces for all 4,294,967,296 patterns** and works for arbitrary command levels by superposition. For exact noiseless reconstruction no smaller number of grid traces can work for the full class. Allow the second rate to change with mode too and the number rises to 5,489.

The general calculation uses classical identities for triangular matrices. We prove matching lower bounds for the scalar outputs of positive mixtures, even for adaptive calibration. The result concerns extrapolating the structure of mode changes at the same total horizon. It gives no accuracy guarantee for a trained Transformer or a noisy table.

### Can one noisy return tell us which order to use?

[Decision problem and policy](return_orders.md) · [Integer bounds](../results/sweeps/return_orders.json) · [Verification](../scripts/return_orders.py)

We know the two instruments above. The one we face can be **any fixed mixture** of them. Spend 16 time intervals in each mode after a fresh start, with the command at one for the full 1.6 time units. Aim for the largest final reading. The cost of a decision is the shortfall from the best of 601,080,390 orders for the true mixing weight. The controller can randomize its decision. We consider its expected loss at the worst possible mixture and admissible calibration noise.

![The sensor pair diverges after a second switch. The best worst expected loss falls from .007100 to .003996.](../results/sweeps/return_orders.png)

Every measurement program with at most one mode change per test has exactly zero information about the weight. Take as many such tests as desired. The smallest worst expected loss is **.007100**. Now allow three holds of at most .325 each, using the same bounds on reading error (±.005) and command level (±1). A single 010 test lowers this to **.003996**, a 43.7% reduction. Even choosing all three commands adaptively cannot improve this value at the precision shown.

The lower bound comes from two mixtures for which the calibration readings can be identical. The upper bound uses only the final reading, converts it to a range of possible weights, and chooses among a small set of orders. A 17 by 17 table of step responses suffices to verify the decisions against every balanced schedule. We compared the table to a separate simulation, including 320 random schedules and a grid of 1,717 mixture and noise combinations. This establishes a target for learned models on this constructed problem.

### How far can the wiring change?

[Protocol and proof](wiring.md) · [Per-draw bounds](../results/sweeps/wiring_fits.csv) · [1,872 adjusted tests](../results/sweeps/wiring_contrasts.csv) · [Calculated tolerances](wiring_tolerance.md)

One sensor may mix responses as $aA+bB$ with unknown weights. The [offline experiment](../results/sweeps/wiring.html) lets you vary these weights. Fix the commands and use the linear extension of the two recorded forecasts. On each paired example, the difference in mean squared errors is a quadratic form of the weights. A minimum eigenvalue therefore checks every possible unit direction at once. We checked actual predictions on the mean, difference and gain conditions. The largest departure from linearity for the learned Ridge predictors was below $5\times10^{-7}$.

* **A common mixture.** For every single set of weights shared across the 256 pairs, two stages beat the filters, ordinary SwiGLU and the lower bound for predicting without calibration. This held separately on all 32 draws for each of four systems. Two stages also beat timed GRU, affine and liquid feedback for every common mixture in every draw on the three delayed systems. They had no such guarantee on the direct signal. These are pooled errors over programs.
* **Different weights for each pair.** The primary hypothesis failed. On every draw of every system there was a set of unit directions that erased the guarantee against the blind bound. The worst margins averaged −.050, −.052 and −.050 on the three delayed systems, short of the prespecified .10 effect threshold for a negative decision. The worst-case comparison against the filters was negative on all 32 draws of Exchange and Lag, and on 20 of 32 of Valve. A negative worst case rules out uniform improvement. Both forecasters can have counterexamples against each other.
* **What survived.** Even when each pair could also have a gain between one and two, the two-stage model beat ordinary SwiGLU and kept pooled RMSE below half the RMS signal for every permitted set of weights on every draw of all four families. The noise and calibration combine with the same weights. These statements concern the recorded draws, with weights shared by the two settings in a pair.
* **A boundary measured after seeing those results.** At constant unit gain, the advantage over the filters survived ±7° around any common direction in every delayed panel. Around equal subtraction it survived ±16°, allowing an imbalance of up to 1.80 to 1. On Lag draw 84228 a configuration at 16.63° reverses the comparison. The [angle calculation and independent check](wiring_tolerance.md) reuse the same forecasts. Allowing twofold gain variation removes the all-draw advantage even at zero angle variation.

### From simulated commands to a measured pair of tanks

On a [recorded pump schedule](https://doi.org/10.5281/zenodo.19856119), forecast changes in the next three water levels, twenty seconds apart, from twelve earlier readings and the future settings. An encoder trained entirely in simulation produces a response basis. Its calibration on the twelve measurements is a linear map. We computed these maps in duplicate on ML2 **using only the commands**, then applied them locally to the recorded levels. The [protocol](tank_transfer.md) fixes the clocks, windows, score and analysis. The four-draw pilot averages four separately trained maps per draw, one per training family. The later test will use one model trained on all four families with no family label.

![Joint prediction error and the very different channel errors](../results/sweeps/tank_pilot.png)

With one update per command, the two-stage graft in both blocks reduced joint RMSE by 15.5% compared with ordinary SwiGLU and 14.1% compared with the best of seven numerical alternatives. It won both comparisons in each draw. This mean advantage stayed positive after omitting any one experiment and after omitting all instances of any one forecast start. Timed GRU was only 4.6% behind relative to its own mean, winning one draw. All values below divide RMSE by the error of holding the level constant on the same entries. Lower is better. These are arithmetic means of ratios with fixed denominators.

| Calibration basis or alternative | Joint | Channel 1 | Channel 2 | Joint with five updates |
|---|---:|---:|---:|---:|
| Two-stage in both blocks | .514 | .445 | 1.165 | .507 |
| Timed GRU | .539 | .468 | 1.206 | .518 |
| Standalone feedback | .554 | .485 | 1.215 | .544 |
| CfC | .566 | .486 | 1.301 | .533 |
| GRU | .579 | .518 | 1.192 | .507 |
| Feedback | .596 | .522 | 1.310 | .502 |
| Pool of 392 physical responses | .598 | .507 | 1.420 | .598 |
| Ordinary Transformer | .608 | .505 | 1.497 | .662 |
| Two-stage at initialization | 1.173 | 1.164 | 1.304 | .718 |

The two-stage joint scores were .4733, .4864, .5504 and .5465. Each crossed the .6486 lower bound for ignoring the level history. Giving that model the wrong sensor's measurements raised its mean to 1.322. Pretending the pump setting would stay at its last value raised it to 1.039. The ordinary Transformer mean also crossed the blind floor. One of its four draws missed it. The comparison supports a difference in forecast quality. It does not demonstrate an ability unique to recurrence.

**One channel drives the result.** Channel 1 contributes 94.3% of the squared persistence error. On channel 2 even the best trained average with one update lost to persistence. The unrestricted ARX recursion had particularly large errors on this channel. The difference between sensors could reflect dynamics, measurement noise, calibration length or the fixed clock. The labels alone cannot establish an ordering of physical delays. The ten repeats use the same pump schedule. Forecasts overlap, and these four draws reuse the same recorded values. Do not interpret this as generalization over installations.

[All 23 pilot means](../results/sweeps/tank_pilot_means.csv) · [Every draw and omission](../results/sweeps/tank_pilot.csv) · [Provenance](../results/sweeps/tank_pilot_references.json) · [Map checks](../tests/test_tank_maps.py)

### Can a single shared encoder forecast the measured tanks?

We repeated the [fixed tank evaluation](tank_transfer.md) with **one shared encoder per draw**. It had trained on varying systems from four simulated families. It was unaware of the physical apparatus. A linear readout used twelve measurements from the sensor to forecast the changes over the next three pump settings. All encoders, starting states and seven numerical controls used exactly the same recorded windows as in the pilot. We withheld the two cohorts' comparisons until both had replayed. The experiment tests variation over training on these fixed data.

| Model | Hold | Channel 1 | Channel 2 | Split | Wins over ordinary on Hold | Adjusted probability |
|---|---:|---:|---:|---:|---:|---:|
| Warp in both blocks with timed attention | 0.521 | 0.439 | 1.247 | 0.521 | 29 | 0.0077 |
| Affine in both with timed attention | 0.521 | 0.441 | 1.238 | 0.521 | 28 | 0.0535 |
| Affine in the last with timed attention | 0.524 | 0.441 | 1.256 | 0.524 | 29 | 0.0077 |
| Frozen in the last with timed attention | 0.527 | 0.443 | 1.270 | 0.526 | 29 | 0.0077 |
| Two stages in both blocks | 0.532 | 0.455 | 1.236 | 0.516 | 27 | 0.288 |
| Exact lag in the last with timed attention | 0.534 | 0.448 | 1.297 | 0.534 | 29 | 0.0077 |
| Command-rate attention | 0.553 | 0.455 | 1.389 | 0.553 | 26 | 1 |
| Timed GRU | 0.579 | 0.502 | 1.304 | 0.526 | 20 | 1 |
| Feedback | 0.591 | 0.513 | 1.324 | 0.530 | 23 | 1 |
| 392 physical responses | 0.598 | 0.507 | 1.420 | 0.598 | 21 | 1 |
| 180 physical filters | 0.603 | 0.517 | 1.401 | 0.603 | 19 | 1 |
| Ordinary Transformer | 0.644 | 0.566 | 1.382 | 0.661 | — | — |
| Two stages at initialization | 0.999 | 0.986 | 1.177 | 0.705 | 2 | 0.000803 |

**The two-stage graft transferred, with a caveat about the comparator.** Relative to holding the level fixed, joint error was .532. It beat every numerical control, including .598 for the 392 responses (30/32, adjusted $p=.00080$). Its untrained version reached .999. It beat the calibration-blind limit .649 in 32/32, the other channel's history at 1.301 and a constant future setting at 1.080. These checks support learning to use both history and plans. Against the ordinary trained Transformer the mean improvement was 17.3%. The paired 95% interval for the difference was .066–.157, and the mean stayed positive after every recorded omission. But the two-sided sign test in the family of 6,640 comparisons gave adjusted $p=.288$. The planned advantage over ordinary SwiGLU on Hold is **unresolved**. With five smaller updates per future command it did pass (31/32, adjusted $p=.000056$).

Four alternatives did beat both the ordinary Transformer and every numerical reference on Hold. They used command-rate attention with Warp in both blocks or with Affine, Frozen or Lag in the last block. Warp's .5205 and Affine's .5211 in both blocks were nearly identical. They differ by one victory against the ordinary model. The different pass decisions against SwiGLU are insufficient evidence for a benefit of state-dependent rates. Neither had a decisive advantage over the attention-only version. On the second channel **all 27 trained means were worse than persistence**. The next measurements therefore weight sensors equally after normalizing each by its own persistence error.

[All 39 means](../results/sweeps/tank_means.csv) · [Comparisons and sensitivity](../results/sweeps/tank_contrasts.csv) · [First half](../results/sweeps/tank_a.csv) · [Second half](../results/sweeps/tank_b.csv) · [Measurement source](https://doi.org/10.5281/zenodo.19856119)

## Choosing a program for a device the model has never seen

A technician can test a new device briefly, then must run three commands from rest. Which order gets closest to a target? In the [shared commissioning study](commission.md), the only supervision was the response to random commands on four simulated families. The model got twelve noisy calibration readings per device. No family label, action, reward, goal or preferred order appeared in training. After fitting, it forecast all six possible orders of three levels, then picked the nearest predicted reading for each of five fixed goals. Each version of a device had a twin on which the setting controlling speed had the opposite meaning. An oracle given all possible outcomes but unable to tell the twins apart supplies an exact lower bound on regret without the calibration. We used the same bound construction for missing a tolerance.

![Regret and paired decisions for each law and two pooled groups](../results/sweeps/order_transfer.png)

In the original [ordering test](#better-forecasts-and-better-orders-can-come-apart), forecast gains had failed to translate into systematic improvements in decisions. Here the models saw far more simulated devices, started from rest and used fitted linear readouts. We report excess absolute error over the best achievable order divided by the span of possible readings for that device, averaged over five goals and all pairs. A value of .084 costs 8.4% of a span beyond the unavoidable error. It is neither an error rate nor a fraction of goals exactly met.

### The primary comparison

The two-stage design replaced the feedforward layers in both Transformer blocks. It used the same [16-feature Ridge calibration](context_basis.md) and attention as ordinary SwiGLU. There were 48,400 parameters against 48,496. Training took an average 10.63 versus 6.39 seconds per fit on ML2. For a single ordinary twelve-command query, median forward times averaged 1.30 and .64 ms. This benchmark omits the cost of evaluating all six choices.

| Device group | Short regret | Longer regret | Growth | Best blind Longer | Wrong calibration | Longer RMSE | Outside tolerance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Familiar delayed, two stages | .0079 | .0194 | .0116 | .1125 | .4427 | .0423 | 13.8% |
| Familiar delayed, ordinary | .0329 | .0838 | .0510 | .1125 | .3966 | .1231 | 38.5% |
| Unseen, two stages | .0641 | .0838 | .0197 | .1191 | .3939 | .0937 | 33.6% |
| Unseen, ordinary | .0978 | .1770 | .0791 | .1191 | .3683 | .1833 | 52.0% |

Every row uses the same 32 paired training draws, with 64 independent device pairs per law per draw. Only the draws count as replicates. Commands last .175–.325 during training and Short, then .56–.64 on Longer. Each command takes one token. On the three unfamiliar laws the mean absolute distance to the goal fell from .173 to .114, with an irreducible .081 even for a fully informed planner. The fraction more than .05 of a span from optimal fell below the blind minimum of 40.8%. This is an open-loop test on simulations.

* **Both primary hypotheses passed.** The two-stage model beat the Longer regret bound on every draw in each pooled group. It reduced mean Longer regret by 76.8% against ordinary SwiGLU on the familiar delayed sensors and 52.7% on the unfamiliar laws. The paired mean improvements were .0644 (ordinary 95% interval .0587–.0701) and .0932 (.0878–.0986), each 32/32. It also reduced growth from Short by .0394 and .0594, winning on 31/32 and 32/32. The largest adjusted probability among these six results was .000493. Both forecast comparisons passed on both groups. The same four regret comparisons against timed GRU and liquid feedback all passed.
* **Where the rule held.** On all three familiar delayed readings and separately on two unfamiliar laws, Three stages and Transport delay, the two-stage model beat the blind regret limit and ordinary SwiGLU on Longer regret and its increase over Short. On Direct, regret fell from .0296 to .0066 but only .0037 of that gain came from smaller growth. It missed the effect size and probability thresholds. On Difference, a sensor subtracting one dynamic response from another, no method passed the blind regret test. Two stages reached .1005 against .1151 for the bound (26/32, adjusted $p=1$). Its **forecast** advantage did pass. An accurate trajectory and the right choice can still come apart.
* **How specific is this to the graft?** Command-rate attention alone and both fixed response banks passed the same five individual action comparisons against ordinary SwiGLU and the bound. Among the unfamiliar systems, the 180-response filter bank reached .0789 regret and .0747 forecast error. It had the decisive advantage over two stages on forecast error and its growth. Regret did not distinguish the two. A prior using the four known training laws nearly solved familiar delayed systems (.00089) but had .1404 on the three unfamiliar laws, with .2899 on Difference. Timing and calibration are important. The evidence does not require a uniquely liquid mechanism.

The two validation rates each qualified 120 of 128 fits. The lower geometric mean ID error, .03853 against .04433, selected .003 before testing. Of the 32 neural models, the blinded prompt and the two-stage nonlinear matching head each failed all 32 ID gates. All 30 others passed every draw. All 1,024 fits and 121,896,960 replayed values agreed exactly. The registered family includes 65,592 two-sided paired comparisons, with separate minimum-effect requirements and a single Holm correction. The five-of-seven pattern is an observation across correlated conditions. Predicting it on other sensors requires a new test.

[Protocol](commission.md) · [Validation](../results/sweeps/commission_validation.csv) · [All 36 methods by panel](../results/sweeps/commission_means.csv) · [Intervals, qualification, adjusted tests and effect sizes](../results/sweeps/commission_contrasts.csv) · [Training group A](../results/sweeps/commission_a/report/trials.csv) · [Training group B](../results/sweeps/commission_b/report/trials.csv)

### What if the clock is part of attention?

The best attention-only control in the earlier [pilot](interval_attention.md) could look at the past when constructing its keys and values. The 32-model experiment had included only its local counterpart. We froze a [matched extension](delayed_attention.md) before seeing the main decision results. Each attention head integrates an exponential or a second- or third-order gamma density over each command, with command-dependent rates. A fourth setting learns a mixture. Cross all four with local or contextual keys and values and with SwiGLU or two exact lag stages in the feedforward positions of both blocks. This extension reuses the original draws.

![Mean regret differences across familiar and new devices](../results/sweeps/matched_attention.png)

| Exponential attention | Both feedforward layers | Familiar delayed regret | Growth | Unfamiliar regret | Growth | Unfamiliar three-stage cascade |
|---|---|---:|---:|---:|---:|---:|
| Local | SwiGLU | .02489 | .01086 | .09368 | .02215 | .11387 |
| Local | Two stages | **.01339** | **.00683** | .09407 | .03068 | .13815 |
| Contextual | SwiGLU | .01956 | .01067 | **.08100** | .01885 | **.09814** |
| Contextual | Two stages | .01600 | .00951 | .08115 | **.01864** | .10064 |

The primary pair was local two-stage against contextual SwiGLU, the respective pilot choices. On familiar delayed systems, the local graft cut mean Longer regret by .00617 (95% interval .00523–.00710), winning 32/32. Its advantage on growth from Short was .00384 (.00287–.00481), 30/32 with adjusted $p=.0074$. It missed the required .005 margin. On unfamiliar systems **contextual SwiGLU won both tests**. Its advantages were .01307 (.01095–.01519), 32/32, and .01183 (.00916–.01451), 30/32. Much of the reversal comes from the three-stage cascade. The contextual control alone reduced regret by .0400 against that local graft. The difference was below .0011 on either of the other two unfamiliar systems. This comparison changes the keys as well as the feedforward layers.

Holding exponential attention fixed at the contextual setting, adding the two stages passed neither regret comparison on either pooled group. On familiar systems the graft did cut **forecast RMSE** and its growth. Keeping local keys, adding recurrence beat the corresponding order-two, order-three and mixture attention models on both regret comparisons on familiar delayed systems. None passed both against all eight attention-only competitors. All eight without recurrence beat the blind bound on both pooled groups and passed the same five of seven individual tests against ordinary SwiGLU and the bound.

All four exponential variants have 48,508 parameters. The primary pair took 2.28 versus .78 ms per forward and 18.24 versus 7.41 s per fit on ML2. Two original exponential models were trained again on every draw. Scores matched exactly and each control was counted once. Recomputing every commissioning input bank matched all 1,792 validation, main and extension trial identifiers. All 512 additional fits and 60,948,480 replayed scalar outputs agreed. We corrected 60,508 additional hypotheses together, separately from the original study.

[All fifty methods](../results/sweeps/erlang_means.csv) · [Paired tests](../results/sweeps/erlang_contrasts.csv) · [Input verification](../results/sweeps/commission_inputs.csv) · [Code](../delayed/__init__.py)

### Does delayed onset itself explain the five wins?

The split across the seven sensors suggested testing whether the gain depends on a slowly rising response, or on sensing an average versus a difference. We [specified these predictions](arrival_transfer.md) before evaluating **new devices and commands**. The 32 trained networks per architecture are reused. In each new system, two processes have different time scales. The reading reports half the sum or half the difference of the two responses with the same additive noise. Each trial crosses three step responses with three time profiles and two signs. The Immediate and Delayed profiles match the time to half response. Fast halves that time and preserves the immediate onset.

![Advantages relative to a planner without calibration on six matched cases](../results/sweeps/goal_dependence.png)

**The five wins did not give us a general rule for delayed measurements.** No tested method simultaneously beat the blind bound, ordinary SwiGLU and its growth on the pooled delayed averages. Two stages reduced Longer regret by 45% versus ordinary SwiGLU and had a smaller change from Short (32/32 and 29/32, adjusted $p$ at most .0202). Both models had *lower* mean regret on the longer commands. The graft's .0581 beat the blind minimum of .0661 on 24 of 32 draws, insufficient under the 18,168 comparisons. The 180-response filter bank reached .0476 and beat the two-stage model on level, but the graft beat it on the change from Short.

| Response | Two stages | Ordinary | Best blind | Two stages, maximize | Best blind, maximize |
|---|---:|---:|---:|---:|---:|
| Fast average | .0271 | .0534 | .0083 | .0106 | .0012 |
| Fast difference | .0442 | .0892 | .0905 | .0389 | .1606 |
| Immediate average | .0322 | .0641 | .0454 | .0143 | .0289 |
| Immediate difference | .0523 | .0885 | .0900 | .0431 | .1669 |
| Delayed average | .0581 | .1057 | .0661 | .0289 | .0629 |
| Delayed difference | .1163 | .1666 | .0794 | .1109 | .1948 |

*Changing the clock.* The additional reduction in regret growth relative to SwiGLU on Delayed average was .0061 against Fast and .0043 against Immediate. Neither interaction passed. Crossing the blind threshold itself depended on the shape. Two stages beat the blind limit separately on the delayed exponential and rational averages and **lost** on the finite-support average. The observed gain on the earlier seven laws should guide experiments, with no presumption that delayed onset is sufficient.

*Changing the request.* With a fixed target, the margin of two stages over the best blind action on Delayed average was .0449 larger than on Delayed difference (32/32). Ask which order gives the largest output instead. This removes dependence on the absolute scale of the goal. The same margin was now .0499 **smaller** (31/32 in reverse). Both paired comparisons passed. This is a reversal in the value relative to the blind oracle, which finds the best action afresh for each request. The raw regret of the model increased on subtraction for both questions. The maximum question became especially difficult for the blind predictor. These tests cannot attribute the change to information alone. Switching the sign also changes signal size and signal-to-noise ratio.

[All 816 means](../results/sweeps/arrival_means.csv) · [Paired tests and changes across panels](../results/sweeps/arrival_contrasts.csv) · [First group](../results/sweeps/arrival_a_receipt.json) · [Second group](../results/sweeps/arrival_b_receipt.json)

## Choosing one measurement for a future question

A device has two inputs and two possible questions. For each question choose between opposite programs to get the larger reading after release. The first question uses two perpendicular drives and then zero. Rotate both drives by a quarter turn for the second question. There is a single opportunity to measure the instrument, during one of twelve earlier commands. The request and both command schedules are public. The two input paths have the same response law and unknown independent Gaussian gains. All results here are from [simulation](sensing_transfer.md).

A frozen forecast encoder chooses a time **before it sees any measurement**. At each time it estimates how much observing the response would reduce uncertainty in the requested comparison, under a linear model on its features. It chooses the largest reduction. Only the sign of the resulting reading is required to make its choice. The model was trained on single-input forecasts with no sampling decisions or action preferences. We supplied the variance calculation and decision rule.

### An information limit that is independent of the network

The two correct answers are signs of independent normal contrasts of equal variance, conditional on the dynamics and commands. Imagine giving the recorder **both true future outcomes** in advance, but withholding which question will be asked until after the recorder sends its bit. Its decoder has two possible pairs of answers, one per message. Four true pairs are equally likely. Even the best code must get at least one question wrong for each of two pairs, a minimum of two errors in eight. A [second calculation](one_bit.md) gives a lower bound of 14.64% for normalized expected output lost, and handles correlated comparisons. Both limits also apply to a recorder that selects any scalar linear measurement of the gains before the question and then receives its full value. They do not cover arbitrary real-valued nonlinear codes, extra observations or a timestamp used as a second private message.

![Decision errors and losses under a single observation chosen with the request known](../results/sweeps/one_reading.png)

**Useful measurement selection was possible on the same five laws.** On the three familiar delayed sensors the two-stage Transformer made 14.03% errors and lost 6.86% of the available output in expectation. Both crossed their respective 25% and 14.64% limits in every training draw. The model picked different times for the two requests in 98.17% of cases. A uniform time gave 26.88% errors. Choosing the time for the other question and then interpreting the measurement for the correct question gave 37.41%. Both increases passed in 32/32 draws. Giving all readings instead cut errors to 3.59%. That is a different information budget.

| Long question | Two stages, error | With perfect sign rule at the chosen time | With all readings | Two stages, loss | Ordinary, error | Fixed cascade, error |
|---|---:|---:|---:|---:|---:|---:|
| Familiar delayed | 14.03% | 14.03% | 3.59% | 6.86% | 15.95% | 11.75% |
| Direct | 28.03% | 21.11% | 6.37% | 22.86% | 33.18% | 23.59% |
| Three stages | 15.60% | 15.53% | 6.11% | 8.45% | 16.28% | 14.86% |
| Transport delay | 15.88% | 15.22% | 14.01% | 9.09% | 15.67% | 15.02% |
| Difference | 36.36% | 26.66% | 23.82% | 32.70% | 33.20% | 39.00% |
| All unfamiliar | 22.61% | 19.14% | 14.64% | 16.75% | 21.72% | 22.96% |

The trained model cleared both bounds separately on Three stages and Transport delay, and failed both on Difference and Direct. No method met the joint requirement on the pooled unfamiliar laws. Two stages beat the 25% error floor there by 2.39 points on average, just short of the required 2.50, and **lost** on normalized output. On Difference, giving the correct sign of the gain-to-question relation still left 26.66% error at the chosen time. The perfect choice of time under known physics would have done better. Bad timing and interpretation both contribute.

**This capability belongs to the measurement protocol more broadly.** On familiar delayed systems, the 14.03% error improved on 18.04% at initialization, but even the untrained mean passed both limits. Ordinary SwiGLU also passed them. The 1.92-point error advantage over ordinary fell short of the two-point minimum. The fixed cascade of two relaxations at rate two beat the graft on both Long metrics. A single relaxation passed both limits on Direct. We inspected simple and untrained controls during design on an excluded draw. The same seven physical laws and trained encoders recur across experiments, so these five successes do not independently validate a selection rule.

[Sampling design and controls](sensing_transfer.md) · [One-bit result](one_bit.md) · [37 methods on nine panels](../results/sweeps/sensing_means.csv) · [63,270 comparisons](../results/sweeps/sensing_contrasts.csv)

### How many sampling times are enough?

One way to turn a pattern into a testable domain claim is to specify the class of devices and the risk that a measurement must guarantee. Here the output is a mixture of earlier commands, with delays between .75 (exclusive) and 1.50 (inclusive). During operation at most a quarter of the mixture comes from delays greater than 1.25. Each input acts on an identical channel. Both are measured through the same two independent unknown Gaussian gains. The delay mixture may change between calibration and operation. We ask which of two programs with opposite drives yields the greater final reading. There are two possible questions, related by a quarter turn.

For a fixed list of candidate times and deterministic choice after learning the question, [a geometric argument](sampling_times.md) gives the exact minimax error. A recorder with two times available cannot do better than 30.12% in the worst case. With three times, **21.79% is attainable**. Both record one noisy sign. This is below the 25% limit facing even a recorder that knows the answers and must send a bit before learning the question. The three times effectively sample three different directions, equally spaced over a half circle. Choose the one nearest the middle of the possible answer directions. The guarantee ends if the allowable slow fraction rises from .25 to about .366. It applies to these distributions, amplitudes, noise and command durations.

We tested whether the earlier calibrated features can perform the selection. For each program require both questions to beat both passive limits for every admissible delay law. **Coverage** reports the share of programs that pass. For each of the same 32 training draws, test 360 rotations with a random common offset and both turn directions. The 720 programs share a model. Only the 32 draws enter the significance tests. Error uses the worst delay separately for each question. The peak column averages each draw's largest error on its grid.

![The error guarantee for two times and three times under increasing uncertainty](../results/sweeps/sampling_limit.png)

| Rule | Coverage | Mean error | Peak error | Mean loss |
|---|---:|---:|---:|---:|
| Midpoint of the arc | 100% | 13.46% | 21.71% | .0492 |
| Assume only command two arrives | 88.59% | 14.24% | 26.78% | .0570 |
| Fixed cascade | 55.69% | 18.27% | 46.27% | .0978 |
| Two-stage Transformer | 45.30% | 21.58% | 51.98% | .1344 |
| Its initial weights | 27.99% | 31.57% | 77.61% | .2593 |
| Ordinary SwiGLU | 42.45% | 21.53% | 62.35% | .1403 |
| Two stages given minimum delay | 47.38% | 20.07% | 45.96% | .1159 |
| SwiGLU given minimum delay | 67.29% | 16.83% | 42.28% | .0827 |

Training improved both coverage and average worst error over initialization on the raw input. Giving the model the known .75 transport time reduced average error by 1.51 points on two stages, positive on every draw but below the required two points. The improvement in coverage missed the adjusted test. With this extra timing information, ordinary SwiGLU beat two stages on both measures. Only the analytic midpoint rule met the planned criterion. Its worst error on a finite grid was slightly lower than the continuous bound. This example shows how an attractive average can hide programs for which a sign cannot reliably be interpreted.

[Protocol](sector_transfer.md) · [All 39 methods and two alignments](../results/sweeps/sector_means.csv) · [All 6,310 tests](../results/sweeps/sector_contrasts.csv)

## What happens if one sampling time is unavailable?

With a fixed experiment the two-time impossibility above is a worst-case result. What if the device can repeat calibration on each new trial and **rotate all its calibration commands by one random angle**? Draw that angle independently of the future program, question and missing time. Choose a single reading after learning them and report its sign. Require both passive limits to be beaten for *each* question and orientation in expectation over this public draw. A favorable rotation alone has no such guarantee.

There is a [sharp solution](spin.md) for expected relative loss. If the delay law is fixed independently of the random rotation, any two of three equally spaced lines can achieve .0708 worst-case loss with continuous random rotation. If the delay law can change with the rotation, that number rises to .1031. Even in the latter case beating the passive .14645 loss limit is possible and entails an error probability below 25%. If we allow as much as half of the response to come from the slow delays, the two optima become .0983 and .1755. In this last case no randomized design of three timestamps with a known omission, under the specified decision and information rules, can beat both passive limits against varying delays. A design that knows which time is missing **before setting the commands** has a different optimum. The derivation gives it separately.

![Worst possible losses for two delay assumptions and the measured effect of a missing timestamp](../results/sweeps/rotating_schedule.png)

We [specified a new assessment](spin_protocol.md) after seeing the original deterministic scores. The tables contain 360 equal rotations with a draw-specific starting angle. For an arbitrary request, round its relative angle to the nearest table entry. The sign and selected time are then determined. A half-degree error is possible. Minimizing over the entire range of this error gives a continuous guarantee for each policy, even for requests absent from the grid. We used both directions of turn and both requests, with and without each single timestamp. The reported means average each fit's worst loss over the fixed 32 draws. These are upper bounds, exact whenever the worst expected correlation is positive. The largest possible gap to the exact loss on any reported case was below .000010.

| Raw inputs, maximum slow mass .25 | Fixed, three times | Fixed, worst omission | Varying, three times | Varying, worst omission |
|---|---:|---:|---:|---:|
| Midpoint of arc | .0299 | .0719 | .0493 | .1032 |
| Use only the second command | .0491 | .0894 | .0583 | .1107 |
| Two stages in both blocks | .1321 | .3061 | .1422 | .3140 |
| Same, untrained | .3769 | .5929 | .3824 | .6015 |
| Timed feedback | .1318 | .3012 | .1419 | .3108 |
| Timed affine | .1394 | .3143 | .1485 | .3241 |
| Ordinary SwiGLU | .1809 | .2814 | .1910 | .2957 |

**Keeping two choices was insufficient for the trained models.** In the primary Fixed test, the two-stage model failed on all 32 draws. Training still reduced loss by .2868 versus initialization, 95% interval [.2371, .3364]. Its mean loss after deleting the first, middle and last times separately was .3060, .1323 and .2517. The first was worst in 31 draws. None of the 27 trained policies met the criterion with a missing time. Both geometric policies did. Supplying the minimum transport time also let a rule that uses the most recent nonzero command pass. The second-command rule with its original assumptions failed at slow mass .50. Even the original midpoint rule missed at .1500. A control designed for .50 has a lower optimum, shown above.

**With all three choices the picture changed.** Under Fixed with slow mass .25, two stages beat the passive floor on all 32 draws. The mean benefit was .01432, [.01244, .01619], adjusted $p=.00000595$. This is 9.78%, just below the required 10%. Two stages beat ordinary SwiGLU by .04873, [.03757, .05990], on 31 draws, adjusted $p=.000113$. Eleven trained alternatives passed the passive test including the effect-size requirement. These included time-aware attention with affine or two-stage recurrence and a low-rank feedback graft. Two filter banks passed as well. Under Varying with the same bound no trained model passed. A filter bank and the two geometric controls still did. Neither the task nor the observed wins require a liquid update.

The random calibration mechanism, the stronger support condition and the attribution tests answer different questions. These are simulated isotropic gains with matching channels. The guarantees average over the random calibration, and the comparisons reuse one set of trained weights.

[32 draws](../results/sweeps/spin_fits.csv) · [All methods](../results/sweeps/spin_means.csv) · [12,776 comparisons](../results/sweeps/spin_contrasts.csv) · [Exact choices](../results/sweeps/spin_choices.csv.xz)

### Does the position of the reading explain the failure?

Each candidate observation measures the projection of the hidden gain onto a line. The lines are 60 degrees apart and guaranteed to represent those directions whatever the allowed calibration delay. Consider the first line. Rotate a question about the second line back by 60 degrees, ask the model to score it at the first line and use this score for the second. This is a change to the *public* calculation. The model can still choose only a physically available reading. No additional private data enter the decision. The [intervention](slot_protocol.md) uses the rotational symmetry of this simulated device. It reuses the frozen scores. We chose First after seeing the omission results.

**The primary explanation failed.** With raw times, fixed delays and one unavailable reading, scoring every candidate at First changed the two-stage model's loss from .3061 to .2997. The mean improvement was .0064, 95% interval [−.0013, .0142]. Using Middle gave .2085 and averaging signed responses over all three positions gave .1505. Only six of the 32 averaged policies passed the individual bound. Reversing the required angular adjustment gave .6159. A consistent direction mattered, but it did not suffice.

**A different result after accounting for transport.** Remove the known minimum delay from both histories as in the original alignment control. First now reduced two-stage losses from .2618 to .1303, below the passive limit in all 32 draws. With varying delays this count fell to 29. Ordinary SwiGLU reached .0911 under Fixed and .1127 under Varying, passing on all draws and beating two stages on 31 draws each. Timing and rotation are doing substantial work. Neither model cleared the adjusted test against its own initialization on either outcome. The recent-command control had slightly lower means than ordinary SwiGLU and the midpoint control retained .0719 and .1032.

There was a recovery with **no supplied minimum delay**. Score each line in all three positions and average the signed square roots of predicted variance reduction. With relative-time attention and ordinary feedforward layers the loss fell from .2405 to .1091 on Fixed and .2555 to .1247 on Varying. Both comparisons and the comparisons with the passive limit passed on 32 of 32 draws, with adjusted $p=.00000792$. There was no saved initialization for this encoder. The midpoint control beat it under both conditions. This is a secondary result about using the known geometry. The model did not learn that transformation.

[Every policy](../results/sweeps/slot_fits.csv) · [Means and deterministic checks](../results/sweeps/slot_means.csv) · [17,004 comparisons](../results/sweeps/slot_contrasts.csv) · [Per-request choices](../results/sweeps/slot_choices.csv.xz)

## A different result with several changing inputs

How far can we take the water result? We tried the same simulated encoders on a [thermal apparatus](https://doi.org/10.5281/zenodo.22753301) and [three flow settings of a pressure apparatus](https://doi.org/10.17632/r92bsc5ksw.2). Each network encoded each control separately, then concatenated the features for one linear fit per sensor. There were four inputs and four temperatures, or two inputs and two pressures. Results below divide each sensor's squared errors by those of persistence **before averaging**, then take the square root. A value of one corresponds to forecasting no change. Each trial uses twelve held settings to predict changes at the end of the next three. Their median historical duration sets the clock. [Protocol and data references](rig_transfer.md)

| Record | Starts | Two stages | Ordinary | Lowest trained mean | Static | Relaxations | Blind limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temperature | 15 | 3.156 | 2.420 | 1.759, elapsed input | 2.793 | 1.699 | .804 |
| Low flow | 156 | 1.273 | 1.030 | 1.003, relative bias | .822 | 1.133 | .669 |
| Medium flow | 124 | .669 | .609 | .590, affine | .603 | .564 | .682 |
| High flow | 123 | 1.369 | 1.135 | 1.103, relative bias | .802 | 1.013 | .684 |
| Equal weight per flow | 403 | 1.104 | .925 | .904, relative bias | .742 | .904 | .679 |

**None** of the 27 trained variants met the full criterion on any panel. Two stages lost to ordinary SwiGLU on all 32 draws for temperatures and for average pressure. Temperature error was especially high on the second channel (5.095). Substituting the previous settings actually reduced the temperature error to 2.258. A static readout of the current settings beat ordinary SwiGLU on average pressure on all 32 draws. The previous-setting control there was worse than giving the two-stage model the true plan. Using the mean of the controls also helped on temperature and two pressure records. A known schedule is useful only when the model can turn its changes into appropriate responses.

There is some genuine use of information at medium flow. Four models including ordinary SwiGLU crossed the blind limit and beat the wrong sensor history. Two stages beat persistence on this record and the mean, previous and switched settings. It did not decisively beat the blind limit. The simple relaxation bank beat two stages here. Using twelve consecutive samples instead of twelve holds reduced temperature error from 3.156 to .975 for two stages, but this change also shortens the observed time span. The 418 overlapping starts do not supply independent instruments. These 26,320 comparisons are about repeated training and deployment on these four fixed records.

[All outcomes](../results/sweeps/rig_means.csv) · [Paired tests including deletion checks](../results/sweeps/rig_contrasts.csv) · [First cohort](../results/sweeps/rig_a_receipt.json) · [Second cohort](../results/sweeps/rig_b_receipt.json)

## Ranking two measured water responses

In an independent [staircase experiment](stair_transfer.md), which of two logged responses to an identical request came closer to the target? The models saw only the rise and four seconds of observations. They ranked the two responses at 8, 12 and 16 seconds. On 80 matched pairs from a [laboratory controller](https://doi.org/10.5281/zenodo.23529910), the two-stage model made **.98%** errors, the lowest trained average. This is a weak basis for a model claim. Using the last reading alone gave 1.04% errors, and a supervised nearest-neighbor control reached .83%. One of the two operating conditions was closer in 95.8% of decisions. No trained alternative beat the last reading on both ranking errors and loss in percentage points of level.

| Comparison | Ranking error | Mean extra distance to target, points | Error on clean windows | Loss on flagged windows |
|---|---:|---:|---:|---:|
| Two stages | .98% | .2551 | 0% | .4081 |
| Ordinary | 1.38% | .1681 | .83% | .2644 |
| Last reading | 1.04% | .0065 | 1.67% | .0026 |
| Supervised neighbors | .83% | .0065 | 1.11% | .0026 |
| Random ranking | 50% | 15.5886 | 50% | 19.6196 |

On the 30 pairs with no outage from 0 through 16 seconds, **17 trained models** made zero ranking errors over all 32 draws. On the other 50, the two-stage model lost in mean extra distance to the last reading (adjusted $p=.000134$). We included the actual sensor zeros. Using future outage flags at prediction time would leak information. Neither the clean nor the flagged slice establishes performance on the true physical height when the sensor was out. These are retrospective rankings, with no control of the real apparatus.

[All outcomes](../results/sweeps/stair_means.csv) · [13,296 tests](../results/sweeps/stair_contrasts.csv) · [Data description](https://doi.org/10.1038/s41597-026-07686-2)

## Can the model tell when to switch inputs?

On the [two-channel challenge](crossover_transfer.md), the device can be tested with one differential pulse. An input that works best at .30 sometimes loses at .80. The first two readings end at .40, before any switch of preference. Compare the ability to pick the better input directly from a simulated record. By construction, one reading is equally likely under both labels for the long question. The Transport case has **identical observations even with two readings**. Its long error must be 50% averaged over switching and stable devices. We integrated the observation noise when scoring.

| Frozen encoder or rule | Two readings, Short | Two, Long | Long if preference changes | Long if stable | Three, Long | Twelve, Long |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary SwiGLU | 13.24% | 37.94% | 71.27% | 4.61% | 27.80% | 28.58% |
| Liquid feedback | 11.46% | 38.05% | 73.29% | 2.81% | 13.64% | 11.71% |
| Timed GRU | 12.49% | 38.91% | 74.79% | 3.03% | 15.42% | 11.64% |
| Two stages | 13.44% | 28.60% | 54.60% | 2.59% | 12.55% | 14.85% |
| Elapsed time input | 10.93% | 27.34% | 51.70% | 2.99% | 13.25% | 11.62% |
| 392 simulated responses | 7.67% | 28.64% | 54.75% | 2.52% | 2.24% | .70% |
| Linear with generator prior | 7.56% | 27.76% | 46.39% | 9.13% | 2.15% | .72% |

**The primary prediction failed.** The reduction in Long errors for two stages against ordinary SwiGLU passed narrowly (29/32, adjusted $p=.0484$). The change from Short did not (25/32, adjusted $p=1$). The average error over both deadlines on switching devices fell from 42.57% to 34.55% but this missed the adjusted test too. All 36 methods exceeded the allowed 40% on the long decision when the best input changed. Two stages missed it by 14.6 points. The 32 training and test draws, four laws and two orders contribute equally. A third observation comes at .60, after the reversal. It is a different information budget.

**How much could a better linear readout gain?** For fixed schedules and deadlines every calibrated Ridge rule makes this decision using the sign of a weighted sum of two readings. We [bounded the best score over every direction](crossover_limit.md) by integrating Gaussian noise over a grid and controlling interpolation error. On each of the 32 test draws we allowed a separate direction for each law and also a single direction shared across laws. The following intervals concern numerical approximation to the *mean of those optima*. They are rounded outward. Sampling uncertainty is separate.

| Long decision | Lower limit | Achievable by a direction on the grid | Two stages |
|---|---:|---:|---:|
| Direct | .0449% | .0512% | .73% |
| Cascade | 4.2736% | 4.2743% | 27.07% |
| Deep | 34.0623% | 34.0624% | 36.59% |
| Transport | 50% | 50% | 50% |
| One direction for all four | 26.3200% | 26.3220% | 28.60% |

A much better linear decision is available specifically on Cascade. With the law hidden, even the best grid direction gains only about one point against the best tested network on the overall mean. A good overall error can coexist with missing most changes of preference. Before opening these results we designed a [separate experiment](early_transfer.md) on learning directly from noisy readings under early-only supervision. Its inputs, training distribution and error calculation differ.

[Method means](../results/sweeps/crossover_means.csv) · [36,450 comparisons](../results/sweeps/crossover_contrasts.csv) · [All numerical brackets](../results/sweeps/crossover_limit.csv) · [Gaps from the best possible direction](../results/sweeps/crossover_excess.csv)

## Can a model anticipate a reversal it has never seen?

A fast input leads at .30. At .80 it may have fallen behind. The simulator pairs the two possibilities so that the **first reading is identical**. Even with the exact rates, the first observation offers no help in choosing at .80. Now give a model two noisy responses to one pulse, at .20 and .40. Across the entire training set no preference ever reverses. Half of test devices reverse between .43 and .57. We simulate a random wiring and ask which input to choose, both early and late.

The earlier calibrated model is constrained by a useful fact. Give it a fixed command sequence, and its final readout is linear in the two measurements. Even if the encoders are arbitrarily complex, choosing between the two forecasts divides the plane along a straight line. What if we feed the network the observations directly?

We trained 16 neural forecasters per draw on early levels and early backward differences only. One rule asks the network for the level at .80 directly. A second uses the model at a familiar time, .40, and continues its predicted slope for another .40. This continuation is an explicit assumption. We had tried it on a separate simulation using late answers during **design**. No model was trained or selected on those answers. The symmetric variants average the result over both ways of connecting the wires, undoing the sign change.

**How good is the best possible line?** For each test population of 8,192 points let the comparator choose the bias and both coefficients using all 8,192 late answers. The [exact sweep](early_affine.md) counts the best partition over orientations at every pivot. The [witnesses](../results/sweeps/early_lines.csv) reproduce these minima with integer arithmetic. A line through the origin averaged 26.26% errors across the 32 draws. Adding the intercept brought this to **26.08%**. These empirical answers are stronger competitors on each fixed set than fitting a line on early data. They say nothing by themselves about future populations.

![Late choices and failures on the switching and stable sets](../results/sweeps/early_decisions.png)

On timed feedback the projected choice reduced late errors from 33.19% to **25.10%**, an 8.08 point difference with a paired 95% interval of 6.52 to 9.64. This cleared the origin-constrained line by 1.16 points. With a free bias the gain fell just short of the one-point criterion at .973 point, despite 28 wins in 32. Fixed-clock feedback reached **24.43%**, beating the unrestricted line in 32 of 32 draws by a mean of 1.65 points (1.43 to 1.87, adjusted probability $6.71\times 10^{-8}$). The symmetric SwiGLU, GRU, affine relaxation, delta and CfC variants passed too. A nonlinear lookup using only the early training labels at the nearest 64 points gave the lowest mean, **23.72%**. The feedback-specific claim failed.

**Where does it work?** Timed feedback with projection made .17% late errors with a single lag, 14.93% with two lags, 35.32% with three, and exactly 50% with transport. In that last group even both measurements together are identical across opposite late answers. With shifted rates and later crossings, timed feedback made 33.53% errors versus 31.92% for the best line. Neighbors still cleared that line, but failed on the same cases with both measurements and noise halved.

**Could the model make both choices correctly?** For timed feedback the risk of at least one error was 5.39% on stable pairs and **54.30% on reversals**. All 32 switching risks exceeded 50%. None of the twenty methods passed the planned test for both kinds of device. Changing only the projection horizon to 1.60 left the correct late choices unchanged by construction. It reduced the corresponding reversal risk to 39.26% at the cost of raising the stable risk to 18.24%. This is an exploratory observation about how the slope is weighted. It does not rescue the .80 test.

The main analysis covers 3,832 tests. The separate affine extension was specified while the first cohort was running, before opening either result. Its 144 comparisons have their own correction. Both studies use the same draws. All 512 fits and 167,772,160 scalar predictions passed replay.

[Training information and design pilot](early_transfer.md) · [All means](../results/sweeps/early_means.csv) · [Primary tests](../results/sweeps/early_contrasts.csv) · [Free-intercept tests](../results/sweeps/early_affine_contrasts.csv)

## Learning a joint decision before any reversal

**A different experiment made a reversal predictable.** Use two separate trials from rest, each lasting .40. The common trial drives both channels together. The differential trial drives them in opposite directions. Measure one final reading from each, with independent noise. For every pair of signs and orders, seeing just one reading leaves a 50% error rate at the late deadline. Even scoring the readings separately with any two functions and adding their scores before thresholding cannot get below **25% errors**. The four inputs form a rectangle with opposite required labels on adjacent corners. The two diagonal sums of scores coincide. [The proof includes ties](joint.md). This setup costs a reset and a second trial.

Train the models to estimate three early levels or an early slope and two levels. Project the latest slope to .80. Training supplies no changes of winner. In the primary comparison impose the correct sign symmetry under exchanging channels by combining two evaluations. Last-layer feedback chose incorrectly at .80 in **14.94%** of cases. The mean gain over the additive bound was **10.06 points** (paired 95% interval 9.79 to 10.34, all 32 draws, Holm probability .0000082). Early error was 7.25%. It missed at least one deadline on 28.30% of switching and 7.59% of stable cases, passing all four criteria.

![The decision limit and errors by type of response](../results/sweeps/joint_choices.png)

Feedback still passed without attention at 15.68% late error. Removing both attention and cross-token recurrence left the pointwise control at exactly 50%. The interaction is real but many implementations can express it. With attention, SwiGLU achieved 15.25%, GRU 15.17% and affine relaxation 15.27%. None of the three comparisons credited feedback. The 64-neighbor estimator reached 13.58% and sacrificed less output. The ordinary late error gap to neighbors fell short of two percentage points even though neighbors won every draw.

| Test | Feedback late error | At least one error on switches | At least one error on stable devices | Methods passing all four criteria |
|---|---:|---:|---:|---:|
| Original | 14.94% | 28.30% | 7.59% | 32 of 34 |
| Half amplitude and noise | 18.04% | 35.35% | 7.31% | 26 of 34 |
| Double amplitude and noise | 16.73% | 23.89% | 13.74% | 32 of 34 |
| New rates and crossover range | 40.63% | 73.58% | 11.78% | 0 of 34 |
| New response law | 13.83% | 18.42% | 9.24% | 32 of 34 |

The aggregate hides a specific exception. On the original laws from one to three stages, feedback's late errors were .81%, 7.49% and **49.11%**. With a transport delay the error was 2.33%. Every method missed at least 46% on three stages. In a [subsequent analysis](joint_information.md), integrating fresh Gaussian noise on the finite three-stage population put the lowest possible expected error between 25.12% and 25.33%, even when the law is known. Feedback was substantially worse.

**The shifted population retained information.** Pooling all laws and hiding the particular law and nuisance triple, an observer given the exact test distribution could reach 6.49–6.70% expected late error on shifted rates. Even with perfect early levels our fixed linear projection made **37.28%** errors overall, all on switches. This diagnostic isolates a limitation in extending the early slope. A better estimate of that slope alone would still fail the decision test.

The 1,024 neural fits and replay used .794 ML2 GPU-hours. All 301,989,888 outputs replayed exactly. [Protocol](joint.md) · [Means](../results/sweeps/joint_means.csv) · [17,510 tests](../results/sweeps/joint_contrasts.csv) · [Noise-averaged bounds](../results/sweeps/joint_information.csv)

## Which quantity should be extrapolated?

![The ordinary lead rises while the normalized lead falls](../results/sweeps/ratio_winner.png)

After the shifted-rate failure we tried a change of coordinates. Let $A,B$ be two competing responses. The difference $A-B$ can grow even as the leading channel loses its share. When the sum is positive define $R=(A-B)/(A+B)$. Its sign gives the same winner. Imagine estimating $R$ at .30 and .40. Extend this short slope to .80 by predicting the sign of $5R(.40)-4R(.30)$.

**With exact ratios that sign is correct on a continuous family**, with more than .02 margin. The [proof and executable certificate](ratio_bound.md) cover one to three equal stages per channel, any delay between zero and .20, slow rates .8 to 2, fast rates 2.8 to 5.4 and switch times .43 to .67 or no switch at equal gains. This includes the entire rate shift plus intermediate delays and cross-combinations of rates. Multiplying both channels by the same arbitrary positive gain at each time leaves every choice unchanged. The [rational calculation](../results/sweeps/ratio_bound.csv) checks 14,428 boxes of continuous inputs. It does not rely on counting successes in a random sample.

The previous forecasters were trained on differences. They never had to predict the earlier sum, and the calibration contains only the last noisy pair. A guarantee for clean ratios **does not establish that a neural model can estimate them**. Even with perfect ratios the result can fail on a different shape. At rates 2 and 4.6, replacing the three-stage response by $x^3/(1+x^3)$ makes the forecast negative on a stable case with positive true response.

## Can a learner recover the ratio from the last noisy pair?

We [added supervision at three early times](shares.md) and kept the test measurements at .40. Each model now estimated both raw and normalized responses at .30, .375 and .40. From those same six predictions we continued either slope to .80. Training included no responses past .40. The extra ratio labels give information that was missing from the earlier training set. We tested 40 neural configurations and eight numerical controls over 32 paired draws. All 1,280 ML2 fits qualified on raw differences and replayed exactly.

The preselected Transformer used signed targets, equal input scaling and liquid feedback in its last feedforward layer. Each row gives that model's mean percentage of mistakes. The last two columns count a miss at either deadline, separately for systems that switch and systems that stay with the same input.

| Population | Early | Raw from .30 | Raw from .375 | Ratio from .30 | Either, switch | Either, stable |
|---|---:|---:|---:|---:|---:|---:|
| Usual | 7.53 | 23.73 | 16.08 | 14.71 | 19.40 | 15.40 |
| Shifted rates | 4.37 | 42.68 | 39.80 | 34.16 | 65.16 | 8.17 |
| New delays | 15.14 | 29.83 | 25.09 | 21.80 | 35.50 | 21.57 |
| Both changes | 11.04 | 47.60 | 42.31 | 39.32 | 76.05 | 14.66 |
| Rational response | .65 | 22.33 | 12.51 | 15.31 | 17.59 | 13.15 |

The [25% floor for additive decisions](joint.md) concerns late mistakes. On Delay the normalized rule beat it on all 32 draws, by 3.20 points on average (95% interval 2.78 to 3.62, Holm .000028). It also beat **both** raw projections. The model met the four decision thresholds on Usual, Delay, Novel and Half. Other architectures shared this capability. On Delay the ordinary Transformer got 21.35% late error. Nothing here requires feedback.

Changing the rates broke the prediction. **None of 48 methods** cleared the full criteria on Shift or on Compound. The MLP using magnitudes averaged 22.23% late mistakes on Shift but missed the corrected evidence threshold. With both changes, the chosen Transformer missed at least one deadline on 76.05% of switches. A proof with clean early ratios cannot recover absent information or correct biased estimation of a trend.

[All seven populations](../results/sweeps/share_means.csv) · [59,808 comparisons](../results/sweeps/share_contrasts.csv) · [Neighbor methods](../results/sweeps/share_controls.csv)

## When can unlabeled devices change the answer?

Two different ambiguities affect the early forecasts. A change in the range of responses can break a threshold learned from one simulator. A change in instrument gain can make the late decision impossible from the observations of one device alone. We introduced the second problem deliberately to test what independent references can buy. This is a separate experiment with **more information**.

Suppose the common reading has an unknown positive multiplier after measurement noise. Take the same multiplier across a batch. Even an oracle given the two candidate common levels, differential wiring, response parameters and actual measurement noise must decide between the two possible orders. Both give the same differential reading. Choose the logarithm of the gain uniformly from $[-\log 16,\log 16]$. When the candidate levels have the same sign, their two possible log magnitudes occupy overlapping intervals. [Half the fractional overlap](peer_scale.md) lower-bounds the optimal error conditional on those parameters. This argument also lower-bounds worst-case error over fixed gains. It does not give a lower bound at any particular gain.

A reference device supplies only the same two readings at .40, taken in separate runs from rest. For the early choice use the sign of the differential reading. Switch at .80 if the target common reading divided by the absolute differential reading exceeds the median of that ratio over the reference devices. This rule uses knowledge of the family. The common multiplier cancels for any positive value. Each reference is independent of the target, with a fresh law, parameters, orientation, switching status and noise. It shares the population and instrument gain. Nothing is observed after .40.

![Errors with 127 peers and lower bounds for a single device. With 63 or more references the worst upper bound cleared 23 percent.](../results/sweeps/peer_cost.png)

| Simulation | One-device lower bound | 127 references | Gap after uncertainty | 127 common readings only | 25% switches among peers | 75% switches among peers |
|---|---:|---:|---:|---:|---:|---:|
| Usual | 28.22 | 12.99 | 13.96 | 24.19 | 22.23 | 21.74 |
| Shifted rates | 36.35 | 11.37 | 23.72 | 31.70 | 22.04 | 19.91 |
| New delays | 26.71 | 21.33 | 4.11 | 32.74 | 29.65 | 24.36 |
| Both changes | 35.48 | 20.19 | 14.01 | 36.79 | 29.46 | 21.93 |
| Rational response | 33.49 | 13.05 | 19.17 | 5.53 | 18.53 | 18.64 |

Each entry gives a percentage of wrong late decisions, or a difference in percentage points. The gap subtracts the upper limit for the reference rule from the lower limit for the bound. Each population has 131,072 independent trials. One trial averages four matched alternatives. All limits use a common 99% simultaneous confidence statement over the five populations and sensitivity checks. For the primary method, the largest upper limit for a miss at either deadline in any subgroup was 26.29%. Using 63 references also passed all criteria, at the cost of 126 extra early readings per independent decision. With 31 references the upper limit for late error on new delays was 23.53%, beyond the fixed 23% target. A shared reference batch could amortize measurements, but its decisions would then be correlated.

The gain condition and prevalence matter. With a 16-fold range of possible gains instead of 256-fold, the bound fell to 10.61% on new delays. Changing the peer switching prevalence in either direction broke the result. Also the common reading alone worked especially well for the rational law. These synthetic experiments establish a use for matched reference populations. They give no evidence of a need for a trained model, or of transfer to outside data.

[Fixed protocol](peer_scale.md) · [155 estimates and simultaneous limits](../results/sweeps/peer_scale.csv) · [Raw draw digests](../results/sweeps/peers_references.json)

### Can a frozen model use the same references twice?

[Predictions made before evaluation](cohorts.md) · [Frozen weights](../results/sweeps/cohort_weights.json) · [All means](../results/sweeps/cohort_means.csv) · [5,635 paired comparisons](../results/sweeps/cohort_contrasts.csv)

**Yes, if we use the right early output.** Take the same forecasters trained only on observations up to .40. Each predicts a difference $D$ and a ratio $D/C$ at three early times. Test all 512 trained models in a new simulation. As above, one of the two measurement channels can change scale by an unknown multiplier common to every device in the batch. Use 127 independent reference devices to match the median absolute reading of each channel to the corresponding training median. That costs 254 early readings. Neither the models nor the user making the decision sees any outcomes on those references.

There are two ways to use these calibrated forecasts. **Project** extends the predicted ratio's trend from .30 and .40 to decide the sign at .80. **Rank** uses the sign of the predicted difference at .30 for the first answer. Multiply that sign by the predicted ratio at .40. Reverse the answer at .80 if the resulting score falls below the median reference score. These rules are supplied by us. The Transformer passes over each pair of readings separately. The comparison across devices happens outside it.

![Paired reductions in late errors and results with ordinary attention, GRU, MLP and analytical comparisons.](../results/sweeps/peer_models.png)

| Wrong late decisions, % | Usual | New rates | New delays | Both | New law |
|---|---:|---:|---:|---:|---:|
| Signed feedback, Project | 15.23 | 18.87 | 26.30 | 29.02 | 12.78 |
| **Same weights, Rank** | **13.30** | **13.83** | **21.91** | **20.49** | **11.77** |
| Same weights, rank the level instead | 52.79 | 50.27 | 53.07 | 50.94 | 54.58 |
| Folded feedback, Rank | 12.98 | 23.54 | 22.28 | 25.09 | 9.70 |
| Signed SwiGLU, Rank | 13.23 | 13.82 | 21.45 | 19.77 | 11.68 |
| Signed GRU, Rank | 13.32 | 14.06 | 21.89 | 20.69 | 11.76 |
| Signed MLP, Rank | 13.47 | 13.68 | 21.36 | 19.38 | 15.67 |
| Observed ratio, no model | 12.98 | 11.48 | 21.50 | 20.23 | 13.03 |
| Observed common reading alone | 24.13 | 31.83 | 32.71 | 36.93 | 5.52 |

On new rates, Rank avoided **5.04 errors per 100** relative to Project on the same liquid Transformer (paired 95% interval 3.63–6.45, 29/32 wins, Holm $p=.00446$). With new delays as well, the gain was **8.52** (6.93–10.12, 32/32, adjusted $p=.00000262$). The new-delay comparison alone also passed. Neither Usual nor the rational law reached the minimum two-point gain. The primary Rank rule cleared the four planned tests in every population. Even in its worst population, early error averaged 15.06%, and the chance of at least one wrong answer averaged 27.41% for switching devices and 26.93% for stable ones. All 512 models passed the ordinary performance check.

**What mattered?** Ranking the raw level failed the late test everywhere. All seven Signed architectures that can combine the readings passed all five populations by ranking the ratio. No Folded version did. Signed training imposes reflection symmetry, while Folded fits magnitudes and restores the measured sign. For feedback, Signed won by 9.71 points on new rates and 4.59 on both changes. Folded won by 2.07 on the new law. The local SwiGLU model cannot combine the readings and made exactly 50% late errors. Local feedback could combine them without attention. The liquid Transformer had no qualifying late advantage over ordinary SwiGLU. Using the observed ratio directly even beat it by 2.35 points on new rates. The comparison supports a use for early predictions calibrated against peers and gives no reason to prefer this graft.

Each of 32 independent training draws has a new bank of 256 reference groups per population. Each group serves 32 matched target quartets. We pair by training draw to retain the dependence within each group and across methods. Neither the four alternatives nor the shared references count as independent replications. No peer IDs or other targets are supplied to the predictor. The balanced population and shared gain remain assumptions. The analytical observer also passed on every population.

## Should the slower training run continue?

Suppose two configurations have completed 20 epochs each. Their gap in validation accuracy was larger ten epochs ago and has now narrowed to at most two percentage points. The same configuration still leads. If there is room for only one to reach epoch 40, should it be the one catching up? A forecasting model trained solely on two physical response curves suggested a hypothesis about these **close races**. We froze the hypothesis after inspecting only metadata and prefixes of [LCBench](https://doi.org/10.6084/m9.figshare.11662422.v1). All results here use actual validation histories on a fixed 50-epoch schedule.

There are 35 datasets and 2,000 configurations per dataset. Pair the configurations once and use the same disjoint pairs on each dataset. In every comparison supply the accuracy gap at 10 and its change from 10 to 20, converted to fractions. Ask for the sign of the gap at epoch 40. Show each pair both ways. A true or predicted tie costs half a mistake. Accuracy lost is the absolute final gap multiplied by this cost, in percentage points. Average over a dataset first and weight each dataset equally.

![Decisions to stop the current leader on recorded learning curves](../results/sweeps/learning_choices.png)

**The transfer failed.** On the 4,698 close cases the fixed-clock feedback model with projection disagreed with the leader **98.72%** of the time. It made **72.75%** errors versus **26.62%** keeping the leader. The additional error of 46.13 points had a paired 95% interval of 45.62 to 46.63. The mean accuracy sacrificed was .918 versus .371 points. Both comparisons favored keeping the leader in 32 of 32 draws and on 34 of 35 datasets. Each adjusted probability was .00000303. Both also held under every one-dataset omission. For the only exception, car, the group had just 28 cases. Sixteen reversed. This is insufficient evidence for a use case of its own.

**The difference between recognizing reversals and anticipating one.** Among 977 strict reversals the model missed just 1.81%. It also made errors on 98.22% of the 3,626 stable cases. There were 95 ties. These subgroup fractions pool pairs. Thus they differ from averages that weight each dataset equally. The problem is visible even without looking at labels. The simulation-trained predictor almost always picks the trailing run.

| Rule | Close errors | Accuracy lost on Close | All errors | Accuracy lost on all |
|---|---:|---:|---:|---:|
| Stay with the leader | 26.62% | .371 | 8.26% | .132 |
| Fit a trend coefficient on other, earlier histories | 27.53% | .365 | 8.44% | .138 |
| Linear in epochs | 56.07% | .712 | 23.15% | .862 |
| Linear in inverse epochs | 32.85% | .420 | 10.35% | .206 |
| Sensor MLP queried directly | 27.18% | .382 | 8.57% | .138 |
| Fixed-clock feedback queried directly | 49.35% | .630 | 15.51% | .511 |
| Fixed-clock feedback with projection | 72.75% | .918 | 42.59% | 2.848 |
| Timed feedback with projection | 72.40% | .915 | 41.25% | 2.838 |

Restricting the projected model to close cases and holding the leader elsewhere still increased full-panel loss to .213 points. On other cases, its additional mistake rate was smaller at 31.38 points and its additional accuracy loss was much larger at 2.932 points. Consequently the two interactions point in opposite directions. No simulation-trained rule passed the two required comparisons.

The 32 paired training draws quantify variability on the **same** recorded histories. These outcomes do not establish a result for other datasets, hyperparameter distributions or schedules. All decisions are retrospective. There is no measured saving in compute. The [one-of-ten test](ranking.md) uses data from this same archive and was specified before opening the epoch-40 results. It trains new models on disjoint configurations and datasets using only the first 20 epochs.

[Data and protocol](learning_transfer.md) · [47 methods](../results/sweeps/learning_means.csv) · [Per dataset](../results/sweeps/learning_tasks.csv) · [6,510 tests](../results/sweeps/learning_contrasts.csv)

## Picking one training run out of ten

**24 of 40 neural rules improved forecast RMSE. None picked better runs on average.** Split the 35 LCBench datasets in two. Learn how early trajectories grow on one group and predict the other, switching roles to cover both. Keep all 1,000 evaluation configurations out of fitting on either side. The models learn to forecast 2.5 times as far out as their last reading, using labels only through epoch 20. At test they see epochs 5, 10, 15 and 20. Compare the chosen run with the best at epoch 50 in each of 3,500 pools. The paired pool test was [fixed](ranking.md) before the preceding results and uses some of the same data.

![Forecast and decision quality for 40 rules and the current leader](../results/sweeps/ranking_choices.png)

The current leader had 24.09% errors, losing .235 points of validation accuracy. It beat all 49 other rules in both overall means. Scaled timed feedback reduced forecast RMSE from 4.077 to 3.790 points but missed the best run 30.60% of the time and lost .516 points. Its excess error was **6.51 percentage points** (95% paired interval 6.15 to 6.86) and excess loss **.280 points** (.263 to .298). Both losses held in all 32 draws, with Holm probabilities below .000005. Scaled SwiGLU beat feedback by 2.19 percentage points of errors and .107 points of loss. All 40 neural rules passed the validation requirement.

Where did the apparent forecasting gain go? Looking within the 35 datasets, feedback improved forecast RMSE on 24. On **19 of those 24**, it made more mistakes and sacrificed more accuracy. On the four where both decisions improved, Fashion-MNIST, christine, kr-vs-kp and sylvine, ordinary SwiGLU also improved both. These four were identified after scoring. The changed decisions include recoveries on 792 pools whose leaders all fell behind, but a user at epoch 20 cannot identify this subset from the outcome.

For the prespecified 2,324 close pairs, keeping the leader made 24.87% mistakes and lost .371 points. Feedback made 27.76% mistakes and lost .333 points. The small gain in loss did not meet the threshold. Even the scaled MLP at 23.42% and .290 failed the joint criteria. Other pairs and the interaction test did not establish specialization.

The two forecasts per seed for the disjoint dataset groups constitute one paired draw. They do not add 35 independent replicates. Each candidate set would use 230 epochs under this policy, regardless of the ranking method. The retrospective comparison measures no compute saving. Training and checking the 1,280 forecasters themselves took **1.099 ML2 GPU-hours**, including replay. All 197,120,000 forecast values replayed exactly. These results leave methods trained directly on late rankings untested.

[Protocol](ranking.md) · [50 rules](../results/sweeps/ranking_means.csv) · [Per dataset](../results/sweeps/ranking_tasks.csv) · [9,520 tests](../results/sweeps/ranking_contrasts.csv)

## Which part of the model transfers to new battery pulses?

[Recorded measurements](pulse_data.md) · [Encoders](pulse_calibration.md) · [Numerical controls](voltage_controls.md) · [Decision rules](voltage_confirmation.md) · [All fits](../results/sweeps/pulse_transfer/fits.csv) · [All 4,662 comparisons](../results/sweeps/voltage_contrasts.csv)

A Transformer can estimate the coefficients of a response model from twelve voltage readings on an unseen device. The strongest difference came when the **schedule of future and past inputs changed**. Simply asking for fewer predictions along a familiar path produced no reliable difference in degradation between models. The specific liquid graft failed its primary test.

Use the [Gasper et al. data](https://doi.org/10.5281/zenodo.14597394) for an open-loop forecast. Train on 39 devices, validate on 12 and test on another 24. For each window the input includes 12 one-second observations and a nominal current schedule. Receive no new measurements once the forecast starts. Score four endpoints, compute a voltage RMSE per device using every qualifying record, then average devices. The same 24 devices provide 2,595 records under familiar commands and 2,512 under unfamiliar ones.

| Mean RMSE in mV | Familiar, two calls per slot | Same path, one call | New holds, one call | New holds, two calls |
|---|---:|---:|---:|---:|
| Last reading | 167.98 | 167.98 | 164.36 | 164.36 |
| Refit | 50.68 | 50.68 | 57.58 | 57.58 |
| Direct SwiGLU | 37.78 | 38.71 | 53.98 | 52.24 |
| Direct liquid | 38.03 | 38.77 | 53.02 | 52.04 |
| Direct two stages in both blocks | 36.91 | 37.69 | 50.50 | 49.89 |
| Fixed MLP | 39.14 | 39.14 | 72.47 | 72.47 |
| Fixed SwiGLU | 36.37 | 36.37 | 49.46 | 49.46 |
| Fixed liquid | 37.13 | 37.13 | 50.38 | 50.38 |
| Learned GRU inside the Transformer | 36.35 | 36.35 | 49.76 | 49.76 |

![The fixed response Transformer improves on the MLP by 16 to 43 percent on each of 24 held-out devices under unfamiliar commands. Its advantage is smaller under familiar commands.](../results/sweeps/pulse_encoders.png)

**Shared response rule.** Fixed predicts six coefficients once from the history. They weight the change in commanded input, its integral and the change in four exponentially smoothed inputs. Learned also adjusts the time constants. These computations give the same answer when subdividing a constant input in exact arithmetic. The MLP sees the same history flattened. Direct predicts the voltage changes with the Transformer itself.

With Fixed SwiGLU the advantage over Fixed MLP went from 2.77 mV to **23.01 mV** on the new schedules (unadjusted 95% paired interval 21.69–24.33). The difference in degradation was 20.23 mV (18.85–21.62). Both passed the full criteria, with 24 of 24 training draws and all 24 seed-averaged devices in the same direction. The adjusted sign probabilities were .00056. All five Transformer encoders in each of Fixed and Learned passed both comparisons against their respective MLP. Each paired advantage was at least 21.17 mV on unfamiliar commands. None reached the declared effect size against that MLP on the familiar one-call grid. The new holds change the observed inputs, time spans, levels and intervening commands together.

**Device scale matters.** The single validation module of type B scored 704.79 mV with Fixed SwiGLU and 587.24 with Fixed MLP. That one result reversed the ranking in validation (74.45 against 66.03). On the other eleven validation devices SwiGLU led 17.14 to 18.65. On the new test schedules, type means A through D were 28.83, 214.81, 26.80 and 23.43 for Fixed SwiGLU versus 41.20, 316.89, 37.65 and 35.45 for Fixed MLP. Dropping any one type left a gap of at least 11.71 mV. The original comparison remains sensitive to capacity. The two encoders have 48,006 and 28,806 parameters including the output head. The MLP took 2.02 s per fit and the Transformer 4.33 s on average.

**What can we credit to recurrence?** On the same familiar path with fewer calls, direct liquid averaged 0.067 mV worse than direct SwiGLU. Across all 666 pairs no difference in degradation from this change passed. On the unfamiliar path direct liquid improved by just 0.95 mV. The two-stage graft reduced the rise in error by 2.46 mV, but cut absolute error by only 6.4%, short of the required 10%. Fixed SwiGLU beat the validation-selected Refit by 8.12 mV on these schedules, yet Refit had a smaller rise. Thirteen methods beat Refit, none passed against direct SwiGLU here.

All 720 models given full histories passed the ordinary validation gate. Only three of 144 fits hiding earlier voltages passed. The all-seeds requirement excludes these comparisons from positive claims. Of 4,662 decisions, 319 passed across metrics and directions. The 24 paired seeds quantify fitting variation on these recordings. They cannot establish accuracy on a population of future devices. We have evidence for a difference between encoders under unfamiliar commands, with no specific liquid advantage or demonstrated health or control application.

## Moving a current change by one position

[Fixed test](regrid.md) · [Recorded voltages](https://doi.org/10.5281/zenodo.14597394) · [480 fits](../results/sweeps/regrid_pulse/fits.csv) · [2,792 comparisons](../results/sweeps/regrid_contrasts.csv)

The earlier new schedule changed several things at once. Here we tested a more precise prediction. Training histories put input changes only after the fourth or eighth reading. If an MLP relies on this alignment, moving the reading times around a step should hurt its forecasts even if the underlying commands stay the same. A shared rule across positions could help.

The new file has 1,293 Static PsRP 1 recordings on the same 24 test devices and measurement sessions. We formed 18,102 windows. In every window we kept the starting voltage, underlying commands, four measurement deadlines and all six response features fixed. Beginning with 12 readings one second apart, we removed the second or penultimate reading and inserted one from the file at 2.5 or 8.5 seconds. **Same** uses both changes early or both late. **Moved** uses one early and one late, so the input steps occur one position earlier or later in the sequence. The two comparisons share the same deletions, insertions and interval lengths in aggregate. Which voltages coexist in the history can still matter.

![Example sampling times for the four changes to the history. Errors increase for the two flattened encoders.](../results/sweeps/moved_readings.png)

| History encoder | Parameters | Same | Moved | Increase | Drift from uniform on Moved | Previous PsRP 2 |
|---|---:|---:|---:|---:|---:|---:|
| Flat MLP | 47,622 | 42.13 | 51.66 | 9.54 | 21.85 | 71.07 |
| Larger MLP | 96,566 | 42.34 | 51.62 | 9.28 | 20.98 | 70.36 |
| Flat MLP on first differences | 47,622 | 48.54 | 79.10 | 30.56 | 47.71 | 70.25 |
| Flat MLP after interpolation | 47,622 | 42.09 | 42.09 | 0.00 | 0.12 | 71.07 |
| Transformer | 48,006 | 40.14 | 40.35 | 0.21 | 3.20 | 50.22 |
| Transformer with liquid feedback | 47,934 | 40.55 | 40.71 | 0.16 | 2.93 | 50.67 |
| Transformer with two stages | 47,910 | 40.09 | 40.26 | 0.16 | 2.91 | 51.44 |
| GRU | 47,586 | 38.22 | 39.58 | 1.36 | 8.42 | 61.54 |
| Pooled observations | 47,898 | 50.11 | 50.58 | 0.47 | 6.15 | 63.71 |
| Pooled observations with changes | 48,198 | 37.85 | 38.22 | 0.37 | 4.45 | 54.88 |

All errors in mV, averaged over devices and 24 new training draws. Drift compares forecasts on two versions of the same window. The last column uses the **previously tested** PsRP 2 file. These encoders all predict coefficients of the same response equation. The 480 learned models, including other controls, passed the validation gate. All 211,196,160 saved outputs replayed exactly.

**The prediction held.** On Moved the ordinary Transformer beat the matched MLP by 11.32 mV (paired 95% interval 10.12–12.51). Its advantage grew by 9.33 mV from Same (8.45–10.22). Moved itself cost the MLP 9.54 mV (8.66–10.42). These three effects and each direction of movement passed on all 24 draws and all 24 seed-averaged devices (Holm .00033). The larger MLP gave the same decisions. On the previous unfamiliar schedules the capacity-matched Transformer advantage was 20.84 mV (19.74–21.95).

**Repair and limits.** Linear interpolation back to the original grid reduced the matched MLP's Moved error by 9.58 mV (8.69–10.46). The missing integer reading is inside a constant hold, and the new half-integer sample is unnecessary for its interpolation. This makes the average interaction zero by construction. The aligned forecasts differed from those using the actual missing voltage by 0.12 mV RMSE on average. The remaining Transformer lead of 1.74 mV missed the threshold. That repair alone cannot help on the previous PsRP 2 schedule, which already has regular history times.

The ordinary Transformer beat both numerical baselines on Moved, including Refit by 4.64 mV. It could not establish an advantage over the standalone GRU or the shared MLP that pools observations with their successive changes. The latter reduced Moved error by 12.36 mV against pooling without changes, whereas flattening just the differences was particularly brittle. Liquid feedback and two-stage recurrence both missed the criteria against ordinary attention. We can locate a specific vulnerability to sampling position. Neither recurrence nor attention appears necessary for this particular repair.

## Can a model trained on individual devices use just their difference?

Imagine the recorder discards both voltage traces and keeps only their difference. Given the past difference and the planned current pulses, which device's voltage will change more? We constructed this question digitally from [Gasper et al.'s measurements](gap_data.md). We paired separate recordings with the same nominal commands. The devices need never have been connected. Each pair appeared in both orders. A history-blind rule gets half the directions wrong.

We trained on **single** devices with no absolute voltage. Each fit saw 12 historical values and predicted changes at four future times. We evaluated 24 training seeds on 24 held-out devices, each paired with its successor within type. Both the device order and the command schedules were fixed in advance. The main new test, Rapid, used [1,297 previously unscored traces](gap_data.md) with different sampling. Ordinary and Novel reused the earlier PsRP 1 and 2 recordings. The [decision rule](gap_confirmation.md) accounts for 9,312 comparisons, variation over draws, effect size and sensitivity to leaving out devices or whole types.

**The readout mattered more than the choice of recurrent unit.** On Rapid, a Transformer with liquid feedback in its last feedforward sublayer forecast a single device to 33.00 mV. Given both histories separately, we could subtract its two forecasts for a 45.80 mV error on the difference. Give it just the difference and the error rose to **220.77 mV**, with 49.6% of directions wrong. Even forcing antisymmetry by calling it twice and taking half the difference of its outputs gave 147.13 mV and 77.4% wrong. Predicting no change gave 70.24 mV.

The [Ridge readout](gap_calibration.md) learns sixteen responses to the commands, then fits their coefficients to the observed history by regularized linear regression. The Transformer can respond nonlinearly to commands. For a fixed command sequence its forecast is linear in the readings. The separate and combined forecasts must agree in exact arithmetic. With liquid feedback they both scored 48.21 mV on Rapid, with 11.3% wrong. The advantage over direct prediction passed both tests for all three schedules, including after enforcing antisymmetry. **All nine Ridge methods** beat persistence by over a quarter with fewer than 35% wrong on each schedule. All 768 fits replayed exactly. Only the blind control failed validation.

| Method | Ordinary mV | Wrong | Novel mV | Wrong | Rapid mV | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| No change | 102.57 | 50.0% | 104.00 | 50.0% | 70.24 | 50.0% |
| Linear control | 51.09 | 16.0% | 61.91 | 19.3% | 50.27 | 11.6% |
| Ridge, SwiGLU | 52.79 | 19.5% | 68.77 | 21.2% | 49.81 | 12.9% |
| Ridge, power GRU | 47.63 | 16.3% | 60.34 | 17.3% | 48.57 | 10.1% |
| Ridge, affine | 47.42 | 16.5% | 60.75 | 17.7% | 48.88 | 10.4% |
| Ridge, liquid feedback | 46.99 | 16.7% | 60.17 | 18.0% | 48.21 | 11.3% |

**Only Novel** gave a joint gain over Ridge SwiGLU. The liquid graft reduced RMSE by 8.60 mV (paired 95% interval 7.22 to 9.98, 24 of 24 draws and 22 of 24 pairs, Holm .0011). It reduced wrong directions by 3.25 percentage points (2.44 to 4.06, 23 draws and all 24 pairs, Holm .0104). These are intervals over training randomness on the same recordings. On Ordinary the mean error dropped in every draw, yet only six device pairs improved. On Rapid the RMSE change was uncertain. Power GRU and the affine graft also passed both tests on Novel. No neural method cleared both thresholds against the selected linear control on any schedule. On Rapid the waveform-specific Mirror scored 48.70 mV with just 8.2% wrong. The evidence supports transfer of a measurement rule. A special role for liquid feedback remains open.

[All methods](../results/sweeps/gap_means.csv) · [Every comparison](../results/sweeps/gap_contrasts.csv) · [First twelve seeds](../results/sweeps/gap_a/fits.csv) · [Second twelve](../results/sweeps/gap_b/fits.csv)

![On Rapid, direct prediction lost to persistence and Ridge recovered. On familiar commands all training draws favored liquid feedback but only six pairs did.](../results/sweeps/difference_forecasts.png)

Three pairs of type B modules accounted for 78.3% of the total Novel RMSE reduction. Excluding them left 2.13 mV and 3.48 percentage points of improvement. On Ordinary the same exclusion changed a 5.80 mV gain to a 3.48 mV loss. On Rapid, 22 pairs improved but the gain appeared in only 13 training draws. Repeating training and changing the device answer different questions.

## How far does the ability to combine measurements extend?

The [mixture test](mixtures.md) lets an instrument return any fixed signed combination of the 24 histories. Draw a schedule and window uniformly, then draw one matching trace independently per device. The matrix of expected squared errors is determined by the means and variances for each device. A generalized eigenvalue calculation gives the **worst relative RMSE** over every possible set of coefficients, without enumerating sets or sampling partners. A value above one means there is at least one combination on which the model loses to predicting zero. This weighting differs from the paired study above.

| Method | Ordinary worst | Novel worst | Rapid worst | Rapid worst pair | Rapid average signal |
|---|---:|---:|---:|---:|---:|
| Linear control | .884 | 1.085 | 1.549 | 1.157 | .184 |
| Project, SwiGLU | 1.038 | .944 | 1.682 | 1.149 | .259 |
| Ridge, SwiGLU | 1.024 | 1.409 | 1.526 | 1.054 | .194 |
| Ridge, liquid | 1.606 | 1.278 | 1.468 | 1.062 | .168 |
| Ridge, two stages in both blocks | 1.679 | 1.280 | 1.512 | 1.107 | .169 |

The preselected two-stage Transformer on Rapid was accurate for the device average. Its worst risk exceeded one in **all 24 draws**, as did every trained linear readout's worst risk on Rapid. There was no reliable worst-case gain against Ridge SwiGLU. A counterexample to uniform improvement need not be the same across draws.

On Novel, the ordinary Transformer with the simpler Project readout had relative RMSE below one even in its worst direction for **every** draw (.933 to .974). Its mean minimum improvement in normalized squared error was .108 (95% interval .101 to .115, Holm .00070). Its mean 5.56% worst-case RMSE gain fell short of the separate 10% requirement. Ridge with feedback improved the typical signal here, but every fit failed the uniform test. Linearity guarantees superposition. Accuracy still depends on which signals add and which cancel.

[All five risks](../results/sweeps/mixture_means.csv) · [5,859 comparisons](../results/sweeps/mixture_contrasts.csv) · [Per-seed scores](../results/sweeps/mixture_scores.csv)

## Is it worth knowing the question before recording one bit?

Ask which of two signals will change more between two specified future times. The recorder can report the sign of one difference between two earlier readings of the relative signal. We tested the [simulation-trained models](bits_transfer.md) with frozen weights on the three measured voltage panels and on [two recorded water levels](tank_transfer.md). Each question starts again with the same history. No answers accumulate.

**Bit** is the smallest error possible with one arbitrary bit chosen before knowing the question, even allowing knowledge of the future. **Adaptive** is the best single comparison of two historical readings chosen after learning the question. It gets to optimize the choice and the prediction sign on the very cases being scored, for each known pair and schedule. **Response** uses the command and a fixed bank of six features. The last column uses a two-stage Transformer in both blocks. Each cell gives the mistake rate followed by the fraction of the absolute change lost to wrong answers, in percent. The two oracles optimize each risk separately.

| Signals | Bit | Adaptive | Response | Two stages |
|---|---:|---:|---:|---:|
| Rapid | 12.89 / 3.26 | 8.05 / 2.40 | 10.33 / 3.39 | 16.31 / 7.23 |
| Ordinary | 12.13 / 2.12 | 10.08 / 3.35 | 17.50 / 6.40 | 25.22 / 13.03 |
| Novel | 11.14 / 4.15 | 11.82 / 6.70 | 19.32 / 13.10 | 33.30 / 27.04 |
| Water | 1.36 / .07 | 1.36 / .07 | 11.06 / 9.10 | 3.47 / 1.66 |

Only Rapid leaves room to beat Bit on **both** measures with this kind of comparison. There the numerical Response method came close, beating the error bound while missing the weighted bound. No frozen network passed both tests. On Novel even the ideal comparison loses to the ideal advance bit on both measures. This is a finite result about the allowed messages on these records. A different type of historical query or a new instrument could change it.

[All estimates](../results/sweeps/bits_means.csv) · [10,752 comparisons](../results/sweeps/bits_contrasts.csv) · [Per-draw scores](../results/sweeps/bits_scores.csv)

## Does a forecast survive when the same path is split into smaller steps?

In the [MagNet pilot](flux_pilot.md) we ask about a real magnetic core on a specified input. A trace gives nine past measurements of flux density $B$ and field strength $H$. We know the next 16 values of $B$. How well can the model forecast $H$ when readings are spaced four times farther apart than in training? A second test looks at 74 traces where $B$ returns to its starting value, moving the same way at nearly the same speed. We ask whether $H$ ends higher or lower. Repeating the last $H$ gives 9.08 A/m RMSE on the 120 ordinary traces and ties at every return.

This is **development on 3C92**, with four training draws per setting on the same evaluation traces. All 512 fits replayed exactly. Only the pointwise MLP trained on fast traces failed the ordinary validation screen, on all four draws at each learning rate. The table shows the .003 run. The first three error columns use Dense training. Linear inserts three interpolated points per interval, without adding measurements. Fast trains on different, higher frequencies and tests on exactly the same slow traces. This changes more than the elapsed time. All path errors are in A/m. Each numerical fit used the first draw.

| Method | Validation | Long steps | Linear | Return mistakes | Fast, long steps | Fast, return mistakes |
|---|---:|---:|---:|---:|---:|---:|
| Transformer with SwiGLU | .65 | 4.06 | 3.33 | 51.0% | 3.95 | 42.6% |
| Last FFN with liquid feedback | .66 | 3.96 | 3.04 | 64.2% | 4.06 | 38.9% |
| Last FFN with contact feedback | .64 | 3.83 | 3.08 | 64.9% | 3.94 | 41.2% |
| Last FFN with a linear ramp | .64 | 3.97 | 3.34 | 58.1% | 3.87 | 36.5% |
| Transformer calibration, two rates | .62 | 2.62 | 2.62 | 45.6% | 5.93 | 44.3% |
| Transformer calibration, tied rates | .62 | 2.57 | 2.57 | 44.3% | 5.23 | 52.0% |
| Fixed operator bank with regression | .95 | 2.27 | 2.27 | 23.0% | 5.56 | 27.0% |
| Bank updated on the nine readings | 1.71 | 3.46 | 3.46 | 21.6% | 5.14 | 29.7% |

The [calibration controls](flux_contact.md) use a Transformer once to initialize a physical model. For both rates of training and both frequency panels, splitting the input changed any forecast by less than .000006 training RMS units on the two exact controls above. This property alone did not secure a win. On the Dense panel the [numerical bank](flux_controls.md) had worse validation than those controls but better long forecasts. It got 57 of 74 return signs right. Predicting the opposite of the approach direction alone got 53, including **none** of the 21 cases where the change agreed with the approach. The bank got 19 of those 21 and 38 of the other 53. Its equally weighted error across the two classes was 18.9%. The neural contact graft missed 87.3% of the latter 53.

The ordering changed on Fast. The linear ramp's path RMSE was 30% below the bank's, yet its return decisions were worse. We cannot infer a general neural advantage on this small development set. We have separately reserved [four other materials](flux_groups.md) for testing whether the trajectory and decision gains travel together.

[Lower rate](../results/sweeps/flux_pilot_low/means.csv) · [Higher rate](../results/sweeps/flux_pilot_high/means.csv) · [Numerical forecasts](../results/sweeps/flux_pilot_controls.csv) · [Direction controls](../results/sweeps/flux_pilot_rules.csv)

## Does feedback help most at large starting flux?

On the development material 3C92 we gave a Transformer two new ways to use time. Each past segment has attention weight proportional to the time for which it contributes to an exponential average. Keys and values depend on the local velocity and the available measurements. Queries still depend on everything observed so far. A recurrent feedforward sublayer can also advance its state by the exact solution for that velocity. The [calculation](fieldpath.md) applies to a straight segment, with no new measurement in its interior. It covers the ordinary feedforward layer too.

All 256 development fits passed validation and matched 8,683,520 saved predictions on replay. In Dense training with 3C92, adding three interpolated points per segment moved the ordinary path Transformer's forecast by about .000004 A/m RMS. Its index-weighted twin moved by 1.41 A/m. The latter actually improved after insertion. Accuracy and invariance answer different questions.

| 3C92 method | Dense RMSE | Dense sign error | Fast RMSE | Fast sign error |
|---|---:|---:|---:|---:|
| Original Transformer, SwiGLU | 4.055 | 51.0% | 3.947 | 42.6% |
| Path Transformer, SwiGLU | 2.169 | 42.2% | 4.301 | 48.6% |
| Same, two stages in the last block | 1.954 | 36.8% | 4.417 | 48.6% |
| Same, two stages in both blocks | 1.947 | 41.9% | 4.525 | 46.6% |
| Positive state feedback, last block | 2.309 | 50.7% | 4.872 | 42.2% |
| Positive with residual calibration | 2.356 | 38.9% | 3.681 | 43.6% |
| SwiGLU with residual calibration | 2.134 | 30.7% | 3.716 | 47.6% |

RMSE is the trajectory error in A/m. Sign error is on the 74 returns. All numbers are four-draw means. We fixed [24 neural methods and 12 controls](flux_confirmation.md) and [all comparison rules](flux_decisions.md) before opening the four reserved response files. The models fit each material separately. The experiment asks whether the *ranking* transfers.

### The fixed numerical prediction failed

The same feedback rule can run as a bank of twelve fixed states. A least-squares fit estimates response coefficients. [On the development material](field_profiles.md) a positive sign reduced error from 5.589 to 3.662 A/m versus zero feedback, holding the target and local convergence rate fixed. This came from a screen of 192 settings. We fixed the primary leak at 32 ticks, the penalty at .0001 and the feedback magnitude at .85. We predicted a reduction of at least 10% across four additional materials when training at high frequencies and forecasting low frequencies.

| Fast training | Positive RMSE in A/m | vs zero | vs negative | vs Bank | Wrong on return |
|---|---:|---:|---:|---:|---:|
| 3C95 | 2.741 | +2.08% | +9.63% | +10.95% | 30.4% |
| FEC007 | 1.410 | +1.21% | −5.28% | −4.69% | 26.3% |
| FEC014 | 8.424 | +2.23% | +2.11% | +2.71% | 32.8% |
| T37 | .822 | +4.55% | +11.57% | +5.79% | 36.7% |

Positive means a reduction in error. **All four improved over zero, by just 2.52% on average.** The mean was 2.9% on separate waveform groups. The advantage over Dense training was only .9 percentage points, with 3C95 going the other way. None of the twelve leak and penalty settings cleared the transfer rule. The preselected model lost to negative feedback and Bank on FEC007.

On 3C92, a [screen of seventeen predictors](flux_anchor.md) suggested that starting at a larger absolute flux density would flag the cases helped by feedback. We fixed the threshold at .1 T. On the four other materials under Fast training, the reduction in error was **2.4 percentage points smaller** above that threshold. The fraction of waveforms helped was 11.3 points lower. Two materials went each way on both outcomes. Neither dropping related waveforms nor splitting at each material's median supported this rule.

[Development grid](../results/sweeps/flux_field/means.csv) · [Numerical variants](../results/sweeps/flux_profiles.csv) · [150 comparisons](../results/sweeps/flux_profile_effects.csv) · [Starting measurement](../results/sweeps/flux_anchor_effects.csv)

## Can a Transformer predict magnetic hysteresis at longer intervals?

A known excitation drives a magnetic core around a loop. When the flux density returns to its initial value with a similar slope, the field strength can be different. Predicting the full path and getting the sign of that final difference right are two ways to test what the model remembers. Getting the sign right need not mean the model learned a particular physical mechanism.

We used five materials from [Princeton’s MagNet transient recordings](flux_pilot.md#data-and-prior-work). On 3C92 we selected architectural variants and numerical comparisons. We then [fixed predictions](flux_confirmation.md) for 3C95, FEC007, FEC014 and T37. Each model is fitted separately per material. The question is whether the choice of architecture generalizes. All methods see the excitation in the future up to the current prediction. None sees a field reading after the forecast starts.

* **Dense training** uses 50 and 80 kHz records. At test the prediction interval is four times as long.
* **Fast training** uses 200 to 800 kHz records. It changes frequency, amplitude and potentially other aspects of the measurement. Use the same test paths as Dense, at 50 and 80 kHz and a held-out temperature of 50 °C.
* **At test**, predict 16 changes from the same anchor after nine observed samples. We evaluated 381 trajectories and 288 returns. The [separate analysis](flux_groups.md) retains 296 trajectories and 231 returns after excluding excitation groups connected to training or development anywhere in the five materials. It checks sensitivity to related inputs. It reuses observations from the main test.

The main comparison has 24 learned models, 12 numerical controls and 24 paired training draws. That gives **4,608 fits** at width 32 with 1,024 updates of 64 windows. The numerical references use fixed banks. We average log RMSE ratios equally across materials and training draws, and average sign errors directly. The [decision rule](flux_decisions.md) requires all our validation checks, a consistent advantage on each material and a large enough benefit after dropping any one of them. We use a paired interval and Holm correction across all 15,228 comparisons. For trajectories and endpoints, both panels must pass. Direction must also hold after balancing the two signs relative to the motion at the anchor. Uncertainty refers to training variation on these recordings.

[All paired results](../results/sweeps/flux_contrasts.csv) · [Joint decisions](../results/sweeps/flux_outcomes.csv) · [Performance and costs](../results/sweeps/flux_performance.csv) · [Individual materials](../results/sweeps/flux_means.csv) · [Architecture](fieldpath.md)

### Matching the frequency band mattered more than adding feedback

The strongest trajectory result came from **path attention with ordinary SwiGLU and a locally fitted readout**. In each of two blocks the query sees the current endpoint. Future keys and values depend on the local velocity and the anchor. Give each interval its share of exponentially decaying attention mass. The last step fits a small ridge regression on the model’s eight earlier errors relative to the current anchor. Apply that correction to the forecast. The model trains with the fit in place. It learns how to represent both the observations and the future query for that fit.

![Forecast reduction against numerical and learned alternatives with separate training sets](../results/sweeps/flux_transfer.png)

On Dense, this model reduced trajectory RMSE by **50.8%** against ordinary SwiGLU, with a paired 95% interval of 47.2–54.1%. The reduction was **29.5%** against the operator bank and **23.7%** against boosted trees. All 24 draws favored the model in each comparison after averaging the materials. All three also passed on the separate input groups, with reductions of 50.8%, 29.3% and 23.0%. The table shows each material in A/m. For learned methods this is the geometric mean across the 24 draws. The observations are the same within each pair of training bands.

| Training | Material | Ordinary | Path | Path + calibration | Feedback + calibration | Operator bank | Boosted trees |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense | 3C95 | 6.648 | 3.194 | 2.147 | 2.304 | 3.680 | 3.549 |
| Dense | FEC007 | 1.597 | 1.140 | 0.911 | 0.973 | 1.189 | 0.989 |
| Dense | FEC014 | 6.392 | 5.120 | 4.851 | 5.170 | 6.494 | 5.597 |
| Dense | T37 | 1.303 | 0.676 | 0.546 | 0.626 | 0.737 | 0.778 |
| Fast | 3C95 | 4.632 | 3.895 | 4.221 | 4.540 | 3.078 | 4.435 |
| Fast | FEC007 | 1.588 | 1.369 | 1.457 | 1.561 | 1.347 | 1.313 |
| Fast | FEC014 | 5.740 | 6.513 | 6.267 | 6.362 | 8.658 | 6.118 |
| Fast | T37 | 0.925 | 0.668 | 0.708 | 0.783 | 0.873 | 0.950 |

The same architecture won the joint trajectory comparison against 27 of 35 alternatives on Dense and 4 on Fast. It was one of four methods to pass the preselected set of eight practical comparisons on Dense. The other three used calibrated path models with linear, opposed or static state updates. **None passed that set on Fast.** The 8.6% Fast reduction versus ordinary SwiGLU included a 9.2% increase in error on FEC014. The Dense advantage over ordinary SwiGLU was larger on both panels under the paired interaction test. The two training sets vary in more than frequency.

### Which predictions held up?

1. **The path model.** On Dense, without calibration, replacing the original Transformer by Path SwiGLU gave 38.6% lower RMSE, 37.8% on separate groups. The new model changes the representation, features and attention together. Its estimated advantage over token-index weighting was 6.3% and over contextual keys and values 3.1%. Removing earlier field changes while retaining the anchor lowered the average error. None of these three contrasts established a specific benefit for the proposed component.
2. **Two stages.** Replacing both path feedforwards with a cascade gave a further 7.2% on Dense and 6.1% on separate groups relative to Path SwiGLU. The last slot alone gave 5.9% on all windows. Neither passed. The last stage did slightly worse than both single-stage dynamics controls. Neither the placement test nor the proposed interaction passed.
3. **Calibration.** Our strongest prediction about the location of this effect was backwards. With positive feedback, adding the local fit reduced Dense trajectory RMSE by 20.4% but raised Fast RMSE by 10.6%. The latter comparison alone missed the strict decision rule. The difference between bands passed. The same held for linear, opposed and ordinary SwiGLU. All four differences favored Dense on every paired draw. With ordinary SwiGLU the Dense gain was 19.9% (17.8–22.0%), while the Fast change was a 4.2% increase. This compares two training procedures. It does not measure the effect of turning off the fit in an already trained network.
4. **Feedback.** The particular positive state feedback did not establish superiority over zero or negative feedback in either band, with or without calibration. Its comparison to the static update also failed. Against calibrated positive feedback, calibrated SwiGLU had 8.1% lower Dense RMSE, below the 10% requirement. The results establish the usefulness of a particular Transformer in this regime. They do not isolate a liquid benefit.
5. **Direction at return.** Among Dense path models with ordinary SwiGLU, calibration cut return endpoint RMSE by 20.6% and reduced direction errors from 50.55% to 40.00%. The separate change was 10.4 percentage points and the balanced change 6.6 points. All passed. The operator bank had 33.82% errors overall but 36.54% after balancing versus 33.69% for calibrated SwiGLU. The bank did not pass all three comparisons against any of the three methods named in our prediction. No model passed the practical set of comparisons for either the sign or the endpoint in either band.

Of 4,608 neural fits, **4,604 qualified**. On Dense there was one failure apiece on FEC007 for the GRU, original liquid and linear ramp grafts and one for the ramp on T37. We retain the errors and charge the compute. In particular we cannot make an affirmative comparison to the original liquid graft on Dense under our rule. The 15,228 two-sided tests gave 3,435 decisions considering individual metrics. Requiring all versions of each outcome yields 464 trajectory, 220 return and 115 direction decisions across pairs and bands including the differences. These counts describe overlapping checks.

### Could nine recent readings tell us when to use the graft?

For a [separate screen](flux_history.md) we searched histories on 3C92, fixed four rules from flux density alone, and locked their assignments and comparisons before examining any of the four materials’ neural forecasts. The [interactive report](../results/sweeps/magnetic.html) switches between all 381 windows and the 296 in separate groups. It reports each material in A/m.

| History at forecast time | Chosen comparison | Selected windows | Error reduction inside | Elsewhere | Inside on separate groups |
|---|---|---:|---:|---:|---:|
| Magnitude rose by at least 15 mT | Two stages in both blocks vs Path SwiGLU, Dense | 109 | 6.11% | 7.98% | 3.90% |
| Speed in lower half | Same graft vs Path without earlier H changes, Dense | 191 | 2.53% | −3.36% | 2.98% |
| Travel in lowest quarter | Same graft vs Path without earlier H changes, Fast | 96 | 4.74% | 3.96% | 6.00% |
| Range in lowest quarter | Positive vs linear state, both calibrated, Fast | 96 | −0.72% | −0.64% | 0.00% |

The most promising development case was the first row. Its effect fell from 30.93% to 6.11%. The difference in the ratio relative to the remaining windows changed direction. Choosing the recurrent model in those windows and ordinary Path SwiGLU elsewhere gave 5.15% higher overall RMSE than always using that recurrent model. Across **872** corrected comparisons no rule established a larger advantage where predicted. No switch beat both of its components. Some variants won inside a region against weaker alternatives, but none established a larger gain inside than outside along with an inside win on both panels.

[Individual scores](../results/sweeps/flux_history_scores.csv) · [Paired effects](../results/sweeps/flux_history_effects.csv) · [Four decisions](../results/sweeps/flux_history_decisions.csv)

### How stable and costly was the forecast?

On Dense, inserting three points by straight interpolation on each future segment changed ordinary SwiGLU by a median 2.37 A/m RMS and calibrated Path SwiGLU by 0.0000052 A/m. Inserting actual intermediate measurements gave 45.4% lower RMSE for the calibrated model than ordinary SwiGLU on that richer input. Keeping the same displacement and speed features but shortening the supplied clock in the path model increased normalized RMSE from .07145 to .08956. The same intervention on Fast moved it from .16599 to .16862. These last two changes are descriptive. Preserving a linear subdivision need not imply correct behavior between measurements.

| Model, Dense | Parameters | Counted forward operations | Median training s | Median prediction ms | Training peak MiB | Validation RMSE | Longer RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary SwiGLU | 21,761 | 1,201,600 | 2.56 | 0.510 | 73.8 | .03254 | .14524 |
| Original liquid | 21,713 | 1,201,600 | 8.30 | 1.956 | 73.8 | .03302 | .14712 |
| Path SwiGLU | 21,856 | 1,051,400 | 3.20 | 0.752 | 76.0 | .03001 | .08924 |
| Two stages in both blocks | 21,856 | 1,051,400 | 10.10 | 2.648 | 87.6 | .02878 | .08286 |
| Calibrated feedback | 21,856 | 1,057,032 | 6.83 | 1.790 | 79.2 | .02608 | .07772 |
| Calibrated Path SwiGLU | 21,856 | 1,057,032 | 4.05 | 1.075 | 76.0 | .02611 | .07145 |

Normalize by the training field scale within material, then take geometric means. Timings and memory give medians over 96 fits per row. Latency uses a single validation example with 25 repetitions after five warmups. The [counter](../harness/cost.py) covers supported operations only. It misses elementwise work, among other costs. The four confirmation studies consumed **8.419 GPU-hours** including .9965 for exact replay on ML2. Each of 135,115,776 forecast values was reproduced exactly.

[First block](../results/sweeps/flux_confirm_a/fits.csv) · [Second](../results/sweeps/flux_confirm_b/fits.csv) · [Third](../results/sweeps/flux_confirm_c/fits.csv) · [Fourth](../results/sweeps/flux_confirm_d/fits.csv) · [Compute ledger](../results/telemetry/studies.csv)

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

## When to show the model the measurement

The [earlier test](#independent-sign-filter-replication) changed the whole model when it put the measurement directly into a scalar feedback head. Can the multi-channel recurrent sublayer of an otherwise ordinary Transformer learn this prediction too?

The [placement experiment](innovation_pilot.md) keeps the two attention layers, residual path, normalization and final readout. Early models see the measurement in the first embedding. Late models see the sensor key and duration in attention. The reading enters the last recurrent sublayer there, through an explicit signed input. On a Feedback channel that input is $g\sqrt h X$, where the context predicts the gain $g$. The channel first decays its preceding state, as in exponential relaxation. It then adds the input in half log odds. Disk rotates a bounded two-dimensional state. Polygon substitutes chords between rotations allowed by a regular polygon. Late Linear stores the accumulated input without a bound and applies a final hyperbolic tangent. See the [equations and differences for conventional layers](innovation_pilot.md#interventions).

In a [96-fit pilot](../results/sweeps/innovation_pilot/report/summary.csv), 92 fits passed ID. All 12,189,696 values matched on replay. Late Feedback reached Weak terminal RMSE .0606 on Turn and .0280 on Still. The corresponding early scores were .3697 and .3839. Late Linear did slightly better on Still at .0230.

### Independent placement test

Each entry below is the mean of 16 seed-level terminal RMSEs to the optimal posterior. Training uses signs and sequences of length 16. Weak has 256 smaller readings in one unit of time. Each of the four systems changes the switching or sensor parameters of a common sign process. All methods in the table passed the full ID gate on every seed.

| Where the reading enters and how it is used | Turn | Still | Drift | Array |
| --- | ---: | ---: | ---: | ---: |
| Early SwiGLU | .6045 | .6248 | .5074 | .5066 |
| Early exponential feedback | .4461 | .5251 | .3844 | .3623 |
| Early Feedback | .3308 | .3967 | .3711 | .3448 |
| Late exponential feedback | .4809 | .4189 | .3585 | .4112 |
| Late GRU | .5889 | .6374 | .4682 | .4569 |
| Late Bounded | .4135 | .4618 | .2791 | .2919 |
| Late Linear | .1054 | .0327 | .0626 | .0703 |
| Late Polygon with 8 vertices | .5281 | .7078 | .3313 | .3369 |
| Late Polygon with 32 vertices | .1769 | .2829 | .1079 | .1040 |
| Late Polygon with 128 vertices | .0993 | .0404 | .0561 | .0593 |
| Late Disk | .0969 | .0370 | .0557 | .0590 |
| Late Feedback | .0456 | .0334 | .0338 | .0376 |
| Separate scalar Feedback with SwiGLU controller | .0210 | .0122 | .0090 | .0182 |
| Estimate gains and one common rate from training signs | .0036 | .0030 | .0029 | .0027 |

The [replication](innovation_replication.md) completed all 1,792 fits. Every one of 227,540,992 saved values matched on replay. **1,728 passed ID.** The 64 exceptions were the late SwiGLU negative control. It has no path from earlier measurements to the prediction. We retained all 184 pairs and used one Holm family for their Weak and Weak-minus-ID benefits. 176 were eligible, 109 passed the Weak criterion and 93 had a larger advantage on Weak than on ID under the second criterion. The training-only statistical estimator in the final row is a reference outside that family.

**Placement mattered for some rules.** Late Feedback, Linear and Disk each beat their early version on all four systems with a larger advantage on Weak. For Feedback on Turn the mean RMSE decrease was .2852 [.2489, .3215]. Subtracting the ID advantage left .2204 [.1863, .2545]. Both adjusted probabilities were .0112. Ordinary exponential feedback improved with late placement under the criteria only on Still. Across the 40 placement comparisons there were 18 wins and 17 larger advantages on Weak.

**Prediction quality and transfer can disagree.** Late Feedback beat late Linear and Disk on three systems, with no qualifying win on Still. For all six wins the advantage on Weak was comparable to or smaller than the ID advantage. On Drift the Weak benefit against Disk was .0220 [.0186, .0253], versus .0301 on ID. Squared loss on the actual sign improved by only .00019. Likewise the scalar Feedback head with a SwiGLU controller beat late Feedback on all four systems but none of the four advantages grew enough on Weak. Directly estimating the scalar likelihood is more accurate still in this known model class. The architecture comparison provides no evidence that such a task requires a large neural state.

**Geometry mattered.** Increasing the vertex count from 8 to 32, then 32 to 128, passed both criteria on all four systems. The disk never passed against 128 vertices. A close score on Weak can hide another failure. On Still, late Disk gave .0370 on Weak and .8671 on Long, where there are 128 ordinary-size observations. The corresponding late Linear errors were .0327 and .0280. Repeated rotations can wrap around as evidence accumulates.

[All 28 arms and timings](../results/sweeps/innovation_replication/report/summary.csv) · [Seed scores and sign losses](../results/sweeps/innovation_replication_scores/scores.csv) · [Training estimates](../results/sweeps/innovation_replication_moments/scores.csv) · [All contrasts](../results/sweeps/innovation_replication/contrasts.csv) · [Paired differences](../results/sweeps/innovation_replication/contrast_seeds.csv)

### A small error in the exponent

Replace $\sqrt h$ by $\sqrt{h_0}(h/h_0)^p$ with $h_0=1/16$. With the wrong fixed powers zero and one, late Feedback scored .3225 to .4823 on Weak. Learning the power from either initialization beat the corresponding fixed initialization under both criteria in all eight comparisons. Supplying the correct power beat **neither learned initialization** under the full Weak criteria in any system. The gain also sees time, so reading off the fitted exponent alone does not identify the response of the trained model.

A [separate intervention](innovation_length.md) holds the strongest sensor constant throughout each record. Both attention layers then see identical tokens and can be evaluated once. We compared this reduction with ordinary double-precision calls on short histories. The largest discrepancy was $3.50\times10^{-14}$. The change of key distribution makes this a new stress test. We kept every weight fixed except for replacing the fitted exponent with one half. This uses knowledge of the true sensor.

![Replacing the exponent after training on four constant-key tests](../results/sweeps/innovation_length.png)

At 16 readings the answers before and after intervention were identical. At **65,536 readings** the intervention decreased RMSE in all eight system and initialization comparisons. All eight unadjusted paired 95% intervals for the decrease excluded zero. For the zero start on Drift the mean fitted exponent was .523. The RMSE fell from .0856 to .0365, a decrease of .0491 [.0188, .0793]. For the same start on Turn the change was .0889 to .0453. These are marginal diagnostic intervals over the same 16 training seeds.

The [power calculation](signal_power.md) predicts eventual loss of the expected product of prediction and sign for **every fixed exponent other than one half** in this fixed-key architecture. It requires strictly positive forgetting in the fitted channels. It gives no short upper bound on the length needed to observe the loss. A useful exception is the known-rate filter on Still. It has zero forgetting and exponent zero gave a mean product of .931 at the longest test, even though it was overconfident. The same exponent in the trained network with positive rates gave .0402.

[Long-grid seed scores](../results/sweeps/innovation_length/scores.csv) · [Paired interventions](../results/sweeps/innovation_length/intervals.csv) · [Calibration sample size](signal_power.md#learning-the-power-while-compressing-the-next-record)

## Learning the measurement from two raw channels

The [first raw-channel pilot](feature_pilot.md) removes the supplied measurement statistic. Each observation has two readings, a key and a duration. The model learns a scalar function of the readings from sign labels. Neither a known sufficient statistic nor a posterior is provided during training. The same scalar can feed a 32-channel Transformer or a small table of sensor rates and gains.

* **Raw** uses an ordinary SiLU network.
* **Rotated** subtracts its average under the four quarter turns. This centers it under either reference distribution, but removes all rotation-invariant information.
* **Stein** uses the derivative of a learned vector field and the **known** zero-signal distribution to force exactly zero expectation in real arithmetic. It has a different parameterization from Raw. A [derivation](feature.md#a-zero-integral-for-any-weights) gives the formula, related work and functions representable exactly.

These are four laws for the same latent sign. Correlation and Axes are the same Gaussian problem after rotating the coordinates. Radial uses a sign-dependent common variance. Wave has uniform marginal laws and sinusoidal dependence. The one-seed pilot had 69 ID passes out of 80, with 7,536,640 reproduced predictions. The table gives **16 new seeds** in the [ML2 replication](feature_replication.md). Each entry is mean Weak terminal posterior RMSE. Parentheses count ID passes where fewer than 16 passed.

| Model | Correlation | Axes | Radial | Wave |
| --- | ---: | ---: | ---: | ---: |
| Early SwiGLU | .4769 | .4756 | .4946 | .4984 |
| Early exponential affine | .4065 | .4032 | .3950 | .3978 |
| Early exponential feedback | .4055 | .4053 | .3984 | .3909 |
| Raw with late Feedback | .0802 | .0719 | .0708 | .3174 (10) |
| Rotated with late Feedback | .0710 | .0645 | .5715 (0) | .3144 (9) |
| Stein with late Feedback | .0498 | .0483 | .0480 | .3356 (11) |
| Stein with late Linear | .0841 | .0806 | .0835 | .3193 (5) |
| Stein with late Disk | .0758 | .0733 | .0720 | .3210 (12) |
| Stein with late exponential feedback | .4727 (15) | .4652 | .4537 | .4782 |
| Raw with scalar Feedback | .0705 | .0591 | .0606 | .2931 (4) |
| Stein with scalar Feedback | .0218 | .0218 | .0229 | .2996 (1) |

All 1,280 fits finished, with 1,111 passing ID and all 120,586,240 values replaying exactly. Of 144 pairs tested in a family of 288 hypotheses, 104 were eligible, 78 passed on Weak and 56 had a larger advantage on Weak than on ID. Stein beat Raw with late Feedback on the three Gaussian tests, including the second criterion. The Weak gains were .0304 [.0246, .0362], .0236 [.0174, .0298] and .0228 [.0176, .0280] in table order, with adjusted probabilities .0088. The scalar Stein table did better still. Stein with late Feedback beat its Linear and Disk controls there, but the improvement was already as large or larger on ID.

**Where centering fails.** The inherent cost of restricting a measurement to some feature space is related to the squared distance from the true leading score to its projection onto that space, under the [limiting statistical model](feature.md#how-much-useful-evidence-survives). For Rotated on Radial this projection is exactly zero since the score is invariant to quarter turns. All 48 Rotated fits across the three architectures failed ID there. On Wave the small Stein map learned the wrong shape. Its mean absolute correlation with the true score was .783 with late Feedback, against about .999 on the three Gaussian laws. The comparison against Raw failed the ID eligibility rule. Mean error was higher. On Correlation, the Stein score with the late GRU reached .999 absolute correlation and the combined predictor still gave .4826 RMSE. A good measurement can be used badly.

[All trials and costs](../results/sweeps/feature_replication/report/summary.csv) · [Prespecified contrasts](../results/sweeps/feature_replication/contrasts.csv) · [Measurements and interventions](../results/sweeps/feature_replication_scores/scores.csv) · [Paired seeds](../results/sweeps/feature_replication/contrast_seeds.csv)

### What a small intercept costs

For learned raw score $f$ and gains $g_k$, the mean input from one ideal noise sample is $\overline g\ \mathbb E_0 f/\sqrt n$ at spacing $1/n$. In a record of length $n$ the cumulative spurious signal grows as $\sqrt n$ unless this product vanishes. A [fixed nonzero bias eventually saturates the scalar rule](feature.md#why-a-small-intercept-eventually-dominates). The theory also distinguishes how much of the signal a feature carries from how well the fixed gain and forgetting rate use that signal.

At 256 Weak readings, subtracting the population mean of Raw after training improved late Feedback on Correlation from .0802 to .0729. Stein gave .0498. This correction accounts for only part of that gap. The intervention uses the known reference law. Quadrature at 48 and 64 points per axis differed by at most $9.45\times10^{-14}$ on the reported moments. The largest Weak prediction difference between the CPU intervention baseline and original GPU prediction for these Raw models was .0000335. Both sides of the intervention used the CPU. The separate GPU replay was exact.

We then [redeployed all 192 fitted scalar tables](feature_length.md) with double precision on fresh histories. Each of the 64 Raw tables was also tested with its own noise mean removed, estimated either by quadrature or with a separate sample of pure noise. Across training seeds the mean absolute values of the four-key average fitted gain were .594, .640, .587 and .693 in the table order below. The corresponding mean absolute biases **before** division by $\sqrt n$ were .00453, .00561, .00736 and .00640. The signs vary across models. Averaging signed gains over seeds could obscure this problem.

| At 65,536 readings | Correlation | Axes | Radial | Wave |
| --- | ---: | ---: | ---: | ---: |
| Raw as fitted | .2412 | .2871 | .3438 | .4808 |
| Subtract the known population mean | .0656 | .0574 | .0534 | .2808 |
| Estimate mean from 256 examples | .5846 | .6060 | .6002 | .7208 |
| Estimate mean from 4,096 examples | .2374 | .2269 | .1866 | .4124 |
| Estimate mean from 65,536 examples | .0956 | .0956 | .0856 | .2986 |
| Rotated | .0615 | .0558 | .5700 | .2820 |
| Stein | .0213 | .0212 | .0223 | .2882 |

![Paired centering and finite calibration samples across deployment lengths](../results/sweeps/feature_length.png)

On Radial the population correction reduced RMSE by .2904 [.1657, .4150]. Estimating it from only 256 independent examples **increased** error. Even with as many calibration examples as test observations the mean RMSE remained noticeably above population centering. This agrees with the role of the [test length divided by calibration sample size](feature.md#the-cost-of-estimating-a-mean). These diagnostic means deliberately include the ID failures, especially on Wave and Rotated on Radial. They do not replace the replication comparisons.

[Seed results at seven lengths](../results/sweeps/feature_length/scores.csv) · [252 paired intervals](../results/sweeps/feature_length/intervals.csv)

## When the easiest shape to fit is wrong

The Wave failure prompted a [32-fit pilot](harmonic_pilot.md) on Wave and Radial. Multiplying the initial first-layer weights and bias by six and dividing the final layer by six leaves the set of representable functions unchanged. Call this the large initialization. An alternative centered each of 32 cosine features using the noise distribution's characteristic function. We also let otherwise centered models learn a free intercept, initially zero. On Wave, Cosine reached .054 Weak RMSE, against .076 for the large Stein initialization and .290 for ordinary Stein. Radial favored the ordinary Stein map. Of 32 fits, 27 met ID and all 3,014,656 values replayed.

The [replication](harmonic_replication.md) added two laws. Local uses Gaussian noise and a product concentrated near the origin. Poly uses uniform readings with a product of two third-degree Legendre polynomials. In both cases the evidence resides in the dependence between channels. Poly is orthogonal under the reference to all polynomials of total degree below six. Each model trains separately on each law. The model receives the noise family for centering.

### What survived the four-card run

Across 1,024 attempts there were 1,020 complete fits and 706 ID passes. All 96,092,160 completed values replayed exactly on ML2. **Four failures on Local** were retained. Two late Raw Feedback models had nonfinite gradients at steps 421 and 446 and a third had nonfinite loss at step 745. The fourth, late Stein Feedback, completed 768 steps and failed on Coarse. [Replay of failures](../scripts/harmonic_replay.py) reproduced the recorded training traces up to each training failure and the nonfinite evaluation from the saved weights in the fourth case. Ineligible tests stayed in the Holm family at probability one. There were 56 eligible pairs out of 120, 21 passes and 11 larger advantages on Weak.

| Scalar table, mean Weak RMSE | Local | Poly | Wave | Radial |
| --- | ---: | ---: | ---: | ---: |
| Raw | .4408 (0) | .5820 (0) | .2815 (1) | .0613 |
| Large Raw | .1964 | .5569 (0) | .2056 | .0928 |
| Stein | .2861 (10) | .5820 (0) | .2864 (0) | .0236 |
| Large Stein | .1121 | .2942 (10) | .0548 | .0359 |
| Fixed Cosine | .2637 (10) | .4829 (0) | .1934 | .1503 |
| Cosine | .1000 | .2699 (12) | .0804 | .0856 |
| Cosine with linear state | .1268 | .2765 (11) | .1095 | .1151 |

Parentheses show ID passes whenever fewer than 16 passed. **No comparison qualified on Poly.** The models with learned trigonometric frequencies did substantially better there than the original Stein model with its near-zero alignment, yet even Cosine failed the ID criterion on four seeds. A centered score with too little alignment can still throw away almost the entire signal.

On Wave the pilot ordering between Cosine and Large Stein reversed. Mean control minus candidate RMSE for Cosine against Large Stein was −.0255 [−.0393, −.0118], adjusted probability .0838. On Radial the same comparison gave −.0497 [−.0559, −.0434], adjusted probability .0073. On Local Cosine led by .0121 [−.0051, .0292]. There is no across-the-board advantage for either feature family. Against its matched linear recurrence Cosine passed the Weak criterion on all three eligible laws, with no larger advantage under the second criterion.

[All 16 models](../results/sweeps/harmonic_replication/report/summary.csv) · [Original attempts](../results/sweeps/harmonic_replication/report/attempts.csv) · [240 tests](../results/sweeps/harmonic_replication/contrasts.csv) · [Observation diagnostics](../results/sweeps/harmonic_replication_scores/scores.csv)

### Can short validation pick the observation map?

The [selection test](harmonic_length.md) uses only ID terminal error at the training length of 16 to choose among the ten scalar tables for each law and seed. This requires posterior validation labels, which are more informative than the sampled training signs. Deploy each choice with the same learned parameters on independent histories. All 640 scalar fits were available on their first attempts. The four Local failures above were in Transformer arms. One selected Poly model across the 16 seeds failed ID under each rule. No seeds were dropped.

| Selection based on 16 readings, tested at 65,536 | Local | Poly | Wave | Radial |
| --- | ---: | ---: | ---: | ---: |
| Minimum ID error among all ten models | .1186 | .3153 | .0930 | .3093 |
| Minimum among five centered models | .0942 | .2644 | .0545 | .0238 |
| Keep the first choice and remove its intercept | .0942 | .2644 | .0546 | .0277 |
| Remove intercepts before selecting | .0942 | .2643 | .0546 | .0271 |

![Validation at training length with and without centering constraints](../results/sweeps/harmonic_selection.png)

Radial gives the clearest separation. At 16 readings the first two choices gave .0311 and .0306 on new cases. The unrestricted choice picked a Stein score with a free intercept on 11 seeds, Raw on two and the original Stein score on three. The restricted choice picked the original Stein score every time. At 65,536 readings the paired benefit of restricting the set was .2855 [.1829, .3881]. Simply correcting the chosen model gave .2816 [.1771, .3861]. Only Radial excluded zero for these two contrasts in the four-law panel. These are **marginal** 95% intervals from repeated deployment of the same model seeds.

For unchanged tables used in selection the largest CPU versus original GPU ID discrepancy in the checked interventions was $1.29\times10^{-6}$ or less. The largest discrepancy between the explicit intercept and quadrature mean was $1.01\times10^{-8}$. The largest difference between quadrature orders across the recorded moments was $2.20\times10^{-6}$ or less. Larger differences occurred outside the tables. For example the late Raw fit on Local at seed 28391 differed by .00351 on ID and .00155 on Weak between devices. It did not pass ID. These are checks across deployment implementations. All original same-device replays remained exact.

[All choices by seed](../results/sweeps/harmonic_length/scores.csv) · [Paired intervals and fixed-model controls](../results/sweeps/harmonic_length/intervals.csv)

## Switching the polarity before recording

Can the sensor design itself make calibration easier? Take a Gaussian instrument with unknown constant offset and gain of known magnitude. The sign process has positive switching rate. Let $n$ be the number of signal measurements and $N$ the number of independent noise-only measurements, with $\lambda=n/(n+N)$. The operator chooses each gain sign **before** adding the offset. The question is how much the unknown offset costs in excess squared sign loss relative to the ideal posterior.

The [offset calculation](offset.md) gives matching orders for the worst-case error of the best decoder under each design. Subtracting the grand mean and then filtering attains each order. For lengths divisible by four **no fixed binary schedule improves the fourth-order rate**, even allowing arbitrary decoding. The proof tests posterior derivatives against second-degree polynomials. A second difference of their coefficients recovers each corresponding choice of polarity. This obstructs further cancellation. The four-step order itself is an established [ABBA measurement design](offset.md#experiment-and-claim).

| Schedule | Order of excess mean square | Example at 256 | Exponent range |
| --- | ---: | ---: | ---: |
| Constant | $\lambda$ | .4086 | −.025 to .014 |
| Independent fair signs, averaged over schedules | $\lambda/n$ | .000853 | .975 to 1.065 |
| Repeat $+,-$ | $\lambda/n^2$ | .00000891 | 1.965 to 2.018 |
| Repeat $+,-,-,+$ | $\lambda/n^4$ | $3.01\times10^{-8}$ | 3.972 to 4.024 |
| Append the negated four signs and repeat | Empirical comparison | $5.00\times10^{-8}$ | 3.991 to 4.045 |

The [example](offset_test.md) uses $(\kappa,g^2)=(2,8)$ with no external calibration. Each range covers mean log slopes over 16 simulation seeds from 256 to 16,384 readings in four systems at three budgets. The eight-step sequence sometimes won at fixed length. Across 72 paired comparisons with the four-step schedule the marginal interval favored eight steps in 24, four steps in 15 and included zero in 33. A sharp rate leaves room for differences in constants.

![Polarity schedules give different rates under one common additive offset](../results/sweeps/polarity.png)

Changing the offset while holding noise and signals fixed changed the grand-mean predictions by at most $4.48\times10^{-13}$. On short records, integrating out the missing direction instead had a maximum quadrature discrepancy of $1.04\times10^{-13}$ between orders. For the 256-reading example the four-step rule had squared difference $2.15\times10^{-8}$ on the subsample used for integration. Integrating gave $2.04\times10^{-8}$. The construction needs switching, white noise and control over the real measurement. When the sign is constant, a balanced schedule preserves the sufficient sum exactly. Flipping polarity in a stored file also flips the offset and cannot reproduce this intervention.

[5,760 scores](../results/sweeps/offset/scores.csv) · [528 paired intervals](../results/sweeps/offset/intervals.csv)

## Relearning monotone sensor scales

Now allow arbitrary strictly increasing transformations on each of two channels. Each transform stays fixed within a segment and the changes can repeat. The following tests assume we know the boundaries and the statistic of a correctly calibrated pair. We ask for the posterior **at the current time**. A prediction can rank all observations available through the query, including the available part of the current segment. Reusing ranks computed on a later prefix would leak information.

For a smooth interaction such as Wave or Poly, replace rank $r$ among $m$ readings of one channel in the segment by $(2r-1)/m-1$ and run the ordinary filter on both rank coordinates. The [upper and lower bounds](ranks.md) give a worst-case cost of order $J/n$ in excess squared loss for a query with $J$ segments. This holds even with unequal lengths. The lower bound applies to every predictor. The upper bound uses cancellation between the two channels. It can require revising the estimates for earlier samples of the open segment.

We tested new monotone maps independently drawn for each channel and segment, using the [same 16 simulation seeds](rank_test.md) across methods. Here and in the next subsection the entries are **mean squared discrepancies** to the known-scale posterior, so smaller is better.

| Law and partition at 16,384 readings | Changed raw | Pooled ranks | Ranks per segment | Rank kept at arrival | Zero answer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wave, one segment | .9776 | .0000833 | .0000833 | .000108 | .3209 |
| Wave, four segments | .8823 | .8340 | .000356 | .00120 | .3209 |
| Wave, 16 segments | .7439 | .7720 | .00153 | .00735 | .3209 |
| Wave, four readings per segment | .4339 | .3859 | .2515 | .3381 | .3209 |
| Poly, one segment | .7020 | .000256 | .000256 | .000323 | .3304 |
| Poly, four segments | .7441 | .4747 | .00104 | .00355 | .3304 |
| Poly, 16 segments | .7380 | .5590 | .00406 | .0178 | .3304 |
| Poly, four readings per segment | .6394 | .5048 | .3982 | .5028 | .3304 |

![Error falls with the number of observations per known calibration period](../results/sweeps/rank_cost.png)

With four segments the mean log slopes between 256 and 16,384 readings were 1.006 [.971, 1.040] and 1.030 [.997, 1.064]. At four **readings** per segment the slopes were .009 [−.008, .025] and −.010 [−.025, .005]. With only four readings the Poly rule had higher error than answering zero at all six lengths. At one reading per segment both laws give exactly the zero answer. Worst-case rates and these finite examples answer different questions.

[All rank scores](../results/sweeps/rank_test/scores.csv) · [Paired intervals and slopes](../results/sweeps/rank_test/intervals.csv)

### When one channel carries the signal

A [more general calculation](margins.md) prices a marginal signal. Let $\mu$ be the mean of the independently drawn signed gains. For the covered laws with a nonzero marginal component the worst-case cost at time $n$ has order $J/n+\mu^2$, compared with $J/n$ for pure interactions. The upper bound for arbitrary smooth interactions also subtracts a discrete grid mean. The laws tested here have zero grid mean automatically. The proof for both channels uses a direction tangent to a score contour, so separate odd symmetry in both arguments is unnecessary.

A [one-channel test](margins_test.md) varies the mean polarity $b$ of a gain of magnitude 1.5. The sign path, ideal evidence and posterior are identical for each history across all six choices. Only the design of which polarity to use before the unknown transformation changes. For four known segments the results were as follows.

| Mean polarity | 0 | 1/64 | 1/16 | 1/4 | 1/2 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Excess MSE at 16,384 | .0000813 | .000118 | .000745 | .0101 | .0448 | .2972 |
| Mean log slope from 256 | 1.015 | .921 | .509 | .122 | .050 | .001 |

The balanced design gave a slope of 1.015 [.975, 1.054], while always using one polarity gave .001 [−.012, .015]. At the longest length even $b=1/64$ added .0000366 [.0000280, .0000451] in excess loss. At one reading per segment all designs gave .3148, the error for always predicting zero. This example has no trained component. The balance requirement concerns the acquisition law and exogenous keys.

[All 2,592 scores](../results/sweeps/margins_test/scores.csv) · [489 intervals](../results/sweeps/margins_test/intervals.csv)

## Learning interactions under changes to sensor scales

The [12-model test](interaction_replication.md) compared four two-channel measurement laws. The task is to learn a hidden sign process from 16-step labelled histories on canonical sensor scales. Weak tests 256 weaker observations over one time unit. We then change both sensor scales separately in each of four periods. The model sees the same sensor identity and duration, with no new labels. Treatments include feeding the changed readings directly and estimating each channel's position in its own distribution by its rank in that period. The latter requires change times and **revisits earlier readings** for a terminal prediction.

All [768 CPU fits](interaction_device.md) completed, 552 passed the in-distribution check, and all 72,351,744 ordinary outputs replayed exactly. Recomputing the unmodified Mild and Weak terminal outputs in the intervention code also reproduced the originals exactly. The [pilot](interaction_pilot.md) was separate. Poly was already used in development. The table gives mean terminal RMSE against the ideal posterior over 16 fresh seeds. Numbers in parentheses are the ID pass counts when fewer than 16.

| Model | Twist | Even | Single | Poly |
| --- | ---: | ---: | ---: | ---: |
| Direct SwiGLU | .5692 (0) | .5220 (5) | .5099 | .5760 (0) |
| Direct Feedback | .5495 (0) | .5035 (1) | .3031 | .5760 (0) |
| Cosine | .1623 | .0702 | .0297 | .2837 (9) |
| Series 3 | .3184 | .1219 | .5723 (0) | .0171 |
| Series 8 | .0339 | .0381 | .5722 (0) | .0427 |
| Series 16 | .0621 | .0650 | .5724 (0) | .0783 |
| Full 8 | .0377 | .0426 | .0391 | .0458 |
| Linear 8 | .0771 | .0831 | .5722 (0) | .0925 |
| Late Feedback | .0533 | .0582 | .5738 (0) | .0654 |
| Late Linear | .0813 | .0863 | .5738 (0) | .0975 |
| Late liquid | .4731 | .4797 | .5291 (3) | .4889 |
| Late GRU | .4742 | .4647 | .5794 (6) | .4802 |

Series 8 learns products of normalized Legendre terms of degrees one to eight on each channel. Full adds terms depending on each channel alone. All late models use the same degree-eight product basis and place the reading after attention. Series 8's mean alignment with the ideal signed evidence exceeded .995 on Twist, Even and Poly. On Single only the second channel matters. The same basis has exactly zero alignment there, and none of its scalar fits passed ID. Full 8 worked on all four, but Series 3 was substantially better on Poly, which is itself a product of two degree-three polynomials.

On Twist the late liquid and GRU both had ID RMSE near .087. Late Feedback reduced Weak error against them by .4198 [.3995, .4401] and .4210 [.4019, .4400]. The corresponding comparison with Late Linear was .0280 [.0228, .0332]. All three cleared the criteria, but only the first two showed the required increase over ID. Late liquid did not beat Late GRU on any of the three eligible tasks. The fourth task had just one seed qualifying for both. Of 76 comparisons on the original scales, 42 qualified, 34 passed and 14 also cleared the extra test for larger gains on the longer histories.

| Law and model | Original | Changed | One pooled ranking | Rank at arrival | Revisit within each period |
| --- | ---: | ---: | ---: | ---: | ---: |
| Twist, Series 8 | .0339 | .7642 | .7431 | .3364 | .2470 |
| Even, Series 8 | .0381 | .7548 | .6269 | .2481 | .1707 |
| Single, Full 8 | .0391 | .6539 | .5218 | .1772 | .1290 |
| Poly, Series 8 | .0427 | .7989 | .7104 | .3716 | .2591 |

At 64 observations per period, recalibration itself accounted for much of the remaining error. Comparing models after the same rank correction gave 11 passes in 42 eligible comparisons out of 76. Comparing within-period ranks with the three alternatives on the same weights gave 90 passes in 99 eligible comparisons of 144. The three sets and the 76 differences from ID share **one family of 372 tests**. Intervals throughout are marginal.

[Score and intervention rows](../results/sweeps/interaction_replication_scores/scores.csv) · [Parameters](../results/sweeps/interaction_replication_scores/parameters.csv) · [Comparisons](../results/sweeps/interaction_replication/contrasts.csv) · [Seed pairs](../results/sweeps/interaction_replication/contrast_seeds.csv)

### Balance at acquisition

The [long-record experiment](interaction_length.md) froze the six scalar models and gave them up to 65,536 readings. It used binary64 arithmetic and new test histories. The errors of the ideal and fitted laws now separate.

![Long-run sensor errors for an interaction, a single channel, and balanced acquisition](../results/sweeps/learned_ranks.png)

On Twist, with four known periods and 65,536 readings, Series 8 had RMSE .0312 with the original readings and .0342 with ranks. The exact law given the same ranks had .0140. On Even the three numbers were .0367, .0376 and .0101. Adding observations eventually exposes the error in what was learned from the short training histories.

On Single the same test gave .0365, .1072 and .1039 with Full 8. Even knowing the true law left a substantial error. We then changed **how often each sensor was used**, from four equal probabilities to $(16,21,20,7)/64$. This moves mean signed gain from $3/8$ to zero with exactly the same mean squared gain $41/16$. Coupled histories share the uniform draw for the key, but their keys, observations and ideal posterior can differ. The three errors became .0390, .0386 and .0050. Balancing reduced the ranked fitted model's RMSE by .0686 [.0622, .0750] and the ranked ideal model's by .0990 [.0924, .1056]. With original readings the fitted model's estimated reduction was −.0025 [−.0061, .0012]. This intervention requires control at acquisition. It cannot be applied retrospectively to a fixed file.

[8,960 scores](../results/sweeps/interaction_length/scores.csv) · [1,012 paired intervals](../results/sweeps/interaction_length/intervals.csv)

## Without change locations

Suppose the instrument does not report when its scale changes. How much information about **one final answer** is lost? In the [ideal experiment](hidden_changes.md) with fixed sensor law, centered independent signed gains, no rounding and up to $J$ periods, the minimax squared prediction error against the calibrated posterior has order
$$
 \frac{\rho(n,J)}n,\qquad
 \rho(n,J)=
 \begin{cases}
 1 & J=1,\\
 \log\log(16n) & J=2,\\
 J\log(en/J) & J\ge 3.
 \end{cases}
$$
This changes the known-location rate $J/n$. The distinction between one and two hidden changes parallels [piecewise constant mean estimation](https://arxiv.org/pdf/1705.06386#page=10). Here both the data seen by the estimator and the answer being evaluated depend on the unknown transformation. The lower bound applies even with arbitrary terminal computation.

There is a streaming construction. At time $i$, estimate the percentile of the reading from the preceding block of readings at each dyadic scale. The next reading will tell us whether it is below the current one. Under the independent reference law, that event's probability is the required percentile unless a change occurs between them. Mix the candidate forecasts over possible partitions with [tree weights](https://arxiv.org/abs/1211.0587), using the settled comparisons to score each partition. Keep separate histories for even and odd forecasts to respect the delay. This requires no known count or location of changes and never revises past estimates. The [bound](hidden_changes.md#likelihood-weighting-on-successive-comparisons) gives order $J\log(en/J)/n$ even for likelihood weights. A compressed version of the squared-loss tree needs only $O(\sqrt n\log^2(2n))$ stored numbers.

### Streaming test

The [simulation](hidden_test.md) used five known laws, common ideal histories and hidden changes of both slope and offset. For each length and segment count we used 512 histories grouped into 16 seeds. Each period had a random length. The results below are **mean squared errors** relative to the ideal posterior, averaged at $n=16{,}384$ and four periods.

| Signal | Pooled | Past 64 | Past 1,024 | Squared-loss tree | Likelihood tree | Known times at arrival | Known times revisited |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | .0999 | .00683 | .0178 | .00671 | .00293 | .000510 | .000100 |
| Twist | .4461 | .06484 | .0572 | .02683 | .01501 | .003301 | .000967 |
| Even | .2855 | .03180 | .0429 | .02002 | .00858 | .002412 | .000588 |
| Poly | .4124 | .06939 | .0583 | .03734 | .01807 | .004240 | .001234 |
| Sine | .3289 | .03929 | .0429 | .02377 | .01063 | .002722 | .000804 |

![Streaming tree, rank and window comparisons across lengths](../results/sweeps/hidden_changes.png)

Across all 140 combinations of length, law and period count, 67 marginal 95% intervals against the 64-reading window favored Likelihood, 12 favored the window. Against zero the counts were 90 and 42. At 4,096 periods and 16,384 readings, Likelihood was worse on average than predicting zero on Twist, Even, Poly and Sine. Its error on Twist reached .5322 against .3095 for zero. The worst-case rate can be constant in this regime. With no change at all, knowing the one period and ranking it in full is a strong special case. These simulations use a particular distribution of increasing transformations. The intervals are descriptive across correlated conditions.

[24,640 streaming scores](../results/sweeps/hidden_test/scores.csv) · [1,400 paired intervals](../results/sweeps/hidden_test/intervals.csv) · [Online implementation](../ranktree/__init__.py)

### A terminal query can revisit earlier estimates

Suppose we can revise the calibration at the end of the sequence. [Pair adjacent readings](revision.md) and assign the first of each pair to one list and the second to another. Compute candidate percentiles independently on each list. Each partner supplies a binary comparison for selecting among the candidates. Under the reference law the conditional expectation is the desired percentile except on pairs straddling a change. This works without the sign labels, the sensor law or the number of changes. With whole-list ranks, an estimator for one change and a streaming tree among the candidates, one procedure reaches all three rates in the display above. The bound also permits averaging estimates from different assignments.

We tested [nine choices](revision_test.md) on fresh data, including three recursive splits and two window widths. We compared the resulting selector to a basic three-choice version, to averaging the outputs under two different pair assignments and to a heuristic that refits the selected methods on the full record. Only the last step reuses observations involved in selecting a procedure to fit that same procedure. The selection bound does not cover that refit. The table gives excess mean squared error on Twist with 16,384 readings and a variable number of periods.

| Periods | Streaming | Basic | Nine choices | Two assignments | Refit | Given times |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | .000455 | .000953 | .001336 | .001003 | .000949 | .000224 |
| 2 | .006313 | .001660 | .002033 | .001425 | .001024 | .000619 |
| 4 | .017301 | .02943 | .004379 | .003411 | .002526 | .001472 |
| 16 | .05232 | .0832 | .01653 | .01400 | .009271 | .004019 |
| 4,096 | .5092 | .5125 | .4963 | .4917 | .4887 | .3705 |

At four periods on Twist the nine-choice version reduced error versus streaming by .01292 [.01002, .01583]. The refit reduced it by .01477 [.01190, .01764]. At the same length the two-period case favored just searching for one split. Across both lists, both channels and 512 histories the nine-choice selector used the single split 1,807 times in 2,048 selections. At four periods it chose a recursive split in 2,022 selections and a single split just 20 times. The selection counts apply across laws because the input coordinates and calibration changes were coupled.

Across five laws and all 120 conditions the nine-choice selector beat streaming on 89 means, with 68 positive and 21 negative marginal intervals for its improvement. The two-assignment average did so on 94 means with 82 positive and 19 negative intervals. The refit did so on 98 means with 87 positive and 16 negative intervals. No version made fast calibration changes harmless. At 4,096 periods even revisiting every reading with the true change locations on Twist was worse on average than the zero predictor's .2912. These tests continue to supply the true response once coordinates have been estimated.

[38,400 scores](../results/sweeps/revision_test/scores.csv) · [1,152 sets of choices](../results/sweeps/revision_test/choices.csv) · [2,520 paired intervals](../results/sweeps/revision_test/intervals.csv) · [Implementation](../ranktree/revise.py)

## How well could any linear memory have done?

Suppose the final prediction uses a linear recurrence followed by a binary softmax. Give the model the true sensor. Even allow it to compute a different set of weights for each set of readings, as long as those weights do not use the polarity keys. What is the smallest possible error? The answer changes if the output head can multiply several remembered values together.

The [interaction calculation](order_filter.md) takes $n$ readings in one time unit, each with evidence of order $a/\sqrt n$, and a sign with adjacent correlation $e^{-\kappa/n}$. If the half log odds can use products of at most $d$ keys, the optimal squared terminal posterior error is of order $\kappa^2 a^{2q}$, where $q$ is the next odd integer above $d$. Using a polynomial as the answer directly costs order $a^{2q}$. These rates are for bounded $a,\kappa$ and fixed $d$. A single linear memory with a final tanh can implement the static case exactly. A linear state with matrices that depend on each new key can also implement a normalized likelihood product, so the degree restriction matters.

The [numerical check](order_check.md) covers the entire observation space in a binary example. We summed over every effective key sequence for 108 choices of length, strength and rate, giving 2,515,968 sequence evaluations. No sampling intervals are needed. We used two lower bounds based on products absent from a proposed readout, and upper bounds given by actual predictors. A second calculation using positive path weights and extended precision changed the two lower bounds and projection upper bound by at most .0026% in relative terms. These are numerical checks of analytic inequalities.

For $n=16,\kappa=2$, the following intervals enclose the optimal **squared** posterior error up to floating-point accuracy. The readout uses tanh. Endpoints are rounded out for display.

![Degree limits and the effect of keeping the cubic part linear in the keys](../results/sweeps/order_filter.png)

| Amplitude | Degree 1 | Degree 3 | Degree 5 |
| ---: | ---: | ---: | ---: |
| 1/16 | [2.62, 2.65] × 10⁻¹⁰ | [4.95, 4.96] × 10⁻¹⁶ | [1.10, 1.11] × 10⁻²¹ |
| 1/8 | [1.51, 1.64] × 10⁻⁸ | [4.82, 4.83] × 10⁻¹³ | [1.71, 1.72] × 10⁻¹⁷ |
| 1/2 | [4.00, 38.6] × 10⁻⁶ | [1.34, 2.19] × 10⁻⁷ | [1.42, 1.55] × 10⁻⁹ |
| 1 | [4.40, 76.4] × 10⁻⁵ | [0.71, 37.2] × 10⁻⁶ | [0.29, 1.91] × 10⁻⁶ |

Doubling $a$ from 1/16 to 1/8 gives log-base-two risk ratios between 5.83 and 5.97, between 9.92 and 9.93 and between 13.90 and 13.92. The predicted limiting exponents are 6, 10 and 14. At larger amplitude the bounds become less informative. For the static case the logit approximation error is zero, and at $a=1/2$ the direct degree-one error was between .00324 and .00366.

**A better linear control.** At $n=16,\kappa=2,a=1/16$, a simple exponential discount gave $1.226\times10^{-9}$ squared error with tanh, over four times the projection upper bound. The [leading coefficient](order_constant.md) explains why. Some of the nominally cubic products have a repeated key whose square is one. Their contribution can be recovered with linear operations on the keys. In a [post hoc calculation](order_correction.md) this correction reached $2.6471\times10^{-10}$. Retaining all cubic terms gave $9.58\times10^{-15}$.

The correction helped in 88 of 90 nonstatic logit comparisons. Both reversals were at $a=1.5$. At that amplitude and the same length and rate the simple discount gave .0312, the corrected variant .0396 and the cubic Taylor map .1666. A linear readout obtained by projecting the true logit across all possible inputs did much better at .00254. Weak-signal expansions can be poor algorithms for strong observations. The unbounded computation of the projection makes it a useful diagnostic on small cubes. The scalar feedback recurrence has zero approximation error throughout when all parameters are supplied.

[All 648 degree comparisons](../results/sweeps/order_check/scores.csv) · [Independent arithmetic](../results/sweeps/order_precision/scores.csv) · [216 corrections](../results/sweeps/order_correction/scores.csv) · [Discrete and limiting coefficients](../results/sweeps/order_correction/limits.csv)

## A different reference duration in exactly the same model

**A large extrapolation gap arose without changing the set of functions the filter can learn.** A 38-parameter model trained for 768 updates reached .1922 terminal posterior RMSE at 256 readings. With the same starting function, minibatches and update count, placing its reference duration halfway between the two training spacings in log time reduced that error to .0465. Short-record error changed by only .0031. The effect held for both studied sensor laws and all three generating exponents.

In the [signed pilot](signed_pilot.md), 16 labels in each record supervise a changing hidden sign. A polarity and two uniform coordinates carry a noisy reading. One law has a nonlinear interaction and no signal from a single coordinate. The other includes a main effect and uses a faster switching rate. The clocks were $h_0=1/16$ and $2h_0$. The terminal tests use 64 or 256 readings spanning one unit of time. The ID score uses all positions in fresh 16-step records. The scores below measure distance to the latent sign's conditional mean, a simulator target withheld during fitting. Every fit had 393,216 sign labels.

For the scalar filter, a learned function $\phi$ with 36 coefficients supplies evidence $S\sqrt{h_*}(h/h_*)^p\phi(X)$ before the last tanh. A nonlinear discount updates the previous log odds at a learned rate. Exponent .5 gives identical initial functions for every $h_*$. At any exponent, a common rescaling of the coefficients changes the reference duration without changing predictions. Holding the coefficients fixed, the gradient in the power is proportional to $\log(h/h_*)$. With an endpoint reference, one of two equally frequent durations therefore has no direct gradient in the power. The other lets the power compensate for a small starting amplitude. The [replication](signed_replication.md) tests this explanation after observing the pilot's fitted exponents.

![Fitted powers and errors at a new duration for three references and a likelihood fit](../results/sweeps/signed_clock.png)

| Model | Passed ID of 96 | ID | 64 | 256 | Mean absolute power error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early SwiGLU | 71 | .2721 | .4394 | .5909 | — |
| Early GRU | 94 | .2048 | .3912 | .5963 | — |
| Early liquid relaxation | 75 | .2429 | .3772 | .6178 | — |
| Early Feedback | 61 | .2614 | .3866 | .6147 | — |
| Late liquid relaxation | 96 | .0577 | .2382 | .5085 | .1055 |
| Late Feedback | 96 | .0448 | .1191 | .2235 | .0513 |
| Late Disk | 96 | .0701 | .1015 | .1848 | .0405 |
| Lower reference | 96 | .0377 | .1214 | .1922 | .2197 |
| Upper reference | 96 | .0385 | .0981 | .1872 | .2226 |
| Middle reference (Pivot) | 96 | .0347 | .0428 | .0465 | .0262 |
| Middle, fourfold coefficient scale | 96 | .0376 | .0397 | .0468 | .0268 |
| Middle, linear memory | 96 | .0775 | .0931 | .1185 | .0746 |
| Middle, learned strength | 96 | .0397 | .0456 | .0487 | .0250 |
| Power fixed at .5 | 96 | .0351 | .0511 | .0665 | .0500 |
| Joint likelihood | 96 | .0116 | .0128 | .0154 | .0102 |
| Weighted local estimate | 96 | .0545 | .0574 | .0622 | .0126 |

The [26 neural arms](../results/sweeps/signed_replication_scores/scores.csv) completed 2,496 first attempts, with 2,413 ID passes. Replay reproduced all 235,143,168 outputs exactly. Of 306 directed tests, 262 met the ID requirement, 169 passed, and 141 also met the larger-than-ID criterion. This was [one family of 612 tests](../results/sweeps/signed_replication/contrasts.csv) including differences of gains. Estimates here average within-task means. Testing uses 16 paired seeds separately per task.

* **Reference duration.** Pivot beat each endpoint in every paired seed, on every task. Gains ranged from .0876 to .1874 over Lower and .0506 to .2392 over Upper. All 12 comparisons passed both criteria with adjusted $p=.01868$. Lower and Upper fitted mean powers .7197 and .2774 to a balanced set centered on .5. Increasing the coefficient scale fourfold flipped Lower's bias to a mean power of .3690. Choosing a reference interacts with optimization.
* **Feedback.** With the middle reference, the correctly specified nonlinear discount beat linear memory on all six tasks. Only the two tasks with true power .425 cleared the larger-than-ID test. Against freely learned feedback strength none met the required effect size. Late Feedback improved on late liquid relaxation in six of six but trailed the disk-based recurrence in all six means. The early models frequently failed ID. The evidence does not support a general advantage for the liquid FFN.
* **Stronger control.** The [six observation estimators](signed_reference.md) have extra structural knowledge and use a different objective and compute budget. The [pairing check](../results/sweeps/signed_controls/intervals.csv) matched all 96 banks by hash. Joint used those signs to estimate both the polynomial response and its clock. It beat Pivot by .0140 to .0472, with all six descriptive paired 95% intervals above zero. Fixing the likelihood fit at .5 helped at the two true .5 settings by .0025 and .0049 but cost .0470 to .0508 on the others. Accurate powers alone are insufficient. Weighted got close to Joint on the power yet lost .0424 to .0535 on the prediction.

These experiments identify one route to failure under fixed optimization. They leave open what happens with a different training schedule, a different sensor or a clock that is not a power law.

## Choosing a filter without looking at long records

In the [short validation experiment](signed_validation.md) each filter was frozen. Eight fresh validation sets per fit supplied additional labels at the original durations only. Short chooses the lowest short sign loss. Transferred first estimates the exponent and rate, then uses the [target-dependent loss](short_validation.md#choosing-from-a-library) on a separate portion of the same validation labels. Assume half fixes the exponent used in that rule. Given supplies the true power and rate. Clean uses a simulator's noiseless conditional means on the short records. The last two require extra information.

![Mean test risk across validation budgets, with two candidate libraries](../results/sweeps/signed_choice.png)

| Candidates | Extra labels | Short | Transferred | Assume half | Clean | Given | Test minimum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Neural | 4,096 | .08690 | .12964 | .01482 | .01224 | .00304 | .00185 |
| Neural | 16,384 | .06120 | .06762 | .01497 | .01246 | .00239 | .00185 |
| Neural | 65,536 | .03289 | .01800 | .01426 | .01132 | .00220 | .00185 |
| Neural | 262,144 | .02201 | .00565 | .01386 | .01176 | .00207 | .00185 |
| All | 4,096 | .04694 | .14270 | .01491 | .00063 | .00236 | .00051 |
| All | 16,384 | .01822 | .07247 | .01459 | .00063 | .00131 | .00051 |
| All | 65,536 | .00565 | .01745 | .01417 | .00062 | .00067 | .00051 |
| All | 262,144 | .00187 | .00457 | .01419 | .00062 | .00056 | .00051 |

These are **mean squared errors** in a separate bank of 16,384-reading terminal tests. The test minimum is an unattainable choice for each bank. At the largest budget Transferred improved on Short in all six neural-only means, with three positive [paired intervals](../results/sweeps/signed_validation/intervals.csv). With six statistical candidates added it lost in all six, with four intervals entirely against it. Short then chose one of the two likelihood fits on all 768 draws. Its long-record error was still more than twice the descriptive result of always choosing Joint (.000826). Likewise, always choosing Pivot gave .00436 within the neural library. These two fixed choices were identified after looking at the results.

The [122,880 choices](../results/sweeps/signed_validation/choices.csv) show why a small calibration set is hazardous. Mean absolute power error in validation fell from .167 to .024 across the budget range. With only 4,096 labels, Transferred chose the upper-reference model on 331 of 768 neural-only draws at the longest horizon. At 262,144 it chose one of the two middle-reference models with matched curvature on 502 draws. The asymptotic comparison for validation allows constants. It gives no guarantee of beating ordinary selection in a particular library. All four lengths have [candidate scores](../results/sweeps/signed_validation/scores.csv), with uncertainty across the 16 fitted seeds per task.

## When each input channel changes calibration

The [independent channel test](signed_channels.md) passed 24 fixed predictors through changes in both sensor scales. Each channel changed at its own hidden times during the same test record. Scales were monotone within a period. Reconstruct the two coordinates without looking at signs, sensor laws or polarity keys. Keep the prediction target equal to the true posterior on the original coordinates. The selector uses the full record available at the terminal query. Its refit revisits the detected periods. Both differ from streaming prediction at every position.

| Model | Periods per channel | Changed readings | Pooled ranks | Streaming | Selector | Refit | Given cuts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint | 1 | .60032 | .00094 | .00134 | .00156 | .00133 | .00094 |
| Joint | 4 | .59316 | .37348 | .01144 | .00357 | .00230 | .00143 |
| Joint | 16 | .59262 | .49201 | .03565 | .00979 | .00539 | .00286 |
| Joint | 4,096 | .58199 | .51796 | .50867 | .50192 | .49123 | .31818 |
| Pivot | 1 | .60555 | .00433 | .00459 | .00491 | .00468 | .00433 |
| Pivot | 4 | .59820 | .37684 | .01364 | .00670 | .00555 | .00472 |
| Pivot | 16 | .59203 | .49598 | .03826 | .01352 | .00870 | .00618 |
| Pivot | 4,096 | .58746 | .52521 | .51551 | .50708 | .49625 | .31856 |

The table gives MSE at 16,384 readings across six tasks and 16 fitted seeds. Without scale changes Joint gave .00081, Pivot .00424 and the lower-reference model .15119. The latter's .15204 with refitted ranks at four periods shows that recovering the inputs cannot repair a bad clock. When the true coordinates went through one monotone change at the very start, one pooled ranking was best among these corrections. At four and 16 periods the selector beat pooled and streaming estimates with positive paired intervals on every task for both fitted models. At 4,096 periods even the true sensor function with refitted ranks gave .49129, worse than zero (.38940). Knowing the cuts helped substantially but still left .31741.

For four periods, Joint with refitted ranks improved from .08705 at 256 readings to .00583 at 4,096 to .00230 at 16,384. With one period per four readings on average, the error instead went from .45368 to .48215 to .49123. The number of observations between changes matters. See all [172,800 scores](../results/sweeps/signed_changes/scores.csv), [22,968 paired intervals](../results/sweeps/signed_changes/intervals.csv) and [coordinate errors](../results/sweeps/signed_channels/scores.csv). The [combined risk calculation](learning_changes.md) describes the large-sample costs of sensor uncertainty, unknown clock and hidden changes under stated regularity conditions.

## How far can a better model get with the same two durations?

The previous experiments assume a power law. Here the response can curve on a log scale. Take the original spacings $1/16$ and $1/8$, with all training records only 16 readings long. Five possible sensors share exactly the same distribution at both. Their evidence on a query of length 16,384 over one time unit differs by a factor of up to $e^{.8}$. The sign rate and physical time of the query remain fixed. No extrapolator can distinguish the five worlds using the training data alone.

**A fresh test history can itself reveal the change.** Give the predictor the true unscaled sensor, power and sign rate, tell it the alternatives are the two opposite shifts with equal probability, and let it use every observation in the new record. Let $m_\pm$ be the two possible posterior means of the last sign and $\pi$ the posterior probability of the positive shift given this record. The minimum expected squared error under the mixture is
$$
 B=\mathbb E[\pi(1-\pi)(m_+-m_-)^2].
$$
This bounds the worst of the two expected errors from below for **any** predictor restricted to training at the original intervals. It permits any number of original training labels. We compute both likelihoods by integrating over hidden sign paths. A second implementation propagates the two unnormalized masses. The bound concerns a single test record with no previous adaptation to the new spacing.

In the [development run](clock_experiment.md) 96 independent smooth sensors gave an estimated $B=.00913$. Use the first half of the labels at $1/16$ to learn a polynomial sensor and rate. The remaining labels estimate two log gains. Extrapolate their line in log duration and clip. Design chooses two spacings and a split from a [curvature and variance calculation](extrapolation_design.md#exactly-optimizing-a-linear-design-criterion). Wide takes equal calibration groups at the base and the shortest allowed training interval $1/4096$. Near uses the two shortest intervals with ratio two. Flat assumes no curvature when allocating the two calibration groups. The planned primary estimators use no shrinkage.

| Average over five worlds | 16,384 labels | 65,536 labels | 262,144 labels |
| --- | ---: | ---: | ---: |
| Original pair | .04049 | .01670 | .01174 |
| Original joint likelihood | .02852 | .01422 | .01119 |
| Fixed power .5 | .02088 | .01542 | .01415 |
| Flat | .02503 | .01076 | .00750 |
| Wide | .03809 | .01447 | .00483 |
| Near | .07509 | .04883 | .01750 |
| Design locations, equal split | .03673 | .01605 | .00556 |
| Design | .02986 | .01111 | .00434 |
| Design with shrinkage | .01840 | .00896 | .00445 |
| Given target gain | .00785 | .00186 | .00044 |

With fewer labels, shrinking the fitted log gain toward zero helped. At the lowest budget the unclipped extrapolation for Near fell outside the allowed range 63% of the time. Design also lost to the fixed power there. At the highest budget Wide was competitive with Design. Their estimated difference was .00049 with marginal 95% interval [−.00035, .00134]. These [40,320 scores](../results/sweeps/clock_experiment/scores.csv) informed the budget choice for the independent test. [Calibration data](../results/sweeps/clock_experiment/calibration.csv) · [Mean and worst cases](../results/sweeps/clock_experiment/summary.csv) · [Intervals](../results/sweeps/clock_experiment/intervals.csv)

## The independent test on 256 sensors

**Two spacings sufficed.** Replace the longer training spacing of $1/8$ with $1/4096$. Give half the labels to the sensor at $1/16$ and all the rest to measuring its response at $1/4096$. Fix the gain at the base interval to one. This simple plan needs one fewer freely estimated gain than Wide. The test observations still arrive four times faster than anything seen during training. The [frozen comparison](clock_holdout.md) used 262,144 sign labels on each new system, 64 queries per endpoint and three methods tested against the bound across five laws. The five-world risks below average within each law over independent sensor, data and fit draws. A given law applies to the whole population in that column.

![Where the training laws agree, and simultaneous intervals for the improvement over the old information bound](../results/sweeps/clock_holdout.png)

| Training rule | Power | Quadratic − | Quadratic + | Late bend − | Late bend + | Mean | Largest mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original joint | .00129 | .01333 | .01265 | .01333 | .01265 | .01065 | .01333 |
| Wide | .00405 | .00525 | .00335 | .00735 | .00753 | .00551 | .00753 |
| Design | .00404 | .00480 | .00304 | .00633 | .00585 | .00481 | .00633 |
| Two spacings | .00245 | .00339 | .00226 | .00590 | .00610 | .00402 | .00610 |
| Given gain | .00044 | .00038 | .00043 | .00038 | .00043 | .00041 | .00044 |

The independent estimate of $B$ was **.009097** with a marginal 95% Monte Carlo interval [.008901, .009293]. For each method and law we estimated $B$ minus its MSE on the same draws. Bonferroni-adjusted two-sided Student intervals across the 15 comparisons gave strictly positive lower endpoints on all five for Design (smallest .001259) and Two spacings (smallest .001905). Wide just missed this criterion on Late bend + (−.000010). All refer to averages over a specified sensor distribution. They give neither a guarantee on every individual sensor nor a lower bound on each law in isolation. Original joint still won among feasible methods on the unmodified power.

Two spacings beat Design by .000792 on the five-world mean with marginal paired 95% interval [.000454, .001130]. The exact linear-design result assumes an unknown intercept and a particular variance law. Fixing the base gain and using the large base sample to anchor the response can do better in this binary experiment. The robust empirical result concerns where the training data were collected.

**The recurrence still matters.** For Two spacings, keep the learned response and gain, then replace only the nonlinear discount with exponential linear memory and a final tanh. MSE rose from .00402 to .06416. Fitting the linear discount and amplitude against short sign loss improved this to .02710. Its paired gap to the nonlinear filter was .02308 [.02027, .02589]. Even with the test gain supplied the refitted linear control gave .02648. This ablation tests a specific linear memory, separate from the [known-system lower bounds](order_filter.md). It cannot distinguish a sequential nonlinear implementation from an exact matrix product computing the same posterior.

[All 6,400 method and law scores](../results/sweeps/clock_holdout/scores.csv) · [Calibration](../results/sweeps/clock_holdout/calibration.csv) · [All intervals](../results/sweeps/clock_holdout/intervals.csv)

## When earlier unlabelled records are available

One unlabelled reading is marginally uninformative about the gain. Correlations between two readings carry its square because the hidden sign persists. On independent data from the new spacing, a discounted sum of all pair products lets us estimate the gain without sign labels. In the [rate calculation](target_repeats.md), the amount of information depends on the number of independent target histories. Even infinitely many such histories cannot resolve the overall sign convention without another source of information.

The [follow-up](target_gain.md) reused the first 96 systems from the independent test with new unlabelled histories. All three adaptation methods had 131,072 short labels at the base spacing and used identical frozen sensor and rate estimates. The new inputs had no labels. Compare using two blocks, all pairs or the marginal likelihood of every polarity under the fitted model. The latter sums over both possible sign states at every position. Each prediction is made on a separate query.

![Error with more unlabelled records and the split by true gain](../results/sweeps/target_gain.png)

| Additional records | Two blocks | All pairs | Likelihood | Likelihood at weaker gain | Likelihood at stronger gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | .04107 | .02999 | .03066 | .02835 | .03021 |
| 4 | .03045 | .01511 | .01394 | .01813 | .00773 |
| 8 | .02110 | .00956 | .00855 | .01340 | .00395 |
| 16 | .01590 | .00609 | .00549 | .00907 | .00218 |
| 64 | .00527 | .00226 | .00216 | .00372 | .00089 |
| 256 | .00155 | .00081 | .00083 | .00123 | .00052 |

The first three columns weight the three distinct endpoint laws equally. Under this weighting Two spacings gave .00385 and Original joint .00913 on the same 96 systems. With eight histories, exactly matching the number of additional labelled positions, the marginal likelihood lost to Two spacings by .00470 [.00290, .00649]. With 64 histories it beat Two spacings by .00169 [.00094, .00244], using eight times as many calibration readings. At 256 histories the all-pairs rule was within .000015 of the likelihood fit on average. The likelihood grid hit its gain boundary on 46% of the one-history fits and 1.4% at 256.

The [mixture lower bound](../results/sweeps/target_gain/bounds.csv) for the two opposite endpoints fell from .00915 without prior target records to .00270 at eight and .000115 at 64. The empirical estimate at 256 is near zero and unreliable for rare histories that still leave substantial uncertainty. These are descriptive measurements of how the problem changes with additional data. The pure extrapolation comparison above used none. [All fitted outcomes](../results/sweeps/target_gain/scores.csv) · [Intervals](../results/sweeps/target_gain/intervals.csv)

## Changing the reference on 96 new sensors

The [six earlier systems](#a-different-reference-duration-in-exactly-the-same-model) suggest much of the long-record failure is an optimization effect. To test its scope, each of [96 independent draws](surface_replication.md) specifies a new non-polynomial observation function, sign switching rate, power, training and test bank, and initialization seed. Each model learns one sensor from 393,216 sign labels in records of length 16 at intervals $1/16$ and $1/8$. Mild uses 64 readings in one time unit and Weak uses 256. The scalar recurrence has one state. Its polynomial sensor is a 36-dimensional approximation. The [alternative antisymmetric MLP](surface_family.md) learns features from the same two real coordinates. The test measures generalization of the training method across systems. Each model was retrained.

At each polynomial anchor, the trainable parameters specify **exactly the same functions**, with a gain conversion depending on the time exponent. The predictions are identical at initialization. Training at the lower reference drove the power up to .7252 on average. Training at the upper reference drove it down to .2763. The generating powers were between .44 and .56. The midpoint fit averaged .5090. These shifts had small effects on the short validation set.

![Power estimates against truth and matched short and long errors](../results/sweeps/surface_parameters.png)

The entries are averages of within-draw terminal posterior RMSEs. Joint and Half are separate estimators that fit the conditional observation likelihood on signs and count flips. They use the same labels with a different loss, optimizer and structural knowledge. The neural Fixed arm uses the same sign prediction loss as the other neural fits. It and Half both fix the power at .5. The last column is mean absolute error in the exponent.

| Model | ID passes | ID | Mild | Weak | Uneven | Power error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | 68 | .29295 | .48500 | .62720 | .63216 | — |
| GRU | 77 | .23985 | .43325 | .65779 | .66836 | — |
| Liquid | 70 | .25397 | .38801 | .64520 | .58679 | — |
| Feedback | 69 | .25493 | .38896 | .68103 | .63640 | — |
| Late GRU | 96 | .07355 | .28569 | .58321 | .61403 | .15557 |
| Late liquid | 96 | .06330 | .26953 | .53896 | .48951 | .10852 |
| Late feedback | 96 | .04627 | .11521 | .21450 | .25026 | .04935 |
| Lower | 96 | .03686 | .11741 | .19327 | .17247 | .22416 |
| Upper | 96 | .03739 | .09937 | .20392 | .20304 | .22468 |
| Midpoint | 96 | .03318 | .03603 | .04058 | .03959 | .02458 |
| Fixed | 96 | .03322 | .03453 | .04013 | .03966 | .03112 |
| Two thirds | 96 | .03618 | .06230 | .13097 | .12923 | .15908 |
| RMS | 96 | .03506 | .04650 | .09662 | .09538 | .12436 |
| Faster RMS | 96 | .03753 | .03574 | .04191 | .04167 | .03564 |
| MLP lower | 96 | .09108 | .11840 | .16241 | .14928 | .15616 |
| MLP midpoint | 96 | .09073 | .08480 | .08451 | .08357 | .02219 |
| MLP Fixed | 96 | .09071 | .08610 | .08809 | .08634 | .03112 |
| Half likelihood | 96 | .01216 | .01964 | .03024 | .02855 | .03112 |
| Joint likelihood | 96 | .01178 | .01278 | .01574 | .01527 | .01144 |

The 2,304 original fits finished on their first attempt and 2,204 passed ID. The direct liquid versus GRU, SwiGLU and Feedback comparisons are **ineligible**. Late liquid beat late GRU on 58 of 96 draws. Its .0443 average gain missed the adjusted sign-test gate. Late feedback beat both other late models on at least 95 of 96 draws. These results support exploiting the measurement structure. There is still no general liquid advantage.

The [128-test family](../results/sweeps/surface_replication/contrasts.csv) contains 64 primary comparisons and each gain minus its ID gain, with one Holm adjustment across both. Of 54 eligible primary comparisons, 44 passed the effect, direction and adjusted probability gates. Of these, 34 also passed the larger-than-ID gate. The two misconfigured controls below are counted at the actual settings. Positive numbers are reductions in Weak error. Intervals are marginal paired 95% Student intervals over systems. The exact tests concern the probability of winning a nontied pair.

* **The reference effect survives.** Midpoint won all 96 pairs against Lower, gaining .15269 [.14689, .15848], and all 96 against Upper, gaining .16334 [.15380, .17289]. The MLP midpoint also won every pair against its lower counterpart, gaining .07790 [.07197, .08383]. Each of those gains exceeded its ID effect by at least .0775 on average. Keeping squared evidence fixed across training durations helped relative to Lower, yet RMS lost to Midpoint in 87 pairs. Increasing the coefficient step size improved RMS.
* **A fixed half power is competitive.** Midpoint won 52 of 96 comparisons against Fixed but its mean gain was −.00045 [−.00498, .00408]. The true powers are concentrated close to .5. Keeping a strong prior is useful at this training budget.
* **Direct observation fitting still leads.** Joint beat Midpoint on 95 draws, gaining .02484 [.02118, .02850], but its additional gain over ID was only .00344. Joint also beat its own Half control on 78 draws by .01450 [.01157, .01743], with an additional .01411 over ID. Midpoint and Joint had mean sign MSE .58593 and .58346. Differences in excess error can be much larger proportionally than differences in the total noisy sign loss. The latter includes irreducible uncertainty.

[All primary neural scores](../results/sweeps/surface_replication_scores/scores.csv) · [Statistical controls](../results/sweeps/surface_replication_scores/reference.csv) · [Paired draws](../results/sweeps/surface_replication/contrast_seeds.csv) · [Fitted observations](../results/sweeps/surface_replication_scores/parameters.csv) · [Replay](../results/sweeps/surface_replication/replay.json)

### Two controls at the wrong reference

During replay I found that the polynomial controls named **pivot_linear** and **pivot_learn** in the surface configs inherited a lower reference of zero. The earlier signed factory defaulted to a midpoint reference. The predictions at initialization coincide at all references, so the original equality check missed this. The [config](../configs/surface_replication.json) and the original results are preserved. At the lower reference they gave Weak errors .22285 and .18836. Neither original comparison to Pivot isolates feedback strength.

I ran the [explicit midpoint follow-up](surface_midpoint.md) on the same 96 draws. Its three arms each set the reference explicitly. A new test checked the output after moving the exponent away from its initial value. All 96 repeat Pivot models matched the original data, weights and predictions by SHA-256, and all 288 fits passed ID. All 27,131,904 outputs replayed exactly. In a separate family of 12 follow-up tests five of six main effects and four of six additional gains passed the numerical gates. This is a post hoc correction. There are no extra independent systems.

| Midpoint update | ID | Weak | Pivot wins | Mean gain of Pivot on Weak | Extra gain over ID |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed correct feedback | .03318 | .04058 | — | — | — |
| Linear memory | .08149 | .10906 | 94 | .06848 [.06011, .07685] | .02017 |
| Learned feedback strength | .03709 | .04528 | 72 | .00470 [.00336, .00604] | .00078 |

The matched linear-memory difference persisted. The learned-strength difference fell well below the .01 effect threshold. Both corrected controls improved on all 96 pairs against their own lower-reference versions. [Three-arm scores](../results/sweeps/surface_midpoint_scores/scores.csv) · [All repeated digests](../results/sweeps/surface_midpoint_scores/repeats.csv) · [Corrected comparisons](../results/sweeps/surface_midpoint/contrasts.csv)

## What repairing one parameter can do

Can the learned features be retained? For all 19 scalar models per system, reconstruct each fitted sensor and keep its shape fixed. Reuse the **same** training bank for one pass fitting two scalar gains by the [conditional likelihood](surface_calibration.md). Their ratio supplies the revised exponent. A separate transition count supplies the sign switching rate. Change the exponent, amplitude and rate individually, in pairs and together. No new test records enter fitting. These diagnostics charge the extra work to the revised predictor, typically .026 seconds for a polynomial sensor or .101 seconds for an MLP on one CPU thread. Comparison to a longer training schedule is open.

The endpoint below is now **mean squared error** to the posterior at the last of 16,384 readings, over 64 new records for each of the 96 systems. Short fitting records still contain only 16 positions. All 1,824 scalar fits enter. “Both” changes scale and exponent. “All” also changes the rate. “True power” replaces only the exponent using privileged information. For Fixed, the intervention releases its original constraint.

![Effect of correcting the power, amplitude and sign rate on posterior MSE](../results/sweeps/sensor_calibration.png)

| Fitted model | Original | Exponent | Amplitude | Rate | Both | All | True power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lower | .162887 | .002330 | .141626 | .164031 | .001280 | .001259 | .001911 |
| Midpoint | .004895 | .001626 | .003781 | .004955 | .001323 | .001296 | .001076 |
| Upper | .274018 | .001410 | .265860 | .273125 | .001333 | .001297 | .000652 |
| Fixed | .005702 | .001534 | .004907 | .005687 | .001318 | .001294 | .001060 |
| RMS | .077530 | .001340 | .083708 | .077039 | .001338 | .001305 | .000678 |
| MLP lower | .097894 | .008310 | .083973 | .098553 | .008186 | .008186 | .008203 |
| MLP midpoint | .009682 | .008173 | .010257 | .009662 | .008375 | .008353 | .007701 |
| Linear memory, midpoint | .034181 | .014218 | .037109 | .071325 | .015416 | .044924 | .013247 |
| Learned strength, midpoint | .006086 | .002140 | .005518 | .010045 | .002249 | .006269 | .001514 |

Changing **only the exponent** of Lower reduced MSE on every draw, by .160557 [.150642, .170473] on average, a 98.6% relative drop in the mean. The mean absolute exponent error fell from .22416 to .01141. Changing only the rate increased MSE on 79 of the 96 draws. The original .157993 [.147836, .168149] advantage of Midpoint over Lower changed to −.000037 [−.000065, −.000010] with the three scalar quantities refitted in both. The large gap is therefore contingent on how the clock was estimated. The MLP gains are smaller once it starts at the midpoint. Refitting the exponent cannot replace missing shape information.

These observations depend on the update. For midpoint linear memory, changing the exponent helped on 78 systems, yet replacing the rate and scale as well left higher mean error than the original. A rate inferred from real sign flips need not be the best rate inside a misspecified recurrence. Joint likelihood on the entire polynomial sensor still gave the lowest mean of these comparisons at .000877, against .004906 for Half and .001259 for repaired Lower. The [transfer theorem](clock_certificate.md) concerns ideal population losses under additional assumptions. The experiment uses a particular training algorithm and finite measurements.

[Individual fits](../results/sweeps/surface_calibration/fits.csv) · [52,608 scores](../results/sweeps/surface_calibration/scores.csv) · [680 paired intervals](../results/sweeps/surface_calibration/intervals.csv) · [Script](../scripts/surface_calibration.py). Recomputing losses from every forecast and reconstructing the first history of every cell with a second recursion and independent feature calculation gave a largest forecast difference below $2\times10^{-12}$.

## A million labels at the wrong intervals

Suppose even the mapping from a sensor value to a polarity probability is unknown. In the [one-dimensional model](unknown_link.md) the two observable regression curves encode a contraction $g$. Its whole iterations give test responses exactly on one lattice of log durations. Between these durations an estimator needs a fractional iterate. For a monotone sensor and detector with Lipschitz derivatives, the derivation gives a worst-case terminal squared error of order $N^{-4/5}$ at 64 or 256 readings but $N^{-2/5}$ at 128. This compares fixed lengths as $N$ increases. [Near alignment](near_alignment.md) refines the transition for growing lengths. The exponents follow from proofs under the model, with no independent mathematical review yet. The measurements below concern absolute costs at one budget.

Consider two explicit candidate detectors. Linear has a linear conditional response. Warp has an oscillation periodic in log magnitude and a smooth cutoff near zero. The candidates coincide exactly at $h=1/16$ and on 99.5% or more of the coordinates at $1/4$. At $h=1/8$ their phases separate. With a fair prior, write $B_0$ for the best expected squared error of predicting the true terminal posterior using just the test inputs. At **128 readings** and 1,048,576 labels, [the finite comparison](link_bound.md) gives
$$
 B_{\rm Original}>.99982 B_0,\qquad B_{\rm Split}<.00011 B_0.
$$
Original allocates half to each endpoint. Split moves one third to the middle. The ratio exceeds 9,000 in this deliberately constructed **two-known-candidate** problem. The result allows any learning architecture and the complete test history. It says nothing comparable about the ratio for fitting an unknown response function. The absolute scale of $B_0$ is small.

![Alternation of the posterior ambiguity and the actual fitted costs](../results/sweeps/detector_gap.png)

In the [replication](link_replication.md) on 96 independent draws of the short and test histories, the two-candidate $B_0$ was .00018714 [.00018019, .00019408] at 128 and about $1.8\times10^{-11}$ and $1.7\times10^{-10}$ at 64 and 256 respectively. With the original labels the estimate at 128 was .00018714 again. **The split estimate is too small for direct sampling.** In the saved calculation the sampled mean squared difference to the true component rounds to zero. The conditional variance remains positive, dominated by rare ambiguous training samples that are essentially absent here. The finite inequality above does not depend on evaluating that tail by simulation. [Training affinities](../results/sweeps/link_replication/affinities.csv) computed by two orders of quadrature agreed within the planned tolerance.

For learning the function, the [six fitted estimators](link_test.md) use paired draws from these two worlds plus a third, Smooth. The harmonic estimator encodes the known log frequency and fits its coefficients. The spline lacks that frequency prior. Each uses the middle curve on Split to take the fractional step. At 128 readings the MSEs are as follows.

| Law | Line, Original | Fixed half, Original | Spline, Original | Spline, Split | Harmonic, Original | Harmonic, Split |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | .000020 | .000004 | .002806 | .001245 | .000547 | .000442 |
| Warp | .000769 | .000753 | .003248 | .001319 | .001309 | .000524 |
| Smooth | .002556 | .000923 | .003279 | .001415 | .000645 | .000518 |

For Warp, Split improved harmonic error on 82 of 96 draws by .000785 [.000621, .000949]. At 512 readings the gain fell to .000399 and at 2,048 to .000175. The fixed half-power line beat Split harmonic at both of those longer lengths. At whole steps all composition variants within a basis and design matched as required, and collecting fewer examples at the endpoints could hurt. These outcomes distinguish resolving a particular ambiguity from estimating an entire observation law.

[24,192 fitted errors](../results/sweeps/link_replication/scores.csv) · [4,032 two-world outcomes](../results/sweeps/link_replication/bounds.csv) · [All marginal intervals](../results/sweeps/link_replication/intervals.csv) · [Independent replay](../scripts/link_check.py)

## Testing three training designs

Can a single design give the best worst-case statistical rate without knowing the target grid? For the model above [the random-spacing argument](random_spacing.md) gives a positive answer. Integrating the conditional response over log durations and dividing its coordinate derivative by the response gap at the two endpoints yields a new coordinate. In that coordinate extrapolation is a translation. The formula requires the input coordinate, the binary labels and the range of durations. It needs no calibrated function of the sensor value. Under the smoothness and monotonicity assumptions the rate at every fixed target length in scope is $N^{-4/5}$. This claim concerns an increasing sample size. It does not fix the required budget.

The [practical test](transport_replication.md) offers a counterweight. Each of 96 draws has three sensors, 786,432 training labels per design, nine held-out lengths from 64 to 4,096, and 42 combinations of fitting rule and design. **Ends** uses only the two endpoints. **Middle** moves one third to their geometric mean. **Spread** moves the same third to independent uniformly drawn log spacings between the endpoints. The original endpoints are still longer than any test duration. Controls fit four odd powers, a 16-cell spline or a harmonic basis. The smooth laws here are independently randomized in both the sensor and detector. Stress varies the amplitude and phase of the deliberately hard detector. Linear repeats the exactly half-power linear law.

The table gives mean terminal posterior MSE multiplied by 1,000, weighting all nine lengths equally. All rows except Slope use the four-term odd basis. Steps uses measured maps and interpolates any missing fraction. Integral uses trapezoid, Simpson or measured uniform averages for Ends, Middle or Spread. The last row pulls the log derivative halfway toward the value for half power.

| Design and rule | Smooth | Stress | Linear |
| --- | ---: | ---: | ---: |
| Spread integral | 1.887 | 1.241 | .864 |
| Ends steps | 1.331 | .873 | .485 |
| Middle with half step | 1.849 | 1.208 | .874 |
| Middle integral | 1.828 | 1.236 | .843 |
| Ends slope | 6.823 | .278 | .040 |
| Ends integral | 1.556 | 1.164 | .751 |
| Ends fixed half | 3.126 | .252 | .025 |
| Spread pulled integral | 1.349 | .653 | .402 |

**One of fifteen planned improvements passed.** Spread integral beat Ends slope on Smooth in 74 of 96 draws, with a mean reduction of .004937 [.003438, .006436] and Holm-adjusted sign probability $1.13\times10^{-6}$. Against Ends steps it lost on average in each family. Its deficits were .000556 on Smooth, .000368 on Stress and .000379 on Linear. A step at the geometric mean and a continuum of training spacings were close in this fixed-basis comparison. Shrinking the learned derivative helped, particularly on the linear control. Increasing the number of fitted ordinates in the integral estimator was costly. On Smooth, the estimated MSE went from .001887 with odd powers to .011219 with the 16-cell spline. With this budget both the basis and the estimation variance matter. The derivation gives no guarantee that this finite estimator or even this allocation wins.

[108,864 scores](../results/sweeps/transport_replication/scores.csv) · [All means](../results/sweeps/transport_replication/intervals.csv) · [504 paired comparisons](../results/sweeps/transport_replication/comparisons.csv) · [Fitting and transport code](../scripts/transport_pilot.py)

## Learning a change of time between two fitted functions

We refit the same [96 draws](conjugate_reanalysis.md) using a joint likelihood. The [model](conjugate_model.md) first maps the sensor coordinate through one learned monotone spline, scales it by a power of duration, then applies another monotone spline. A scalar sign filter combines the resulting measurements. An optional change of coordinates has just two learned coefficients. They alter the power rule between the two training intervals while leaving both endpoints **exactly unchanged**. Each model has the same transition-rate estimate and sees the same labels as its controls.

The table shows mean terminal posterior MSE multiplied by 1,000 over all nine lengths. Power uses a linear detector. Detector fixes the input map to be linear. Joint fits both splines. Periodic includes the two timing coefficients. The final two columns fix the exponent to one half, which gives the correct power to Stress and Linear.

| Family and allocation | Power | Detector | Joint | Periodic | Joint half | Periodic half |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Smooth, Ends | 4.848 | 1.439 | 1.037 | 1.037 | .558 | .558 |
| Smooth, Middle | 5.317 | 1.985 | 1.282 | 1.306 | .657 | .672 |
| Smooth, Spread | 5.074 | 1.874 | 1.236 | 1.259 | .620 | .647 |
| Stress, Ends | 6.868 | .397 | .788 | .788 | .395 | .395 |
| Stress, Middle | 8.017 | .713 | .925 | .586 | .311 | .162 |
| Stress, Spread | 7.025 | .482 | .802 | .568 | .315 | .161 |
| Linear, Ends | 6.199 | .166 | .491 | .491 | .143 | .143 |
| Linear, Middle | 7.240 | .176 | .618 | .612 | .159 | .162 |
| Linear, Spread | 6.541 | .163 | .593 | .591 | .154 | .160 |

The timing correction helped primarily on the sensor constructed to have that oscillation. At fixed half power with Spread, the posterior MSE reduction on Stress was .000153 [.000127, .000180], with 91 of 96 improvements. Middle and Spread gave almost the same corrected result. On Smooth, including the extra coefficients raised MSE by .000027 [.000011, .000042] with Spread. On Linear they raised it by .000006 [.000002, .000009]. The earlier fixed-half odd polynomial reached .000025 on Linear using Ends. The extra spline flexibility has a cost.

These are retrospective paired estimates with marginal 95% intervals. The same training and query data informed the preceding experiment. The 4,608 distinct optimizations all returned convergence, seven at a parameter bound. Another 576 fitted predictions followed from exact equivalences on the endpoints. Every array and score reproduced exactly. This diagnostic motivates a new experiment where the oscillation frequency is hidden from the fitting rule and can fall outside its dictionary.

[Fit diagnostics](../results/sweeps/conjugate_reanalysis/fits.csv) · [46,656 scores](../results/sweeps/conjugate_reanalysis/scores.csv) · [All intervals](../results/sweeps/conjugate_reanalysis/intervals.csv) · [1,728 paired estimates](../results/sweeps/conjugate_reanalysis/comparisons.csv)

## Which extra duration should we measure?

Suppose the unknown part of the sensor is a sinusoidal distortion with either one or two oscillations per period. Train on the two original durations $h_0=1/16$ and $4h_0$. For the last third of the label budget choose another duration $h_0 4^z$. **At both endpoints every possible oscillation gives identical training data.** Adding the midpoint still conceals the second frequency. A [local information calculation](frequency_design.md) chooses $z=2/3$ as the unique way to maximize the weaker of the first two phase-averaged information values, even among mixtures. It also predicts complete blindness to a third frequency.

![Information at each possible training interval and errors of the resulting fits on fresh test lengths](../results/sweeps/frequency.png)

The [prospective simulation](frequency_replication.md) uses 128 independent draws, 786,432 training labels per design, short histories of 16 measurements and 64 fresh histories at each of 15 new lengths. The predictor knows the family, the scale, the half power and a frequency dictionary. It must infer the transition rate, frequency and two coefficients from sign-labelled data. It can decline to include any oscillation. None of these fits uses the evaluation labels.

The table gives mean **posterior MSE in millionths**, averaging the first 12 lengths, 64 through 228. Either chooses the flat response or one of two frequencies. The worse column is the larger of two mean estimates. All can select any of the three frequencies or the flat response. The flat-law column tests needless complexity. The remaining three lengths are reported separately.

| Extra training group | Either, law 1 | Either, law 2 | Mean | Worse | All, law 3 | All, flat law |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ends | 45.89 | 46.97 | 46.43 | 46.97 | 46.52 | 4.01 |
| Midpoint | 9.16 | 47.71 | 28.44 | 47.71 | **9.32** | 4.89 |
| One third | 19.46 | 17.19 | 18.33 | 19.46 | 46.82 | 4.32 |
| Two thirds | 8.10 | **8.31** | **8.20** | **8.31** | 47.78 | 5.32 |
| Golden | **8.09** | 14.43 | 11.26 | 14.43 | 29.21 | 5.49 |
| Spread | 17.03 | 13.57 | 15.30 | 17.03 | 14.20 | 5.69 |
| Upper spread | 12.90 | 11.53 | 12.21 | 12.90 | 10.47 | 5.95 |

All six planned comparisons for Either passed the 10% reduction, majority and Holm-adjusted sign test gates. Two thirds beat Midpoint in 124 of 128 draws, reducing mean error by 20.23 [18.39, 22.08] millionths. Against Spread it won 101, gaining 7.10 [4.81, 9.39]. Against Golden it won 89, gaining 3.06 [1.85, 4.27]. Against Upper spread it won 80 with adjusted $p=.00593$. These are marginal paired 95% intervals over systems. The model selected the actual frequency in 125 of 128 draws in law 1 and 124 in law 2 with Two thirds.

The stress case reverses the conclusion. Even when the selector had access to the third frequency, it chose that frequency **zero times** in law 3 at Two thirds. It made exactly the same choices as on the flat data, including 12 false selections. At Midpoint it chose frequency three 122 times, cutting error by 38.46 [35.26, 41.65] millionths. Midpoint, Golden, Spread and Upper spread passed the reversed comparison. Ends and One third each had more than 110 ties. Despite small sign probabilities among nonties, neither passed the effect and majority thresholds. On the flat control, fitting extra structure increased mean error in every design with an interior duration.

The absolute effect concerns posterior accuracy for a small, purpose-built ambiguity. The changes are tiny next to the irreducible sign loss. The controlled calculation does not select a universal training interval. In particular, in the [full periodic family](duration_spectrum.md) a finite set of spacings cannot give a uniform linear error guarantee at every finer interval. The [unequal-step calculation](unequal_durations.md) gives a corresponding criterion in which each time increment receives weight proportional to elapsed time.

[All 322,560 scores](../results/sweeps/frequency_replication/scores.csv) · [Optimizer outcomes](../results/sweeps/frequency_replication/fits.csv) · [Intervals](../results/sweeps/frequency_replication/intervals.csv) · [All selections](../results/sweeps/frequency_replication/choices.csv) · [12 planned contrasts](../results/sweeps/frequency_replication/comparisons.csv) · [Independent verifier](../scripts/frequency_verify.py)

## Predicting a new time with an ordinary flow

The [main transfer argument](flow_transfer.md) extends beyond the binary filter. Suppose a true flow and a learned state transition both take an initial state and an elapsed time. Train at duration one and at additional durations from a law $\nu$. How badly can they disagree at an unobserved time $t$? Assume full state observations, bounded distortion of the start distribution, Lipschitz bounds on the model and $s$ derivatives in mean square along the joined trajectory. These assumptions are substantive. In particular a single observed trajectory need not provide the coverage.

For exact flows with squared population training discrepancy at most $\epsilon$, the worst-case squared discrepancy at $0\le t\le2$ is, up to constants and a cap by the squared diameter,
$$
 t^2\epsilon+\sup_{j\ge1}\sin^2(\pi jt)\min\left(j^{-2s},
 \frac{\epsilon}{\int\sin^2(\pi jz)\,d\nu(z)}\right).
$$
Allow an infinite quotient for a zero denominator. The proof switches from the true evolution to the fitted evolution at different times. Agreement on the anchor makes the resulting curve almost periodic. Each frequency then has a training cost and a test cost. Neither physical trajectory has to repeat. The lower bounds already hold on smooth area-preserving flows on a two-dimensional torus. For an approximate neural update, a related upper bound includes the error of composing learned updates at the training and query durations. The latter is measurable with **no new true target**.

For a finite set of positive training masses, the exact times with a linear transfer guarantee are integer combinations of the measured durations. For example at durations one and an irrational $\alpha$, perfect population data determine the answer at one half, but arbitrarily small observed errors may be amplified there by an unbounded factor. Even exact composition cannot remove this possibility. A continuous spread of durations restores the uniform linear bound on a bounded horizon.

The [design trade-off](flow_design.md) distinguishes two goals. With two derivatives and two durations besides the anchor, the best worst-case state error over $[0,1]$ has order $\epsilon^{4/5}$. At the best velocity accuracy of order $\epsilon^{1/2}$ the state order degrades to $\epsilon^{3/4}$. Taking $m$ extra durations instead yields the optimal state order $\epsilon^{sm/(sm+1)}$. To keep a uniform linear guarantee as the precision improves requires order $\log(1/\epsilon)$ distinct additional durations. These are draft mathematical results for review. For prior work on semigroup regularization, generator estimation and aliasing, see [the literature comparison](flow_related.md).

## Noisy transitions and the choice of design

For a separate [statistical problem](flow_statistics.md), one coordinate travels at known unit speed around a circle. The other changes by an unknown periodic function evaluated at the two endpoints, plus a constant drift. For each training label observe the starting phase and the vertical displacement with additive Gaussian noise. All training durations are at least one. Queries are at or below one. Estimating velocity here is a periodic boxcar deconvolution problem.

For two derivatives, at most one additional duration besides the one-turn anchor gives optimal worst-case integrated state MSE of order $N^{-2/3}$, two give $(\log(eN)/N)^{4/5}$ and three give $N^{-4/5}$. Here $N$ is the additional label count. Designs can change as $N$ increases. Three suffice for the state rate of a continuous spread even though no fixed finite set suffices for the uniform **population** inequality above. Controlling the sum of the estimation variances and controlling the worst amplification of an arbitrary error are different objectives.

![Worst-case state and velocity errors relative to a uniform spread at different label budgets](../results/sweeps/flow_rates.png)

The [finite calculation](flow_rates.md) uses a fixed Fourier regression estimator and known zero drift, evaluating the expected error including start-position noise. At 49,152 labels the two-duration state design used 1.25 and 1.0625. It reached normalized worst-case state error .000336 versus .000417 under a fine uniform spread. For velocity, the one-duration schedule at $1+1/18$ gave .01374 versus .01650. Normalized state error is half the integrated displacement MSE. Normalized velocity error is velocity MSE divided by $4\pi^2$. Large budgets in the figure are exact formula evaluations only. They do not count as collected or simulated observations.

[480 population calculations](../results/sweeps/flow_rates/population.csv) · [13,047 evaluated cutoff choices](../results/sweeps/flow_rates/curves.csv) · [Minimizing cutoffs and adverse waves](../results/sweeps/flow_rates/optimal.csv)

### Testing the worst-case prediction against noisy training

In the [512-draw check](flow_replication.md) we actually generated 768, 6,144 and 49,152 noisy training positions per design. Each of 60 reported calibration cells uses its own maximizing wave for that estimator and objective. The ratio of measured to calculated error ranged from .9664 to 1.0227, with median .9997. All 60 calculated means lay inside the simultaneous intervals. The only miss among the marginal 95% intervals was at 768 labels for velocity on Quarters, measured .07526 [.07447, .07605] versus .07617 predicted. Its fourth wave is exactly invisible. The formula there consists of .0625 from the missing wave plus .013671875 from fitting observation noise. These intervals quantify Monte Carlo uncertainty for a specified regression rule.

The common Mixed test is more relevant to choosing an estimator. We sampled an independent combination of 16 waves for each draw. Every rule and design saw the same system, start positions and label noise at a given budget. The table reports normalized mean errors at 49,152 labels. Moment uses the theoretically selected cutoff for each objective. LS fits the same modes by least squares. Ridge fits all 16 modes with a penalty that knows the coefficient second moments.

| Additional durations | State, Moment × $10^6$ | State, LS | State, Ridge | Velocity, Moment × $10^3$ | Velocity, LS | Velocity, Ridge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 4,893 | 4,892 | 4,007 | 35.49 | 35.49 | 24.72 |
| 1.25, 1.50 and 1.75 | 507 | 500 | 347 | 14.14 | 14.11 | 8.98 |
| Golden | 392 | 347 | 210 | 10.90 | 9.78 | 6.91 |
| Uniform spread | 202 | 186 | 153 | 8.16 | 7.69 | 5.61 |
| One for states | 367 | 361 | 319 | 6.94 | 6.86 | 5.28 |
| One for velocity | 591 | 588 | 544 | 7.82 | 7.76 | 5.66 |
| Two for states | 221 | 211 | 177 | 8.58 | 8.27 | 5.47 |
| Two for velocity | 278 | 265 | 217 | 9.09 | 8.86 | 6.04 |
| Three for both | 231 | 216 | 179 | 7.97 | 7.66 | 5.61 |

All three state columns use the same $10^6$ multiplier and all three velocity columns use $10^3$. **Uniform spread had the lowest state error for all three estimators** in this common distribution. In the 32 planned Moment and Ridge comparisons against the spread, 22 passed the regression criterion, nine were inconclusive and just one passed as an improvement. For Moment the one-duration **state** schedule at $1+1/13$ improved velocity by 14.9%, with 361 wins, 151 losses, mean reduction .001214 [.000996, .001431], Holm-adjusted sign probability $1.00\times10^{-19}$. The same schedule increased state error by 81.6%. These observations illustrate the difference between a worst-case design and a preferred allocation under a given signal distribution.

[230,400 model outcomes including duplicate cutoffs](../results/sweeps/flow_replication/scores.csv) · [Mean intervals](../results/sweeps/flow_replication/intervals.csv) · [All calibration checks](../results/sweeps/flow_replication/calibration.csv) · [All 32 comparisons](../results/sweeps/flow_replication/comparisons.csv)

## Learning from two identical training worlds

We trained [22 models](orbit_replication.md) on fully observed transitions from fresh uniform start states. Each transition is an independent problem. A neural sequence model processes eight such problems causally. The last four sublayers under comparison are SwiGLU, GRU, exponential relaxation with a learned state-dependent rate, and CfC. We also tested pointwise networks, three invertible changes of coordinates with several possible equations in the new variables, and a family of numerical solvers. The two [pilots](orbit_pilot.md) use seed 43991 throughout.

In one pair of systems a hidden coordinate travels at unit speed. A change of coordinates involves a wave that completes two oscillations per unit of travel. Reversing its sign changes what happens on a short interval. Training covers one and one and a half units, so this wave always cancels. The other waves give nonzero targets. All 22 methods produced **byte-identical fitted weights and predictions** across the two worlds. Each had 131,072 training transitions in each world.

Write $a,b$ for the two targets, and $u,v$ for predictions made at the same start and duration. With $\mathbb E$ also averaging over the two output components,
$$
 \tfrac12\mathbb E[(u-a)^2+(v-b)^2]
 =\mathbb E[((u+v-a-b)/2)^2]+\mathbb E[((u-v-a+b)/2)^2].
$$
When the predictions agree, the second term depends only on the data. Its square root was .015454 on 1,024 short pilot queries. The best pooled RMSE was .015477 with a fixed unit-period law. The best learned integration model reached .015821. The four Transformer variants ranged from .02867 to .02935. Across the two worlds, spending more compute cannot close the first .015454 of RMSE without information that distinguishes them. The quantity bounds a balanced pair evaluated on these queries. It does not limit performance when more informative durations are supplied.

[First 48 fits](../results/sweeps/orbit_pilot/report/trials.csv) · [40 additional fits](../results/sweeps/orbit_integrators/report/trials.csv) · [Paired scores](../results/sweeps/orbit_pilot_scores/scores.csv) · [Paired integration controls](../results/sweeps/orbit_integrators_scores/scores.csv)

## A wrong answer at a time of perfect cancellation

![A narrow but large spurious displacement at the query time, and its dependence on step count](../results/sweeps/solver_rates.png)

The preceding ambiguity is in the data. There is a second way for a model to go wrong even with **complete information about every fitted coefficient**. Let a horizontal drift carry a point through a periodic vertical velocity. Its vertical displacement is $P(x+t)-P(x)$. Fit the unknown periodic function by population least squares through $K$ midpoint steps. Half the labels come from $t=1$, half from a uniform spread on $[1,1+a]$. Any $a>0$ suffices to identify every frequency if the motion is integrated exactly.

For a wave with $j=4K/3$ cycles per unit, at $t=.75$ each numerical step crosses one full cycle. The true motion in the vertical direction cancels exactly. Every midpoint evaluates the velocity at the **same phase**. With $a=.25$ the training intervals miss this numerical resonance. The best fitting velocity amplitude is about $-.201$ times the true one. It even has the wrong sign.

| Steps per prediction | Squared error at .75 with training up to 1.25 | Mean squared error on $(0,1)$ | Squared error at .75 with training up to 2 | Squared error at .75 with two checks and training up to 1.25 |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 3.524e−3 | 2.511e−4 | 3.043e−7 | 9.906e−10 |
| 48 | 2.191e−4 | 3.544e−6 | 1.224e−9 | 1.145e−12 |
| 192 | 1.369e−5 | 5.395e−8 | 4.816e−12 | 5.678e−16 |
| 768 | 8.557e−7 | 8.375e−10 | 1.884e−14 | 1.738e−19 |
| 3,072 | 5.348e−8 | 1.306e−11 | 7.364e−17 | 4.509e−23 |

Each row uses a **different** signal in the same smoothness ball, normalized so the mean square of $P$ is $j^{-4}$. The [derivation](solver_transfer.md) predicts that with the shorter spread the worst squared error over query times decays like $K^{-2}$ even though the worst average over time decays like $K^{-3}$. Widening the spread to a full unit changes both powers to four, with an additional squared logarithm in the worst query. The log factor comes from another wave and may be too small to see at these budgets. The last column uses only model evaluations to check composition with .5 and .75. These two checks differ from the maximum over all times in the rate guarantee.

At 96 steps the narrow-spread fit has training error $2.33\times10^{-11}$ and query error $5.48\times10^{-5}$ on this wave. Accurate deployment of the fitted velocity removes the peak because a full wave always cancels at .75, but leaves the sign error in the velocity. Averaging along the known drift **during fitting and deployment** recovers the exact field here.

The correction can hurt. On all 4,464 combinations of $K\le192$, $1\le j\le3K$ and four spreads, the two checks reduced the time-averaged squared error in 2,868 cases and increased it in 1,596, counting changes below $10^{-18}$ as ties. For $K=12,j=3,a=.75$ the amplitude went from .815 to .139 and average error rose from .000623 to .01810. The velocity error increased in 2,532 cases. These are counts on a chosen deterministic grid, with no probability model over signals. They do not justify selecting these two checks for unknown physical systems.

[Calculation plan](solver_rates.md) · [All 23,220 rows](../results/sweeps/solver_rates/scores.csv) · [Maxima on the tested waves](../results/sweeps/solver_rates/maxima.csv) · [Numerical and model precedents](solver_related.md)

## When the same equations learn different motion

![Short gains and gains after subtracting the change on the training distribution](../results/sweeps/orbit_comparisons.png)

The [replication](orbit_replication.md) crossed 24 fresh draws, four laws, four training schedules and all 22 models. All 8,448 fits completed on their first attempt. Of those, 7,338 beat half the ID error of constant unit motion. The other 1,110 remain in the tables. We recovered every one of the 346,030,080 prediction entries exactly, including two required zero channels.

In each schedule, half the examples last one unit. The other half last 1.5 (Half), 1.25 (Quarter), equal counts at 1.25 and 1.0625 (Pair), or a spread between one and two (Spread). All test durations for Short are below one. Twins averages the squared errors in the two worlds **before** taking a root within each draw. The other two laws change horizontal speed with vertical position. One has a single attracting circle in transformed coordinates (Moving), the other has two (Two).

| Method | Twins, Half | Twins, Quarter | Twins, Pair | Twins, Spread | Moving, Spread | Two, Spread | CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | 34.71 | 37.88 | 37.81 | 28.60 | 31.78 | 33.22 | .140 |
| GRU | 34.59 | 37.73 | 37.35 | 29.14 | 32.00 | 34.01 | .193 |
| Liquid | 34.53 | 37.81 | 37.73 | 28.53† | 31.66 | 33.94 | .281 |
| CfC | 34.40 | 37.76 | 37.36 | 28.72† | 31.83 | 34.06 | .285 |
| Point MLP | 35.26 | 35.79 | 34.67 | 31.86† | 33.65 | 36.75 | .029 |
| With composition loss | 23.12 | 22.99† | 26.00† | 22.33† | 34.20 | 35.59 | .029 |
| Neural field | 21.44 | 14.01 | 14.78† | 20.71† | 21.67 | 24.82 | .188 |
| Fixed unit period | **18.01** | **.172** | .216 | .201 | 64.83† | 51.83† | .082 |
| One-circle equation | 19.53 | 2.36 | .215 | .200 | **.013** | 34.65† | .166 |
| Learned coordinates | 19.29 | 2.05 | .217 | .200 | 2.44 | **1.95** | .235 |
| Physical coordinates | 21.17 | 12.47 | 12.43 | 20.58† | 19.44 | 23.60 | .848 |
| Physical Fourier | 22.51 | 11.23 | 10.99 | 19.86† | 18.11 | 21.83 | .142 |
| With averaging | 20.88 | 8.28 | 6.35 | 5.96 | 8.15 | 11.38 | .194 |

Entries are mean Short RMSE times 1,000 on selected schedules. A dagger marks at least one ID miss. The last four rows each use four midpoint steps. The last column gives median single-thread latency for one row of eight transitions over the 384 fits per model. In this experiment each transition starts from an independently drawn point. History can distract a recurrent model. It cannot improve the Bayes risk once the motion is known.

**A change of measurement.** The 528 pairs of Half fits agreed exactly on data for training and ID, fitted weights and Short predictions. Across 24 draws the [shared prediction floor](../results/sweeps/orbit_replication_scores/scores.csv) ranged from .015248 to .020522 with mean .017982. A unit-period fit reached .018006. Changing the second measurement from 1.5 to 1.25 at the same number of labels reduced its error by more than a factor of 100. That same change left the four Transformers with slightly higher means. Quarter beat Half on 13 of 22 models, Pair on 12 and Spread on 11 under the joint rule. Spread beat Pair only on SwiGLU and GRU. The more specific one-circle equation was excellent on the matching law. On Two, its ID error ruled it out on every schedule as a fully qualified comparator.

**A change of solver.** The 42-parameter models can represent exactly the same instantaneous velocities. Both learn an invertible transformation of position. One integrates in the transformed coordinates. The other uses the derivative of the inverse at every stage to integrate directly in physical space. The latter has higher cost in this implementation. Learned coordinates won 10 of 12 Short comparisons, including all eight moving cases. In five comparisons the gain on Short also exceeded the gain on ID by the required amount. On Two with Spread, for example, the Short gain was .02165 with a marginal 95% paired interval of [.01952, .02378]. The ID gain was larger by .00508.

The second pair represents a general physical velocity with 162 Fourier coefficients. It can use a point evaluation at each stage or average analytically along the known unit drift. Averaging won on Short in 10 of 12 comparisons. **All ten also passed after subtracting the ID gain.** In both pairs Twins on Half fell short of the relative threshold. Twins on Spread failed full qualification. Liquid over either GRU or SwiGLU, and CfC over GRU, each passed zero times in 12. Adding a composition loss to the point network passed three times. These data favor an inductive bias tied to how the state moves. The synthetic laws were themselves built using invertible coordinates, so an independent family is a critical control.

We applied one Holm correction to 926 paired sign tests. Among 408 model comparisons, 320 had every draw qualified, 226 passed on Short and 161 passed the stricter two-part decision. Of 110 design comparisons, 68 were fully qualified and 47 passed. These counts describe multiple views of the same 24 draws.

[All trials](../results/sweeps/orbit_replication/report/trials.csv) · [Panel errors](../results/sweeps/orbit_replication/panels.csv) · [Paired differences](../results/sweeps/orbit_replication/contrast_seeds.csv) · [Tests](../results/sweeps/orbit_replication/contrasts.csv)

## A shorter prediction from an observed forward step

For a short duration $t$, estimate the state one unit in the past from the measured unit transitions. Ask the frozen forward model to advance it by $1+t$. On Spread this puts the forward duration inside the training range. The [population guarantee](orbit_bridge.md) requires invertibility, control of the distribution shift and a regular forward predictor. In the other schedules the forward query generally still has an unseen duration.

We compared eight ways to use each fitted model on 512 fresh queries per draw. Results below are mean Short RMSE times 1,000 on Spread. The first-position prediction can differ from the average over an eight-token input above. “Exact past” uses an unavailable true inverse as a diagnostic. “Corrected” subtracts the model's own one-unit displacement to enforce identity at zero time.

| Model | Law | Direct | Reverse first | Corrected | Reverse last | Exact past |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | Moving | 31.93 | 12.02 | 12.83 | 20.54 | 12.04 |
| Liquid | Moving | 31.73 | 14.47 | 15.79 | 25.84 | 14.49 |
| Point MLP | Moving | 33.82 | 41.91 | 39.15 | 51.07 | 42.01 |
| Learned coordinates | Moving | 2.48 | 3.01 | 2.93 | 3.93 | 2.98 |
| Averaged Fourier | Moving | 8.22 | 12.45 | 13.47 | 15.24 | 12.48 |
| SwiGLU | Two | 33.33 | 22.35 | 21.36 | 37.68 | 22.72 |
| Liquid | Two | 33.92 | 27.90 | 26.15 | 45.44 | 28.33 |
| Point MLP | Two | 36.65 | 52.36 | 40.85 | 69.04 | 52.68 |
| Learned coordinates | Two | 1.96 | 3.71 | 2.91 | 4.42 | 3.24 |
| Averaged Fourier | Two | 11.40 | 20.21 | 22.26 | 24.66 | 20.55 |

On Spread the reverse-first gain passed for all four Transformers on Moving, SwiGLU alone on Two, and SwiGLU and GRU on Twins. The method hurt all four on each of the three discrete schedules on Moving and Two. Across all models the 264 reverse-first comparisons gave 12 gains, 142 losses and 110 undecided. The corrected method had those same counts with some different outcomes. Including comparisons against subtraction, reverse last and nearest neighbor, there were 69 gains and 288 losses in the [726-test family](orbit_bridge_replication.md). Correcting the origin can still help near zero. On Two the shortest eighth of durations gave velocity-scaled SwiGLU errors .252 direct, .535 reverse first and .184 corrected.

The reverse fit stores 65,536 examples (2 MiB plus index) and uses local affine regression on 16 neighbors. Its RMSE was .000104 on Moving and .000299 on Two. Median construction took about 11 ms and lookup for 512 queries about 1.8 ms. With the **other** 65,536 labeled examples also available at prediction time, a local fit in two positions and duration replaced the forward network. Short RMSE reached .00645 and .01319, respectively, beating the four Transformer means. This used 2.5 MiB more storage plus the extra index and about 4.3 ms for both lookup stages together. The comparison benefits from dense coverage of a low-dimensional periodic domain. It offers no guarantee at high dimension or under partial observation.

[All scores](../results/sweeps/orbit_replication_bridge/scores.csv) · [System costs](../results/sweeps/orbit_replication_bridge/systems.csv) · [Paired tests](../results/sweeps/orbit_replication_bridge/comparisons.csv) · [Differences by draw](../results/sweeps/orbit_replication_bridge/paired.csv)

## Changing the solver before and after training

![Comparing training with changing the solver at evaluation for the same weights](../results/sweeps/orbit_swap.png)

We used the [frozen fits](orbit_followup.md) in binary64 at 128 new positions per draw. Here are three different questions about the same 42-parameter model. The numbers refer to Two with Spread.

1. **Can we repair the map after training?** After fitting by four physical midpoint steps, changing only deployment to the learned coordinates gave .02402 Short RMSE, a little higher than the .02342 original. This change cleared the improvement rule in zero of the 12 panels and worsened four.
2. **Does the learned velocity itself change?** Replacing both integrators by high-accuracy DOP853 produced .00192 for training in learned coordinates and .02402 for physical training. The paired gain was .02209 with a marginal interval [.01980, .02439]. Instantaneous velocity RMSE fell from .22136 to .02081. For this pair the common high-accuracy solver retained a Short gain in all 11 fully qualified panels.
3. **Does deployment still matter given a better velocity?** Holding the fit trained in learned coordinates fixed and switching back to physical integration raised the error from .00189 to .04530. Retaining the learned integration rule on this fit passed in all 12 panels. The rule used for fitting can shape which velocity the optimizer selects. A compatible deployment rule can still be necessary to use it.

The analogous check on 162-parameter physical Fourier fields found that training with averaging helped in ten panels after switching both solvers to high accuracy. Switching to averaging on an ordinary fit won zero times and hurt five times. On a fit trained with averaging, keeping it at deployment won all 12. These effects are conditional on fitting with these objectives, parameterizations and budgets.

The following table uses the same starts and total elapsed times between seven and nine units. Each prediction in a subdivided path starts from the previous prediction. Every model uses the first-position map with memory reset. The entries are mean terminal RMSE, with no clipping or reduction of errors modulo a period.

| Fit on Spread | Moving, 1 call | Moving, 4 | Moving, 64 | Two, 1 call | Two, 4 | Two, 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | .285 | .0574 | .189 | .334 | .107 | .188 |
| GRU | .255 | .0641 | .174 | .290 | .110 | .190 |
| Liquid | .261 | .0605 | .179 | .301 | .109 | .172 |
| CfC | .260 | .0613 | .179 | .303 | .105 | .194 |
| Physical midpoint | .641 | .127 | .0811 | .747 | .187 | .118 |
| Learned coordinates | .0718 | .00499 | .00497 | .0505 | .00704 | .00700 |
| Fourier midpoint | .629 | .112 | .0773 | .758 | .154 | .113 |
| With averaging | .174 | .0626 | .0591 | .190 | .102 | .127 |

For all four Transformers, four calls place the individual durations much closer to training. Subdivision to 64 makes the predictions worse in these examples. The 64-way test retained the gain from learned coordinates in all 11 qualified comparisons. The averaged Fourier model passed twice in 12, both times on Twins. For Liquid over GRU or SwiGLU and CfC over GRU, no comparison cleared the rule for either direction among 180 tests of velocities, reset rollouts and predictive windows of up to eight tokens. Of these, 165 were fully qualified. This gives no strong recurrent ranking on this task.

There were 255 gains, 22 losses and 371 undecided cases across 648 paired tests with a separate Holm correction, including 92 with incomplete qualification. The largest discrepancy in 176 tighter physical-coordinate solver checks was $3.78\times10^{-9}$ or less. The largest difference between extrapolated velocity estimates was below $9.74\times10^{-5}$, and deviations from an available instantaneous field below $2.69\times10^{-7}$. A separate NumPy check covered all 10,223,616 feedback paths. The 513,403,904 entries replayed in this diagnostic include inputs and truth as well as predictions. All of these results reuse the original 8,448 fits.

[Design](orbit_intervention.md) · [Per-model diagnostics](../results/sweeps/orbit_replication_intervention/scores.csv) · [23,040 interventions](../results/sweeps/orbit_replication_intervention/solvers.csv) · [Paired tests](../results/sweeps/orbit_replication_intervention/comparisons.csv) · [By draw](../results/sweeps/orbit_replication_intervention/paired.csv)

## A test in physical coordinates

For a separate test, define four velocities **directly in the original coordinate system**. A shear with a uniform horizontal speed supplies an exactly solvable control. A field of incompressible cells and a compressible coupled equation use only low Fourier modes. Localized vortices include frequencies that exceed the physical models' bandwidths. Each law has two versions, one with unit horizontal drift and the other with a random additional velocity in both coordinates. Training is on Spread. A stronger reference fits the best constant velocity to all the training transitions.

The [first pilot](torus_pilot.md) compared 30 models on the eight problems for seed 45991. The [second pilot](filon_pilot.md) added 16 configurations and repeated one from the first pilot. The eight repeats reproduced inputs, targets, fitted weights, training losses, gradient norms and predictions exactly. The independent simulator agreed on 64 saved transitions per split per problem to within $2.35\times10^{-8}$. Among 376 fits, 363 passed ID and 373 beat fitted constant velocity on ID. The mean errors below use all eight problems and count only the original fit for each model. The two timing columns give medians.

| Method | Mean Short RMSE × 1,000 | Training seconds | Eight transitions, ms |
| --- | ---: | ---: | ---: |
| SwiGLU | 16.315 | 1.29 | .141 |
| Liquid | 16.241 | 1.60 | .329 |
| Learned coordinates | 7.789 | .91 | .238 |
| Flexible coordinates | 4.903 | .99 | .239 |
| Three line substitutions in one step | 3.323 | .66 | .087 |
| Mean 4 | 2.577 | 1.32 | .199 |
| RK4 with four steps | 3.952 | 1.59 | .294 |
| Residual with two steps | 5.283 | 1.76 | .266 |
| Four substitutions at zero reference, two steps | 11.834 | 2.31 | .345 |
| Four substitutions at learned mean, two steps | 2.587 | 3.11 | .345 |
| Ordinary midpoint with eight steps | 2.238 | 1.65 | .274 |
| Average 8 | 1.093 | 2.05 | .382 |
| Mean 8 | .946 | 2.80 | .393 |

Average integrates the physical Fourier velocity along the known horizontal drift before correcting at a midpoint. Mean changes the reference to the learned constant part of the velocity. The more elaborate methods integrate the variation along this line by polynomial interpolation with oscillatory weights or integrate the residual of the predicted trajectory. Both have higher asymptotic order at fixed smooth frequencies. In this development panel the simpler Mean 8 gave lower mean error than either. The [replication protocol](torus_replication.md) retains every method on 24 fresh draws. One draw per law cannot tell us if this ordering will repeat.

[First pilot](../results/sweeps/torus_pilot_scores/scores.csv) · [Second pilot](../results/sweeps/filon_pilot_scores/scores.csv) · [Reference checks and constant fits](../results/sweeps/torus_pilot_scores/systems.csv)

## Learning physical motion from longer observations

The [independent physical study](torus_replication.md) compares 46 methods on four laws with two mean velocities and 24 new draws. Draws are paired across conditions. All 8,832 fits completed their first attempt with 131,072 training transitions. Every one of the 361,758,720 scalar predictions matched exactly after reloading the weights. The largest difference from an independent tighter solve on the verification subset was $4.75\times10^{-8}$. Of these models 8,531 passed the original ID criterion, and 8,486 also beat a constant velocity fitted on the training transitions. This second check removes fits that merely find the drift.

**Averaging helped on all eight systems.** Use exactly the same Fourier parameterization with 162 trainable numbers. For the baseline use ordinary explicit midpoint steps during training and evaluation. For Mean 4 integrate each wave analytically along the line given by the learned constant part of the velocity and estimate the residual at a corrected midpoint. Both take four substeps. They fit their coefficients separately. The average Short RMSE over eight conditions fell from .007005 to .002549. Mean 4 had the lower Short error on 191 of the 192 paired comparisons. The sole reversal was on Vortices with unit drift. All eight conditions passed the [joint rule](torus_replication.md#ninety-pairs-in-each-condition). The gain was also larger than on ID in seven conditions, with oblique Shear the exception.

![Paired differences between four-step methods](../results/sweeps/torus_comparisons.png)

On oblique Cells, for example, the Short improvement over ordinary midpoint was .005089, with marginal paired 95% interval [.004757, .005420]. Subtracting the ID gain leaves .002822. Against Average 4, which already integrates oscillations around the reference $(1,0)$, Mean 4 improved Short by .000770 there. Across the four laws, changing from the known horizontal reference to the learned drift helped significantly on all four oblique cases and none of the four unit cases. **None** of these eight comparisons against Average 4 established an incremental gain over the gain on ID. Most of the broader effect thus comes from how the waves are integrated. Causal attribution to the learned coefficients needs a separate intervention.

The table reports means across all 192 fits per method, retaining the disqualified draws. Error columns are physical RMSE multiplied by 1,000. Tiny uses duration $1/128$ and Long uses durations between two and three. Costs are medians on the shared CPU during these experiments. Inference uses one row of eight transitions. Comparing step counts alone omits trigonometric operations, moment generation and the backward pass.

| Method | Parameters | Qualified | ID | Short | Tiny | Long | Train s | Infer ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | 21,698 | 192 | 5.034 | 16.985 | .861 | 22.167 | 1.305 | .140 |
| GRU | 21,730 | 192 | 5.880 | 17.165 | .858 | 22.969 | 1.627 | .192 |
| Liquid | 21,650 | 192 | 5.948 | 17.191 | .870 | 23.062 | 1.728 | .280 |
| CfC | 21,698 | 192 | 5.877 | 17.242 | .861 | 22.963 | 1.724 | .286 |
| Neural field | 4,610 | 192 | 10.173 | 11.002 | .529 | 29.798 | 1.124 | .189 |
| Learned coordinates 4 | 42 | 192 | 7.467 | 8.068 | .359 | 9.644 | .876 | .236 |
| Physical coordinates 4 | 42 | 191 | 13.076 | 12.401 | .563 | 39.062 | 2.588 | .849 |
| Flexible learned 4 | 74 | 192 | 4.556 | 5.122 | .279 | 23.419 | .950 | .240 |
| Flexible physical 4 | 74 | 192 | 6.560 | 7.752 | .444 | 39.466 | 2.749 | .870 |
| Midpoint 4 | 162 | 192 | 5.407 | 7.005 | .425 | 41.220 | .832 | .142 |
| Average 4 | 162 | 192 | 3.790 | 3.259 | .218 | 15.615 | 1.016 | .194 |
| Mean 4 | 162 | 192 | 3.007 | 2.549 | .165 | 10.218 | 1.417 | .197 |
| RK4 with four steps | 162 | 192 | 3.809 | 4.072 | .317 | 21.752 | 1.612 | .297 |
| Residual 2 | 162 | 192 | 5.501 | 5.191 | .294 | 24.781 | 1.728 | .267 |
| Four substitutions at learned mean, two steps | 162 | 192 | 2.930 | 2.580 | .134 | 10.508 | 2.956 | .337 |
| Midpoint 8 | 162 | 192 | 1.878 | 2.349 | .168 | 21.102 | 1.556 | .277 |
| Average 8 | 162 | 192 | 1.195 | 1.179 | .092 | 7.405 | 1.930 | .385 |
| Mean 8 | 162 | 192 | 1.026 | .996 | .072 | 5.732 | 2.713 | .393 |

Of 720 model comparisons, 677 qualified in all draws, 411 supported the candidate, 43 the control and 266 neither direction under the full decision rule. In 243 of these the Short difference exceeded the gain on ID by the required amount in the same direction. Holm adjustment included all 1,440 tests. Repeated comparisons with the same control do not provide independent replications.

Mean 4 beat all four Transformers on all eight systems. Its periodic velocity representation, known reference, semigroup structure of the continuous target and dedicated integrator give it strong prior knowledge. Only the matched comparisons isolate a numerical change. None of Liquid versus GRU, Liquid versus SwiGLU or CfC versus GRU established a Short difference in either direction on any of the eight systems. All these models passed both ID checks. The 42-parameter learned coordinates won against their physical versions at four steps on three conditions. The 74-parameter pair gave five wins. The coordinate effect is less uniform than on the earlier systems generated in the same coordinates.

[All 46 models and errors](../results/sweeps/torus_replication_scores/scores.csv) · [Independent checks and drift estimates](../results/sweeps/torus_replication_scores/systems.csv) · [Paired effects](../results/sweeps/torus_replication/contrasts.csv) · [Every paired draw](../results/sweeps/torus_replication/contrast_seeds.csv) · [Resource measurements](../results/sweeps/torus_replication/report/trials.csv)

## One scalar from a measured rotation

A moving sensor observes angular velocity. At the start give a model a unit vector pointing toward a fixed point at infinity. Predict just its first body-coordinate component at the end, using a single label derived from optical motion capture. Fit on 390 slow windows of 0.896 seconds, all from trials 01–03 of the [BROAD dataset](https://doi.org/10.3390/data6070072) by Laidig, Caruso, Cereatti and Seel. Each model sees the same labels repeatedly. The primary transfer test uses 2,007 fast windows of 0.224 seconds from trials 06–09. Trials 04–05 provide slow motion with breaks. See [attribution, preprocessing and prior work](broad_design.md), [20 models](broad_pilot.md), [locked design](broad_evaluation.md), [independent controls](broad_reference.md), [trial summaries](../results/sweeps/broad_evaluation/summaries.csv) and [paired changes](../results/sweeps/broad_evaluation/comparisons.csv).

| Endpoint RMSE | Slow standard | Slow short | **Fast short** | Fast standard | Fast longer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hold initial value | .4239 | .1263 | .4287 | .5180 | .6203 |
| SwiGLU | .2085 | .3094 | .4804 | .5907 | .6675 |
| GRU | .1932 | .2952 | .4653 | .5679 | .6708 |
| Liquid | .2132 | .3051 | .4786 | .5833 | .6655 |
| CfC | .2143 | .3047 | .4817 | .5907 | .6764 |
| Axis with learned phase and rate | .1868 | .3150 | .4685 | .5653 | .6565 |
| Axis with both fixed by the input | .1852 | .3153 | .4687 | .5612 | .6543 |
| First-order Euler | .0247 | .0073 | .1952 | 2.2318 | 8,291.89 |
| Rigid from zero, AdamW | .1117 | .0275 | .1335 | .1847 | .2937 |
| Rigid from identity, AdamW | .0051 | .0024 | .0232 | .0238 | .0394 |
| Rigid plus phase and rate | .0051 | .0024 | .0231 | .0236 | .0386 |
| Rigid plus learned adjacent correction | .0051 | .0024 | .0228 | .0212 | .0284 |
| Rigid from zero, least squares | .0051 | .0024 | .0231 | .0238 | .0403 |
| One rotation from the whole mean | .0588 | .0036 | .0589 | .3636 | .4515 |
| Reverse order | .1191 | .0058 | .1036 | .3894 | .5983 |
| Direct ordered product | .0052 | .0024 | .0230 | .0238 | .0401 |
| Direct product plus fixed correction | .0051 | .0024 | .0226 | .0212 | .0288 |
| Higher rate, extra measurements | .0051 | .0024 | .0221 | .0201 | .0201 |

![Error by recording and effects of temporal resolution](../results/sweeps/broad_comparisons.png)

**The delayed scalar supplied enough information to fit an accurate physical model.** Least squares from either zero or identity reached training RMSE .005496 in 9 or 10 evaluations. The Jacobian of the 390 observations with respect to 12 parameters had condition number 12.26 at both solutions. Their fast Short RMSE was .02305. The known geometry, axes and time units are strong priors. Even before training, directly integrating the observed angular velocity obtained .02298, and the calibration lost ground on three of four fast recordings. Optimizer and initialization matter. The less accurate AdamW fit from zero used the same update count and training order as the other learned models. The unstable first-order approximation passed every ID check before its very large long-window error.

The 480 learned fits all beat persistence on slow Standard and 450 met the stricter ID criterion. Liquid met it in 23 of 24 seeds. GRU and SwiGLU each did so in all 24. Liquid's Short fast RMSE was .47860 ± .02389 optimizer SD, versus .46533 ± .03007 for GRU. Liquid lost on each recording by .00662 to .02108 on average, and its loss persisted whichever single recording we removed. Against SwiGLU the mean gain was .00185. Axis gained .01013 over Liquid but lost .00315 to GRU. Removing its state-dependent phase and rate changed the mean by only .00023, splitting the four records evenly. The equation-informed Both model gained .000013 over Rigid, with two favorable recordings. All four fast records used one device. These are descriptive comparisons. Additional training seeds give no additional sensors or motion trials.

**Order within a measurement matters.** On the same 485 fast Standard windows, replacing sixteen gyro means with four raised error from .02375 to .1161. Repeating the sixteen four times at quarter duration left direct integration unchanged to numerical precision, whereas 64 distinct averages reached .0201. Adding $1/12$ of the cross product of each rotation increment with its predecessor helped direct integration on all four Standard recordings and three of four Short ones. On Short the reduction was .00038, or .00023 to .00047 on omission of one fast recording. On Longer, 106 windows of 3.584 s, the reduction was .01137. When jointly fitting that coefficient and calibration from slow endpoint labels we got .08452 by least squares and .08865 ± .00163 across AdamW fits. This agrees in scale with the [local expansion](broad_pilot.md). The correction changes if one repeats an input. A trained coefficient is specific to a measurement scheme.

The vector RMSE on fast Short was .04218 for direct integration, .04162 with the fixed correction and .04085 with the extra measurements. The unobserved coordinates did not enter training. [Shikder et al., Supplement S10](https://arxiv.org/pdf/2611.17162#page=19) already studied ordered gyroscope products, learned calibration and length generalization on BROAD. We isolate transfer from one scalar to a shorter and faster movement. No comparison to their reported errors or to whole-record fusion is intended. The [storage question](rotation_order.md) follows from the gap between finer observations and repetition.

## Changing the physical solver after fitting

We reloaded all 8,832 fits from the [physical experiment](#learning-physical-motion-from-longer-observations), with no further updates, and made 92,928 solver substitutions. Two workers repeated [the entire intervention](torus_intervention.md) and matched 560,491,008 saved numbers, including inputs, references and checks. Every weights file matched the original digest. New query points and durations explain the small changes from the original table. All averages include every draw. The following is a secondary diagnosis, with [each fit](../results/sweeps/torus_replication_intervention/scores.csv), [each change](../results/sweeps/torus_replication_intervention/solvers.csv), [summary by law](../results/sweeps/torus_replication_intervention/means.csv) and [paired differences](../results/sweeps/torus_replication_intervention/deployment.csv) available.

![The fitted velocity and solver affect the short forecast separately](../results/sweeps/torus_deployment.png)

**The main effect survives a common solver.** On 192 paired fits, using adaptive DOP853 to integrate both learned velocities produced mean Short RMSE .002715 for Mean 4 and .007572 for ordinary midpoint with four steps. Mean 4 won 191 times and had smaller initial velocity error on 191. Simply deploying Mean 4 on the weights fitted with ordinary midpoint raised Short RMSE from .007055 to .007641, improving **zero of 192**. Adaptive integration improved zero of those same fits on Short. On Long it lowered mean error from .04129 to .01103. The precaution against assuming that a more accurate solver always improves predictions matters at particular times.

Why would that happen? Write $a$ for the error integrating the fitted field accurately and $d$ for the numerical model's difference from that solution, both signed. Average squared entries across all examples, coordinates and draws. The total is $E[a^2]+E[d^2]+2E[ad]$. This averaging differs from squaring the mean of per-draw RMSEs.

| Short query, MSE × 1,000,000 | Field | Solver | Cross term | Total | Negative cross term |
| --- | ---: | ---: | ---: | ---: | ---: |
| Midpoint 4 | 65.722 | 1.264 | −10.033 | 56.953 | 192/192 |
| Fixed reference 4 | 17.456 | 1.463 | −4.964 | 13.954 | 169/192 |
| Mean 4 | 11.617 | .624 | −1.832 | 10.408 | 162/192 |
| Midpoint 8 | 7.553 | .255 | −1.805 | 6.003 | 192/192 |
| Mean 8 | 1.663 | .044 | −.252 | 1.455 | 165/192 |

The ordinary midpoint solver partly cancels field error here. On the distribution of training durations between one and two, its four-step version has corresponding entries 95.429, 100.793 and −154.296, leaving 41.925. The location of a training minimum may depend strongly on the numerical method. This decomposition alone does not establish how it was reached. Tighter integration of a subset changed the fitted-field reference by at most $6.10\times10^{-10}$. Independent checks of the original physical reference differed by at most $3.55\times10^{-11}$. The right derivative differed from the available exact fitted velocity by at most $2.74\times10^{-6}$.

For total durations between seven and nine, integrating in one shot with Mean 8 gave .06315 RMSE. Splitting into 4, 16 and 64 intervals gave .00849, .00541 and .00597. A small uptick at the last refinement is consistent with the cancellation observed elsewhere. In the same test with 64 intervals, Mean 4 gave .01516 and ordinary midpoint 4 gave .02858, while four steps of RK4 gave .00918 despite its weaker Short prediction. Retaining eight recent state and duration pairs gave .10248 for GRU and .10891 for Liquid, versus .10883 and .12475 respectively with each prediction from the current state alone. Even perfect composition would be insufficient. Joint had a Short composition defect below $3\times 10^{-16}$ and .35926 error regardless of partition, with only 79 of its 192 fits qualified.

## Calibrating motion after compression

What must a model remember if the measurement scale, alignment and offset arrive **after** it has read a motion block? Holding the entire record works and can be expensive. If calibration is fixed beforehand, one rotation matrix suffices. Delaying the choice changes the problem even if the model must report just one scalar.

* For bounded arbitrary motion, [a worst-case argument](rotation_memory.md) gives order $(L/\log L)^6$ real coordinates for unknown linear calibration and $(L/\log L)^9$ with an unknown offset, where $L=\log(1/\epsilon)$. Encoders are continuous. With unrestricted bit codes the costs have an additional factor $L$. This is a proposed theoretical result. The constants do not justify any particular forecast about common sampling rates.
* On a short block of length $h$, [the exact order calculation](rotation_order.md) gives six or nine coordinates for $O(h^3)$ error respectively. The required dimensions for $O(h^7)$ are 137 and 577. We checked a family of strictly forward records at 36,037 perturbation sites and verified polynomial Lie ranks through degree six with [exact modular arithmetic](../results/sweeps/rotation_order/dimensions.csv).
* For a [smooth path with bounded derivatives](smooth_rotation.md), the affine case needs just $3r$ real numbers for local error $O(h^{2r+1})$. Thus six and nine can reach fifth and seventh order. This argument concerns exact moments and sufficiently accurate integration. No assumption of smoothness can be inferred from optical benchmark scores alone.

### Testing how to spend nine numbers

The [first experiment](broad_storage.md) on fast BROAD movements used blocks of 64 intervals and four blocks per window. Use all raw gyro samples while encoding, then give the decoder one of 16 changed calibration matrices. For each query the target is the exact high-rate product for that matrix. Six numbers for the mean and oriented area beat two ordered means on all 16 queries, .06482 versus .07357 vector RMSE. With an added offset and a nine-number budget, the area and time moment model **lost on every query** to three means, .07859 versus .03887. At eight intervals per block the ordering reversed, .0000714 versus .000694. The analytical order passed on [the scaled rough paths](../results/sweeps/broad_storage/scaling.csv). Finite block length and smoothness both matter. See the [original summary](../results/sweeps/broad_storage/summary.csv).

For [a new comparison](broad_smooth.md) we kept the recordings and used 64 new paired queries. Keep the zeroth and first Legendre moments to reconstruct a line of angular velocities. Integrate half the line on each side of the middle. To spend three more numbers, record the rotation that must be inserted between those two halves to reproduce the nominal high-rate rotation exactly. At prediction, recalibrate the line and transform that middle correction by the cofactor of the requested matrix. This uses nine numbers for one block independent of the chosen calibration. It also explains this method's advantage over an ordinary line for queries resembling the nominal one. It need not be the best choice far away from that calibration.

![Block resolution, approximation and calibrated motion](../results/sweeps/motion_storage.png)

| Stored per block | Real numbers | Linear change | Affine change | Fitted calibration vs optics, scalar |
| --- | ---: | ---: | ---: | ---: |
| Two means | 6 | .07557 | .07927 | .04488 |
| Projected line | 6 | .05747 | .05859 | .03465 |
| Three means | 9 | .03788 | .03948 | .02885 |
| Reconstruct quadratic from those same three means | 9 | .02624 | .02650 | .02408 |
| Projected quadratic | 9 | .02600 | .02596 | .02470 |
| Mean, area and time moment | 9 | .06851 | .08112 | .03660 |
| Nominal correction around the mean and time moment | 9 | .01672 | .04697 | .02029 |
| Projected line with nominal correction | 9 | .00895 | .01621 | .02029 |
| Four means | 12 | .02239 | .02324 | .02382 |
| Projected cubic | 12 | .00986 | .00984 | .02087 |
| Projected quadratic with nominal correction | 12 | .00258 | .00348 | .02029 |
| Linearized response around nominal calibration | 39 | .01544 | .02930 | .02029 |
| Thirteen means | 39 | .00234 | .00242 | .02032 |

First two error columns are the mean of vector RMSE over the 64 queries of each type, with 485 windows for each RMSE. They measure error against high-rate gyro products under the **requested** calibration. The last column uses only the training-derived calibration, scored once against the measured first component. The 64 queries never supply 64 new physical observations. All trials and starting vectors are as in [the measured comparison](broad_design.md). The raw product under the fitted calibration scored .02029 against optics. The same calculation at the nominal identity scored .02007, which one nominal rotation stored as three numbers can reproduce at identity. There is no optical improvement over this simple known-calibration control.

The table uses the [finer computation](storage_accuracy.md) at 224 ms for each polynomial reconstruction. [Original results and flags](../results/sweeps/broad_smooth/summary.csv) use 12 matrix exponentials per block for the polynomial. The [sensitivity check](../results/sweeps/storage_accuracy/scores.csv) used 48 and 96, including recomputing the nominal correction. Increasing from 12 to 96 changed some cubic forecasts by 14% of their vector error. Increasing from 48 to 96 gave discrepancies below .004% of vector error on every perturbed query for all eight methods. The adjusted line beat three means on all 64 affine requests at both the initial and final resolutions, and beat the projected quadratic on 63. Reducing the block size can favor the pure projection. For example at 28 ms the original quadratic gave .00000250 versus .00000914 for the adjusted line on the affine queries. [Smooth test curves](../results/sweeps/broad_smooth/smooth.csv) on 64 artificial paths agreed with the predicted orders until solver precision became limiting. These results compare storage, with different coding costs and computationally expensive decoders.

## Fitting the field from late measurements

On the preceding physical tasks, **how we fit the field** mattered at least as much as which solver we used. The following is a secondary comparison on known systems. It requires the full initial state, a lifted final displacement, a spread of durations, periodic dynamics and a useful dictionary. None of the new methods sees a short transition, instantaneous velocity, repeated trajectory from the same start or a label from a different physical system.

Let $G_r$ denote the flow and $v$ its velocity. Differentiation with respect to the starting position gives $\partial_r G_r(x)=D_xG_r(x)v(x)$. Average with a weight vanishing at the two ends of the observed window. Move the time derivative onto that weight. For a finite expansion of $v$ we can also move spatial derivatives onto known basis functions and tests. This gives a **linear equation in the velocity coefficients**. Its matrix and right hand side use averages of observations. It does not require simulating a candidate to fit the initial estimate. See the [derivation and rank conditions](endpoint_identity.md), [related methods](endpoint_related.md) and [excluded pilot](endpoint_pilot.md).

The [replication](endpoint_replication.md) uses 24 draws of each of eight systems with the exact same training records as the 46-model study. It takes the 65,536 records per system with duration strictly between one and two. The earlier fits also used another 65,536 examples at one. All methods here predict on the [intervention queries](torus_intervention.md) with four groups of 128 independent starts shared across methods. Short durations range from zero to one, Long from two to three. Each value below is the mean of unwrapped two-coordinate RMSEs, first over the queries within a system then averaged over systems. The two ID groups have equal weight. We include every estimate without conditioning on ID. The new estimates use a binary64 adaptive solver.

| Method | ID | Short | Short on 144 systems inside bandwidth four | Short on 48 vortex systems | Long |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen SwiGLU | .004971 | .01712 | .02019 | .007909 | .02190 |
| Frozen GRU hybrid | .005831 | .01737 | .02049 | .008006 | .02297 |
| Frozen Liquid hybrid | .005938 | .01744 | .02044 | .008429 | .02269 |
| Learned mean drift, eight steps | .001026 | .001009 | .000791 | .001663 | .005682 |
| Fitted constant | .03981 | .02832 | .03341 | .01306 | .06595 |
| Empirical weak equation | .004086 | .003263 | .003627 | .002173 | .005940 |
| Weak equation after regression | .000568 | .000344 | .0000251 | .001300 | .000868 |
| Larger regression, field through four | .000550 | .000329 | .00000370 | .001303 | .000843 |
| Larger regression, field through eight | .0000147 | .00000952 | .00000637 | .0000190 | .0000229 |
| Weak start, four projected corrections | .000545 | .000326 | 2.43e−9 | .001305 | .000836 |
| Weak start, four Gauss–Newton steps | .000396 | .000405 | 1.52e−9 | .001621 | .000503 |
| Constant start, eight Gauss–Newton steps | .000817 | .000618 | .000269 | .001665 | .001231 |

The regressed weak equation improved on raw moments in **192/192** systems. The regression fits Fourier modes through eight and temporal degrees through eleven before forming the equation. Both final velocity models have 162 real coefficients. The eight-step mean drift was the lowest mean Short error among the 46 prior models and 39 alternative adaptive deployments. The weak equation beat it on 162 of 192 systems and all 24 averages over tasks. The mean reduction was .000665 with a descriptive paired 95% interval [.000618, .000713]. These comparisons are neither blind nor compute matched. The original qualification uses the earlier 2,048 ID transitions. The corresponding diagnostic on the 256 new ID queries requires beating the fitted drift and half the horizontal reference RMSE. All four nonconstant initializations passed on every system. Gauss–Newton from a constant passed on 159, 188 and 191 systems at the first three steps and on all thereafter.

![Four refinements inside and outside a field dictionary](../results/sweeps/endpoint_physics.png)

On the 144 systems whose velocities fit inside bandwidth four, [projecting the simulation residual](endpoint_correction.md) helped at each step on average. Its four-step Short error was 2.43e−9 versus 1.59e−7 using empirical residual moments and 8.89e−6 for a straight-line linearization. Mean velocity error fell from .000272 to 2.32e−8. [Gauss–Newton](endpoint_newton.md) from the same start reached a similar numerical floor after two steps. The difference between the two lowest errors is too small for a substantive ranking.

The vortex controls reveal a different effect. Four Gauss–Newton steps improved ID from .002178 to .001585 and Long from .003337 to .002012. Yet they **increased** Short RMSE on 45 of 48 systems and tripled average velocity error, from .005674 to .01771. The projected correction also increased Short error on 31 of 48. Widening the velocity basis in the [larger grid inversion](endpoint_resolution.md) from 162 to 578 real coefficients helped all 48 vortex systems while hurting all 144 simpler ones. The lower overall RMSE at larger bandwidth conceals this reversal.

**Numerics and effort.** The larger regression used modes through twelve and temporal degrees through nineteen. With the fixed cap of 512 iterations, 15 of 24 joint solves left at least one column above the $10^{-10}$ relative target. In all, 180 of 384 columns missed it. The largest final reported residual was $3.44\,10^{-9}$. The smaller regression met the target on all draws in 40–48 steps. Doubling the grid changed individual coefficients by at most $2.59\,10^{-9}$. The largest check on changing integration and reference tightened or loosened RMSE by $2.57\,10^{-10}$ across 1,536 panels. All proposed coefficient norms were below the clipping limit. All nonlinear derivatives had numerical rank 162. Of 3,072 Gauss–Newton attempts, 83 used a shortened accepted step and 321 rejected all trial steps.

Across the eight systems within a draw the shared observation and design moments took 1.12 and 1.04 seconds on average. The two regressions took another .127 and 6.56 seconds per draw respectively. After that initial work, four projected corrections on 8,192 observations cost 1.38 seconds per system on average versus 1.29 seconds for four Gauss–Newton steps on 512 observations. These are CPU timings of specific implementations. [All 6,336 estimates and 1,536 checks](../results/sweeps/endpoint_replication/) replayed exactly, with timing excluded. See the [118 methods, iterates and deployments](../results/sweeps/endpoint_replication/means.csv), [8,250 paired summaries](../results/sweeps/endpoint_replication/paired.csv) and [timings](../results/sweeps/endpoint_replication/timing.csv). Intervals use 24 draws with equal weight on tasks within each draw. No new significance family was assigned to this secondary analysis.

## Learning from a sensor that sees one coordinate

The [scalar motion replication](turn_replication.md) asks whether the recurrent layer can extrapolate after training measurements have resolved two distinct uncertainties. Three initial calibration readings reveal a point on the sphere. After each command the sensor returns only $x$. The learner has to forecast the whole record from the initial readings and commands. It never receives the intervening observations at prediction time.

Command A rotates the other two coordinates with one unknown direction. Command B rotates $x,y$ and may make one extra full turn per unit time. These two choices remain fixed over a record. The [three laws](turn_pilot.md) use rigid motion, speed depending on the hidden coordinate, or damping depending on that coordinate. All four combinations of direction and winding are evaluated for each draw. They have the same common coefficients and initial conditions. A model does not receive those two choices as features.

* In Hidden order, B B A A, even the last two labels cannot reveal A's direction. Swapping the middle pair to B A B A makes the third observation informative. This is Shown.
* The Grid uses integer durations 1, 2 and 3. It cannot reveal the extra turn. Stagger uses 1, 1.5, 2.5 and 3 with different probabilities but identical endpoints, mean and variance. It reveals that turn.
* Every model faces the same primary query. It uses Shown order with durations between 1/8 and 7/8. Each fit uses 384 updates, 12,288 histories and 49,152 labeled tokens. The [seven other extrapolation checks](turn_pilot.md) cover order, timing, a gap, permutations, repeats, chains and subdivision.

With one of four worlds drawn uniformly, a target can be expressed as $u+vS+wK+rSK$ with direction $S$ and winding indicator $K$ both coded as signs. The [conditional squared error floor](turn_reference.md) is the sum of the squared coefficients of components that remain hidden. Thus removing both uncertainties together has an additional value $r^2$ beyond the sum of their separate improvements. This calculation gives the learner all common coefficients. The real problem can be harder. Under Hidden, for instance, **none** of A's coefficients affects a label. The [general transfer argument](predictive_transfer.md) needs additional history and continuation coverage.

![Joint effect of command order and duration, with errors of six models](../results/sweeps/hidden_turns.png)

### What the architecture learned

The common two-block Transformer has width 36, causal attention with ALiBi, elapsed time and full-cycle sine and cosine features. The new [Axis layer](../turns/models.py) rotates triples of hidden coordinates about a learned axis. With fixed features, the component along the axis stays fixed. This makes exact evolution possible even if this component sets transverse damping or instantaneous angular speed. Matched ablations replace the current projection with its initial value in either or both rates. Actual token features can change after subdivision.

Of 23,040 fits, **23,021** passed all execution checks and 21,301 passed ID too. All 1,152 fits each for SwiGLU, Liquid and the GRU hybrid passed ID. The standalone GRU passed just eight. None of the 12 Liquid versus GRU or 12 Liquid versus SwiGLU contrasts met the paired decision rule. Axis beat GRU in three eligible settings, but all eight eligible comparisons of Axis against its static version were inconclusive. It also had no qualifying gain over Liquid. Changing the time grid alone helped on every eligible comparison with command order fixed, 54 of 54 under Hidden and 47 of 47 under Shown. Changing only the order helped on 18 of 59 eligible Grid cases and 47 of 47 Stagger cases.

The table averages each system's four-world RMSE, first within the 24 draws of each law and then equally over laws. Training times are mean seconds per completed fit on CPU over all four designs. Inference is the harness latency per call in milliseconds. Axis means include the marked diagnostic predictions. The lower three methods use the command equations and axes.

| Model | Parameters | Train seconds | Inference ms | Shown Stagger ID | Short | Random chain | Fine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | 27,289 | .844 | .139 | .1390 | .4981 | .5730 | .6107 |
| GRU hybrid | 27,325 | .980 | .175 | .1235 | .4927 | .5622 | .6106 |
| Liquid hybrid | 27,235 | 1.011 | .213 | .1355 | .4912 | .5652 | .6305 |
| Axis hybrid | 27,303 | 1.337 | .347 | .08195 | .4941 | .5593 | .6250 |
| Fixed coefficients within a command, no state feedback | 5 | .487 | .197 | .08783 | .04033 | .1029 | .03876 |
| Feedback, average after each step | 7 | .421 | .153 | .03401 | .03922 | .1178 | .07467 |
| Feedback, average complete paths | 7 | .503 | .194 | .03568 | .03357 | .03163 | .03235 |

The seven-parameter model with fixed latent choices through the whole record beat each of the three principal hybrids on Short in all twelve settings, also after subtracting its ID gain. Its advantage over the version with fresh averaging each step passed in eight settings. At the true coefficients with both choices unresolved, the conditional mean on the rigid law gave .4397 mean Short RMSE. Replacing it by stepwise averaging gave .5093. The identity of a hidden command can matter far beyond the command itself.

When Shown and Stagger were both supplied, feedback in the small model helped on Twist (.03091 versus .04631) and Decay (.03889 versus .04378), with negligible change on Rigid. These two gains were smaller than the ID gains. This is evidence that the small model benefits from knowing the form of the dynamics. It does not isolate an OOD benefit of state-dependent rates. The [training-only regression](turn_reference.md#recovering-the-motion-without-optimizing-a-recurrent-network), which knows those equations and possible branches, reached approximately $1.3\,10^{-8}$ on all three laws in that design. Measurement error and model mismatch would make this identification harder.

### Checks and disqualifications

The [analysis](../results/sweeps/turn_replication/contrasts.csv) uses 24 independent draws. It adjusts the 456 method comparisons, 456 additional improvements over ID and 315 design comparisons together. Of the 456 method pairs, 376 qualified, 141 gave a decision on Short and 123 also gave a decision for the gain above ID in the same direction. Of 315 design comparisons, 254 qualified and 213 passed. See the [paired records](../results/sweeps/turn_replication/contrast_seeds.csv), [means](../results/sweeps/turn_replication_scores/means.csv) and [all 59,616 scores](../results/sweeps/turn_replication_scores/scores.csv).

All 530,403,840 ordinary prediction values replayed exactly. Eleven Axis, seven Axis Phase and one CfC attempt failed the existing four-row order probe. The largest binary32 discrepancy was .00041527 on a repeated sequence. All 19 exceptions reproduced. The same check in binary64 and a reversed pass on the full 192 examples in both precisions showed zero order differences. The [first draft of the larger check](turn_failures.md) reversed the output twice. We corrected it and repeated it before accepting these diagnostics. All 19 would have passed ID by error alone. We preserved the failures, used their supplementary verified predictions only for descriptive pooling and disqualified every affected test. Across identical training worlds, the fitted weights, predictions and calibration results matched. The [labeled system table](../results/sweeps/turn_replication_scores/labeled_systems.csv) separates command order from the Order split hash, which occupies the column called order in the original calibration export. The command order was always available in the task name.

## Estimating a short step without a velocity fit

One late observation per start is enough under a specific design. Let $G_r$ be a smooth autonomous flow on the lifted torus. For a time weight $w$ supported inside $[1,1.5]$ write
$$
 A(x)=\int w(r)G_r(x)\,dr,\qquad A_t(x)=\int w(r-t)G_r(x)\,dr.
$$
For $0<t\le1/2$ both averages use only transitions in the observed time range. Autonomy gives $A_t=A\circ G_t$. A sufficiently narrow nonnegative weight of unit mass makes $A$ invertible. Hence **a short prediction can be made by shifting the weights applied to the same long measurements**, then taking the inverse. No continuation of a high-degree polynomial outside its fitted interval is needed.

In an [excluded eight-system check](endpoint_shift.md) the spatial bandwidth-twelve, degree-nineteen temporal regression had mean Short RMSE of about $3.0\,10^8$ when applied directly outside its fitted interval. The shifted quadratic weight with eight equal steps reached $2.72\,10^{-5}$ on the same queries. No inversion missed its tolerance. See [all 168 rows](../results/sweeps/endpoint_shift/scores.csv). This is a warning about an unstable polynomial, with no inference about the relative merits of two reasonable algorithms. The separate [180 numerical checks](../results/sweeps/endpoint_rate_check/scores.csv) address the hard alternatives in the lower bound. Gaussian relative entropy for changing one bit ranged from .0105 to .0472. The largest relative change in any of the three main integrals on refining quadrature was $1.12\,10^{-11}$.

The [statistical result](endpoint_rates.md) allows noisy endpoint labels at independent random durations uniformly distributed in $[1,2]$ and exact independent uniform starts. For periodic velocities with $s\ge2$ bounded derivatives, squared prediction error at a fixed positive query has the ordinary nonparametric regression order $n^{-2s/(2s+d)}$. When the query shrinks below $n^{-1/(2s+d+2)}$, the squared error divided by $t^2$ instead has the rate $n^{-2s/(2s+d+2)}$ for estimating the velocity. This is a worst-case result. It uses a cancellation of spatial smoothing errors and also needs control of the change of the inverse map. The one-dimensional experiment below isolates a more immediate issue, the variance of two estimated averages.

![Cancellation at short times and the strength of a constant drift](../results/sweeps/endpoint_cancellation.png)

The [32-draw experiment](endpoint_noise_replication.md) trains ten estimates on 1,024 to 524,288 measurements with independent Gaussian errors at two scales. It scores three families at 256 new initial conditions, six fixed query times and one crossover time. For each contrast, average the log MSE ratios across the four budgets and two noise levels within a draw and exponentiate the mean over draws. In the table **above one favors sharing observations**. Half uses the first half-sample for both averages. Split keeps the same number of examples for each average but uses independent halves. Both remove the same full-data fitted linear trend. Shared uses all data for both.

| Field | Split / Half at 1/1024 | Split / Half at 1/2 | Integrated velocity / Shared at 1/2 | Constant / Shared at 1/2 |
| --- | ---: | ---: | ---: | ---: |
| Smooth conjugacy | 21,809 | .968 | 2.58 | 46.75 |
| Small perturbation scale | 41,450 | .979 | 3.72 | .342 |
| Large perturbation scale | 49,890 | 1.006 | 3.54 | .136 |

All 32 draws favored Half at 1/1024 in every family. At 1/2 the two weights have disjoint interiors and all three intervals for that contrast include one. Integration was competitive with Shared at the shortest time. The narrower cutoff often did better than the proposed default. Drift beat Shared at **both** queried times on both small-amplitude families, whose perturbations change with the sample size. Twenty-three of [30 comparisons](../results/sweeps/endpoint_noise_replication/contrasts.csv) passed the full decision criterion. [All means](../results/sweeps/endpoint_noise_replication/means.csv) include solver and clipping diagnostics. Recomputing 5,376 integrated estimates with half the step changed no decision, with maximum relative MSE change .04051%. All 53,760 scored panels replayed exactly.

## Selecting a model without seeing any short labels

The preceding results favor different estimators on different laws. Could an independent set of long measurements tell us which one to use at a specific short time? On a fixed ten-member list, only the scorer gets the exact short target after the selection. An oracle is the member with the smallest measured MSE for the particular draw, field, noise, sample size and requested time. The reported regret is the geometric mean of actual MSE divided by that oracle MSE.

* The [Fourier score](endpoint_select.md) estimates moments of $A\circ Q-A_t$ for each candidate map $Q$. Changing variables lets us use a long observation at a random start. This requires the inverse of the candidate and its Jacobian. Drift removal improves precision. The main rule squares the empirical mean. Subtracting the diagonal contribution gives an unbiased estimator for a fixed projected squared norm. Minimizing over candidates adds a selection effect.
* The [direct comparison](endpoint_tournament.md) tests two proposals in the single direction in which they disagree. In one dimension the average $A$ is increasing. If the difference of the candidates is large compared with one candidate's error, the sign of the paired score can identify the better proposal. Return the candidate whose most distant defeat is closest. This also works for cycles of pairwise decisions. The experiment uses the ordinary mean as its primary rule.
* The [prior choice](../results/sweeps/endpoint_select_replication/prior.csv) chooses a method by its earlier performance for the known sample size, query and noise level. It does not know the field family. All rules use the same adjusted piecewise linear candidates. The [testing calculation](endpoint_validation.md) and [finite-list theorem](endpoint_selection.md) concern uniform smoothness classes. The finite-grid algorithms here test their mechanisms. These are not calibrated hypothesis tests on individual forecasts.

![Prediction regret at five sizes of the late validation sample](../results/sweeps/endpoint_validation.png)

In the [replication](endpoint_select_replication.md), 32 additional independent training and validation draws give 4,608 fixed query conditions. The validation records are extra measurements. With 32,768 long validation records, the Fourier rule reached geometric regret **1.642** against 1.987 for the prior. The prior's MSE divided by the selector's was 1.210 with a paired marginal 95% interval [1.123, 1.304]. The selector won in 26 of 32 draws. Removing the drift control from the unequal-pair score increased its MSE by a factor 2.91. The larger projection size chosen in the pilot had no established advantage over the nominal cutoff. See the [eleven tests](../results/sweeps/endpoint_select_replication/contrasts.csv) and [strata](../results/sweeps/endpoint_select_replication/means.csv).

The direct rule reused those same draws as a separate secondary study. It reached **1.625** and beat the prior on 25 draws. Its comparison with the Fourier rule was inconclusive, ratio 1.011 with interval [.981, 1.041]. See the [ten tests](../results/sweeps/endpoint_tournament/contrasts.csv) and [strata](../results/sweeps/endpoint_tournament/means.csv). No result here shows either procedure to be generally safe. The direct rule's regret was 10.18 at 128 validation examples and the Fourier rule's was 33.81. Even with 32,768 examples they made 407 and 403 choices respectively with MSE over ten times that of the best candidate, despite identifying the best in 3,189 and 3,123 conditions. Their common worst ratio of 578.50 was for 524,288 training records, draw 47601, Large, noise .05, query 1/8. Both selected Split with MSE $1.03\,10^{-6}$ instead of Drift at $1.77\,10^{-9}$. Ratios can become large when the best attainable MSE is very small.

These analyses retain all 53,760 new candidate evaluations, 322,560 Fourier-based decisions and 107,520 direct decisions including the crossover query. The independent unit is a draw. All raw measurements, integrated prediction grids, score statistics, decisions and outcomes were regenerated and matched with timing excluded.

## Paying for validation with training observations

The [equal-budget experiment](endpoint_budget_replication.md) gives every procedure 2,048, 16,384 or 131,072 noisy measurements. It uses the same three laws as before plus a higher-frequency Ripple, Mixture with varying amplitude, and Equilibrium with stationary points. Each of 48 fresh draws supplies 108 settings, with two noise scales and query times 1/128, 1/8 and 1/2. The [pilot and definitions](endpoint_budget.md) specify all six laws. Hold out half the measurements for selection. Use the other half to fit ten candidates, evaluate the choice using only the withheld late labels and **refit the selected method once on the full budget**. The three competitors are as follows.

* **Direct** compares each pair in its direction of disagreement.
* **Guard** uses the direct winner only when it beats the fitted constant by more than 2.5 estimated standard errors. Otherwise take the constant. This heuristic draws its comparison and threshold from the same observations.
* **Roll** repeats each proposed short map to the measured duration, interpolating a fractional last step. Choose the smallest observed mean squared error. This control needs no inverse.

![Absolute and relative errors differ across the six fields](../results/sweeps/endpoint_budget.png)

| Procedure | Geometric MSE / best full fit | Mean MSE × 1,000,000 | More than 10× the best of 5,184 decisions | Largest ratio |
| --- | ---: | ---: | ---: | ---: |
| Direct with refit | 1.712 | 42.68 | 367 | 11,910 |
| Guard with refit | 1.514 | 63.47 | 180 | 316 |
| Roll with refit | 1.505 | 37.07 | 188 | 2,613 |
| Prior lookup, full fit | 2.579 | 77.19 | 838 | 370 |
| Fixed Narrow, full fit | 3.192 | 32.38 | 1,043 | 2,539 |
| Fixed Shared, full fit | 3.844 | 34.49 | 1,107 | 3,052 |
| Fixed Drift, full fit | 4.849 | 180.9 | 1,634 | 5,648 |
| Fixed ODE, full fit | 5.888 | 67.53 | 1,470 | 13,670 |

Guard beat the prior in all 48 draws on the primary log scale. The geometric mean prior-to-Guard ratio was **1.703** with marginal paired 95% interval [1.648, 1.760]. Guard also beat Direct, ratio 1.130 [1.057, 1.209] with wins on 34 draws. **No established advantage over Roll** emerged overall or on either three-law group. The overall Roll-to-Guard ratio was .994 [.966, 1.023]. The original group favored Roll and the new group favored Guard on average. Neither subgroup difference reached the prespecified factor 1.10. Refitting improved log error on all 48 draws for each of the three selectors across the six laws. The geometric half-sample to refit ratios were 1.26 for Direct, 1.20 for Guard and 1.25 for Roll.

The metric matters. Guard selected the fitted constant in 3,374 of 5,184 cases. This controlled relative errors on small perturbations. In **absolute** MSE, fixed Narrow had the lowest mean among all 17 reported choices, followed by Shared and then Roll. Equilibrium alone contributed about 79% of Guard's squared error. Its 2,048-observation, high-noise, half-time setting accounted for 28.9% of the total. On this family Narrow's mean MSE was .000132 and Guard's was .000303. On Ripple, the two figures were .0000319 and .0000117. A system designer who cares about absolute error on large signals has a reason to prefer a different choice from one who needs uniformly small relative error.

The [30 paired tests](../results/sweeps/endpoint_budget_replication/contrasts.csv) yielded 26 directional decisions under the joint rule. The [1,440 draw-level differences](../results/sweeps/endpoint_budget_replication/paired.csv), [means and tails](../results/sweeps/endpoint_budget_replication/means.csv) and [48 input manifests and full score tables](../results/sweeps/endpoint_budget_replication/) retain all 51,840 candidate rows, each with both training budgets. Exact replay included the individual validation rollouts. The first pass used about 19.1 worker seconds for half-sample fitting, 1,021 for validation including all repeated rollouts and 23.1 for refitting the whole ten-member gallery. Equal observation budgets still leave very different computation costs.

The [speed-floor analysis](endpoint_speed.md) explains a separate limitation of the unrestricted worst-case forecast result. When speed is uniformly positive and $s\ge d$, moving along each trajectory supplies an additional derivative in local time coordinates. In two dimensions with two bounded derivatives the resulting fixed-query squared risk scales as $n^{-3/4}$ instead of $n^{-2/3}$. There is a separate regime when there are more transverse directions than derivatives. At equality a [multiscale lower bound](endpoint_critical.md) matches the logarithm in the upper bound. The finite design above includes equilibria and size-dependent velocities and does not test those minimax exponents directly.

## Spending a fixed number of scalar readings

Take a point on a torus. Command A translates both coordinates. Command B moves the second while using it to set the speed of the first. Each training record supplies its start, the commands, the elapsed times and **one noisy scalar** after the motion. A blind instrument reads a sinusoid of the first coordinate, so A alone and B alone cannot reveal A's speed in the second coordinate. A short terminal change to B can make this missing motion visible. This experiment gives the learner the mathematical family of the motion and sensor. It tests which measurements to collect.

[Design and estimators](readout_noisy.md) · [96 fresh draws and 64 tests](readout_noisy_replication.md) · [Rate calculation](readout_suffix.md) · [Known-parameter allocation result](readout_allocation.md)

Each fit uses 8,192 readings. Of 4,096 records that would use only A, switch the last $b$ units of $m$ records to B. The total duration and number of readings stay fixed. Evaluate on an equal mix of A then B and B then A, each command lasting half the total time. Forecast error is the MSE of the **noiseless** reading at the end. The unobserved velocity can take just two possible values in one test. In the other it can vary over a positive and a negative interval. The fitted estimator Profile chooses a speed by minimizing squared error on the late readings, optimizing two sensor coefficients for each proposed speed.

![Switch forecast errors over interventions of three lengths with a blind sensor](../results/sweeps/readout_noisy.png)

| Blind sensor, Profile | Changes | Duration | Sign pair, forecast MSE | Continuous speed, forecast MSE | Continuous sign mistakes |
| --- | ---: | ---: | ---: | ---: | ---: |
| No change | 0 | 0 | .1889 | .2274 | 50% |
| Long | 4 | 1/2 | .02129 | .05707 | 11.46% |
| Medium | 64 | 1/8 | .0001283 | .006809 | 0.52% |
| Short | 1,024 | 1/32 | .0001287 | .003311 | 0% |
| More long | 64 | 1/2 | .0001294 | .0006731 | 0% |
| Many long | 1,024 | 1/2 | .0001308 | .0001536 | 0% |

All three highlighted combinations with $mb^2=1$ beat no change for both types of speed on forecast MSE. **The comparison between allocations depends on the parameter being learned.** For continuous speeds, going from four long changes to 64 medium or 1,024 short ones reduced forecast MSE by .0503 and .0538, respectively. Paired wins on 73 and 75 of 96 draws, Holm probabilities $7.46\times10^{-6}$ and $7.31\times10^{-7}$. The improvement from medium to short had a marginal 95% interval of [−.00145,.00845]. For the sign pair, the difference in means between four long and 64 medium looks large but the latter won on just 54 draws. None of the three pairwise sign-setting comparisons met the decision rule for forecast MSE. Sharing one draw across the 19 designs and two signs is essential to this reading of the results.

### Known parameters change the comparison

Suppose only the sign is unknown and the sensor is blind. For perturbations chosen before seeing the starts, the Bayes probability of a sign mistake and the squared prediction risk both have an [exact allocation optimum](readout_allocation.md). At a fixed sum of **squared** terminal durations, use all eligible records and equal durations. The proof couples the squared response differences and uses convexity of the risk under Gaussian noise. It does not optimize total time spent under B. The three equal-budget designs above spend 2, 8 and 32 units under B respectively. This difference may matter in practice.

Averaging known-parameter conditional error over these same 96 training designs gives sign risks of 3.765%, .132% and .062% for 4, 64 and 1,024 changes, respectively. Expected squared forecast errors after integrating out the Gaussian noise are .009746, .000347 and .000164. These are descriptive checks calculated after the pilot. A realized finite experiment can do better or worse. Estimating the other instrument and speed parameters costs additional accuracy.

### What remains after learning the direction

On continuous speeds with 64 or 1,024 changes of length 1/2 there were no sign mistakes in 192 paired worlds at either count. The larger count still reduced forecast MSE on 89 of 96 draws, adjusted probability $1.08\times10^{-17}$. Learning the magnitude matters. Adding a sinusoid of the second coordinate with amplitude $1/32$ to the reading and making **no** command changes also eliminated sign errors, yet left .02985 forecast MSE. The [analytical rates](readout_suffix.md) explain the different roles of precision and classification under noise. The experiment tests fixed sample sizes and cannot establish asymptotic powers.

Over all 95 designs, weighting the two signs equally and using fresh noise across draws, Profile beat direct empirical moments on all 96 draws in both speed classes. For a sign pair, averaging both fitted forecasts by their relative likelihoods reduced MSE from .02269 to .01584, winning 92 of 96 comparisons. True Bayes weights with every nuisance parameter supplied reached .01086. In the continuous case rounding the fitted speed to its sign raised the overall MSE from .03511 to .04822. The improvement from keeping the magnitude failed the multiple comparison requirement (adjusted .0892). This last result pools many settings with little information.

[All means](../results/sweeps/readout_noisy_replication/means.csv) · [All 64 tests](../results/sweeps/readout_noisy_replication/contrasts.csv) · [Paired differences](../results/sweeps/readout_noisy_replication/contrast_seeds.csv) · [Per-draw allocation checks](../results/sweeps/readout_noisy_replication/allocation.csv) · [One complete draw](../results/sweeps/readout_noisy_replication/52101/scores.csv)

## Learning a new command order from one final reading

The start and duration are known. A training example gives **one real number**, measured at the end of the motion. No two commands occur together in training. A new test takes the same cases as the ordinary test and changes only the last two command bits of each four-token input. A A A A becomes A A B B and B B B B becomes B B A A. Can a sequence model infer what the sensor will read?

The two commands move a point around a square with opposite edges identified. Each can change the speed of one coordinate as a function of the other. The sensor can see both coordinates, or only one. Its coefficients and all motion coefficients are unknown. Each fit sees the same 32,768 scalar readings. Token counts and the generic label counts include three masked zeros per reading. The 24 draws each change the motion, starts, schedules and fitting seed. Average the squared errors across the two possible worlds within Full, Weak and Blind **before** taking a square root for each draw. Other panels use one world each.

[Task, models and pilot](readout_pilot.md) · [588 tests on fresh draws](readout_replication.md) · [How the equations estimate motion](readout_identification.md) · [Population observability](readout_rank.md) · [Rates under noise](endpoint_sensor.md)

![Within each panel all twelve Transformers pass the ID gate. After a switch, their error exceeds that of a zero prediction except on Slow.](../results/sweeps/readout_switch.png)

| Mean Switch RMSE | Zero prediction | SwiGLU | GRU | Liquid | Shear | Shear2 | Discover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Slow | .905 | .459 | .467 | .475 | .480 | 1.103† | $2.20\times10^{-8}$ |
| Linear | .906 | 1.603 | 1.595 | 1.607 | 1.585 | .120 | $2.20\times10^{-8}$ |
| Cross | .905 | 1.360 | 1.364 | 1.370 | 1.382 | .211 | $2.19\times10^{-8}$ |
| Ripple | .939 | 1.391 | 1.411 | 1.392 | 1.411 | .205 | $2.38\times10^{-8}$ |
| Full | .907 | 1.363 | 1.359 | 1.373 | 1.350 | .641† | $2.20\times10^{-8}$ |
| Weak | .709 | 1.043 | 1.050 | 1.045 | 1.015 | .467 | $1.82\times10^{-8}$ |
| Blind | .708 | 1.046 | 1.044 | 1.049 | 1.014 | .470 | .586 |

† Shear2 passed the ID criterion on zero of 24 Slow draws and just one of 24 Full draws when both worlds were required. Its initial speeds are positive and close to the fast systems. All other entries for trained methods in the table passed ID throughout. Zero is a reference. The movement-aware fits have substantial prior information. There is no compute-matching claim across the last two columns and the Transformer columns.

### What failed in the Transformer

Shear is a Transformer with 16 pairs of hidden coordinates in its final recurrent sublayer. For each pair a network infers a direction, speeds and two coefficients from the current token after attention. The update integrates the resulting nonlinear velocity exactly. Four ablations change the direction, the dependence on the incoming hidden state, the quadrature or the linearity. We also ran conventional recurrence, input-conditioned and feedback relaxation, CfC, delta updates, rotations, a feedforward sublayer and a separate GRU without attention. All twelve Transformers passed the ID criterion on all 240 fits per model. The standalone GRU passed on 208.

Across the six panels where both commands are observable, giving each panel equal weight, the mean **ID** RMSE was .0679 for Shear, .0877 for SwiGLU, .0913 for GRU and .1012 for Liquid. On Switch the means were 1.204, 1.203, 1.208 and 1.210. No comparison among the large models cleared the Switch decision rule in either direction. Shear beat GRU on 20 of 24 Weak draws, with a mean benefit of .0348 and a marginal 95% interval [.0114,.0582]. That falls short of the 10% requirement and the adjusted probability was .599. All seven Liquid versus GRU intervals included zero.

On Slow all 288 Transformer and draw combinations beat predicting zero. In the other six panels **every one of the 1,728 combinations did worse than zero**. These are dependent outcomes on 24 shared draws. Even Linear, with no state-dependent speed anywhere in the true law, gave this result. A cell that can integrate a nonlinear equation exactly need not learn a reusable physical state from final sensor readings.

### When the same observations suffice

Shear2 maintains the actual two coordinates, knows the two directions, fits up to two harmonics per command and learns six sensor coefficients. It has 18 parameters. On Ripple, which requires the second harmonic, it beat the one-harmonic version by .132, the left-endpoint version by .0697 and the version holding the initial state fixed by .691. All 24 comparisons per alternative favored the update, with benefits above ID. On Cross it beat the left-endpoint version on 23 draws by an average of .0455 but lost the extra benefit test. On Linear it remained accurate through a single switch and reached **1.268 RMSE** on a chain of six mixed blocks. Small errors in the speeds still matter.

Discover estimates the velocity using weighted integrals of the reading as a function of **starting position and time**, chooses from four candidate directions, then uses the estimated motion to fit a common instrument. Three further corrections use the same observations. No intermediate states or additional measurements enter this fit. It selected the correct axes in all 288 instances where a shear was present. A pure translation needs no axis.

* Across the 192 individual observable worlds, mean Switch error went from .0000376 to $4.62\times10^{-8}$, $2.13\times10^{-8}$ and $2.13\times10^{-8}$ over the four recorded stages. Final velocity RMSE on a separate grid was $8.03\times10^{-10}$. Final mean chain error was $3.60\times10^{-8}$. The labels are stored in single precision. The differences between the last iterations are well below the effect cutoff.
* A 25-coefficient reading function worked about as well. Deliberately restricting the reading to a single coordinate still gave velocity RMSE $2.98\times10^{-6}$ but Switch RMSE .443. Estimating motion and forecasting a measurement are different tasks. The misspecified fit frequently failed ID.
* Using raw moments instead of the projection for the initial equations gave mean Switch error .688 on the same worlds. On Ripple dropping the second velocity harmonic gave .335. Discover beat this latter simplification on all 24 draws, paired mean improvement .335 [.313,.356] above an ID gain of .176. The linear system alone offers no guarantee under poor conditioning or a wrong dictionary.

### A reversal under an invisible velocity

In Blind the instrument sees only the first coordinate. A constant velocity in the second coordinate under command A can be reversed without changing any training label. B alone contains no information about this sign either. A then B reveals the difference. All **480** pairs of saved neural or physical fits across the sign change had identical weight and prediction file hashes. The calibration routines also gave identical estimates. The mean paired Switch RMSE floor if everything except the sign is known is .3153. For each draw, the squared error equals the squared floor plus the squared error from the conditional mean.

Discover reached ID error $1.47\times10^{-8}$ yet had .5861 Switch error. Initializing the physical fit near one possible speed and training by ordinary gradient descent reached .4699. The latter was better in **24 of 24** paired comparisons, difference .116 with marginal 95% interval [.094,.138] and adjusted probability .0000701. This reversal also passed the excess-over-ID comparison. The [fixed reading budget study](#spending-a-fixed-number-of-scalar-readings) changes which training measurements are collected to address precisely this ambiguity.

### Accounting

The pilot on draw 50991 produced 200 fits plus 250 calibration stages. Its Shear, GRU and Liquid means across all ten worlds were 1.152, 1.155 and 1.189. The separate replication gave 4,800 completions on first attempts, 4,028 ID passes, 93,388,800 replayed values with zero discrepancy and 6,000 further calibration stages with exact non-timing replay. Across 294 Switch comparisons 237 qualified throughout. The candidate won 75 and the control one. 218 had no decision. Seventy decisions also survived the comparison against ID improvement.

Mean one-thread CPU training times for SwiGLU, GRU, Liquid, Shear and Shear2 were 1.28, 1.44, 1.48, 1.72 and .487 seconds. Counts were 21,793, 21,825, 21,745, 21,784 and 18 parameters. The two-command projection used .566 seconds per draw for the common design, .090 for moments and .025 for projection across all ten responses. Discover used another .185 seconds per system to estimate, correct and calibrate. Its final and intermediate forecasts averaged 4.63 ms per full evaluation over nine conditions. Concurrent low-priority jobs make these workload descriptions approximate.

[Pilot scores](../results/sweeps/readout_pilot_checks/means.csv) · [All trained models](../results/sweeps/readout_replication/report/trials.csv) · [Means](../results/sweeps/readout_replication_checks/means.csv) · [All 7,560 panel scores](../results/sweeps/readout_replication_checks/scores.csv) · [Paired comparisons](../results/sweeps/readout_replication/contrasts.csv) · [All paired effects](../results/sweeps/readout_replication/contrast_seeds.csv) · [Blind checks](../results/sweeps/readout_replication_checks/checks.csv) · [One complete calibration draw](../results/sweeps/readout_recovery/51101/scores.csv)

## Which motion assumptions did the recovery need?

The first recovery method chose from a small list of shear directions. Remove that list. A more general model can fit a two-component velocity field on the torus, using two Fourier modes per coordinate and all their interactions. Another can fit a **short transition** directly without computing any velocity. In either case the learner uses only the same long scalar readings. It still assumes smooth periodic motion in known coordinates.

[Local inversion and velocity fit](readout_maps.md) · [Shared spatial fit](readout_shared.md) · [Replication with 210 tests](readout_transitions.md) · [All means](../results/sweeps/readout_transitions/means.csv) · [Paired tests](../results/sweeps/readout_transitions/contrasts.csv)

For each command, compute several weighted time averages $A$ of the fitted scalar response as a function of starting position. Compute a second set $A_h$ at times shifted forward by $h=1/32$, with both windows inside the training support. If $Q_h$ is the short movement we want, the composition law gives $A(Q_h(x))=A_h(x)$. **Map** solves these equations separately at each site of a grid and projects the resulting displacements onto a spatial basis. **Shared** constrains each iterate of the solution to the same basis, fitting 50 real coefficients jointly. **Field** uses a different equation to fit a time-independent velocity in that basis. It numerically integrates only the short step. All three use the same table of repeated short transitions and the same wide sensor fit for prediction. This separates the estimation approaches from how the learned motion is executed.

| Algorithm | ID RMSE | Switch RMSE | Unwrapped coordinate RMSE on Switch | Chain RMSE |
| --- | ---: | ---: | ---: | ---: |
| Map | .01035 | .01297 | .00279 | .08031 |
| Shared, one time average | .06669 | .2114 | .09189 | .6076 |
| Shared, two averages | .000237 | .000323 | .0000590 | .00502 |
| Shared, eight averages | .000147 | .000211 | .0000394 | .00319 |
| Shared, just one solver update | .1240 | .2609 | .0536 | .7455 |
| Field, through one | .03935 | .06645 | .01228 | .2015 |
| Field, through two | .0000952 | .000142 | .0000261 | .00212 |

Means across 24 draws and the six observable panels, each panel weighted equally. All methods shown passed ID everywhere. On the earlier pilot, averaging the eight individual observable worlds instead gave .00660, .000168 and .000118 Switch RMSE for Map, Shared and Field.

* Shared beat Map on all 24 draws on each of Slow, Cross, Full and Weak under the adjusted Switch rule. The excess over the ID improvement passed on the last three. On Ripple the difference of .00511 did not pass. Going from a six-step joint solve to one update lost on all six observable panels. The single-average version passed ID throughout but reached .755 error on Weak. Shared with eight averages improved on it by .755 [.735,.775] there. The pointwise one-average version passed ID on only three of 168 panel draws.
* The narrower Field fit missed the second harmonic on Ripple. Adding it reduced Switch error by .398 [.379,.417], with 24 wins and adjusted probability .0000250. No Shared versus Field comparison reached the decision threshold in either direction. The same is true of Shared with eight versus two averages. Using a wider common spatial basis actually increased Shared error by .00155 on Ripple. That difference cleared the Switch rule alone.
* In Blind, all three primary fits remained at about .586 RMSE. The gap comes from lack of information about a speed. Finer integration or more time averages on the same held commands cannot reveal it.

We verified all 3,120 fits and their non-timing replay on the archived training projections. Of 105 adjusted primary contrasts, 97 qualified, 34 favored the candidate and 71 gave no decision. Twenty-seven passed both Switch and the excess over ID requirement. All the true motions in this experiment have a short Fourier representation. These tests remove the list of directions while retaining substantial prior information.

## Copying the estimated motion into an unchanged model

The informed 18-parameter cell can express the laws used to generate the data. Does its poor transfer come from the model itself? Take the recovered **Project** coefficients, which assume the same directions and sensor basis, and load them into exactly that PyTorch module. Use ordinary single precision and pass the original tokens through the same sequence of updates. No fine tuning, new data or extra state. This diagnostic uses the same examples again after inspecting the original results.

| Original fit on observable worlds | Cases | AdamW Switch RMSE | Recovered weights, float32 | Recovered weights, float64 |
| --- | ---: | ---: | ---: | ---: |
| Passed ID | 145 | .25890 | $6.43\times10^{-7}$ | $2.19\times10^{-8}$ |
| Failed ID | 47 | .99835 | $4.66\times10^{-7}$ | $2.21\times10^{-8}$ |

All 192 transferred models passed ID. The full single-precision cell gave mean RMSE $6.00\times10^{-7}$ on Switch and $6.38\times10^{-6}$ on Chain. With no refit, dropping one harmonic, changing the integral to a left endpoint or keeping the initial state throughout increased Switch RMSE to .0345, .333 and .595, with 192, 190 and 48 ID passes respectively. Those are interventions on parameters calibrated for the original equation. They cannot establish the best performance of a retrained alternative. This demonstrates a large effect of **estimation with fixed architecture** in a realizable, essentially noiseless setting.

[Protocol](readout_paths.md) · [Loaded cells](../results/sweeps/readout_paths/cells.csv) · [One draw](../results/sweeps/readout_paths/51101/scores.csv) · [Implementation](../scripts/readout_paths.py)

### A single physical state can be the wrong target

A deterministic model that preserves area at every command and always reads the same sensor preserves the distribution of the reading from uniform starts. A mixture of two possible readings can have **lower variance**. This gives a population lower bound on the cost of fitting a single physical trajectory when the requested answer is the conditional mean. In a smooth rotation example, exact fit to all held commands forces twice the optimal mean squared error at a quarter turn. See [the bound, prior work and an attaining example](readout_invariants.md). A learned network with a more general state or measurement need not preserve area.

The Blind A solve has numerical rank one. With the remaining parameters estimated as before, take the prior on the missing speed to be uniform in magnitude on [.9,1.1] with equal signs. This is additional information. Keep each speed fixed for the entire trajectory, average **final sensor readings**, and compare to fixing the speed to its mean or changing the sign independently on every A token.

![Averaging consistent trajectories helps most on long mixed sequences. A phase interpolation gives a more accurate approximation of the prior mean.](../results/sweeps/readout_uncertainty.png)

| Mean squared error | Switch | Mixed | Fine | Compose | Chain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Speed zero | .34808 | .62285 | .62285 | .44684 | .98364 |
| Fixed +1 | .21318 | .26181 | .26181 | .29210 | .82991 |
| Fixed −1 | .21123 | .26445 | .26445 | .29017 | .84436 |
| Draw ±1 per A token | .16350 | .15536 | .32131 | .26666 | .49818 |
| Draw ±1 per sequence | .10984 | .13265 | .13265 | .17215 | .58350 |
| Continuous prior per sequence | .10963 | .13254 | .13254 | .16227 | .42222 |
| Floor given the true magnitude | .10022 | .12563 | .12563 | .11882 | .25099 |

These are **means of squared errors**, over 24 systems with two equally weighted signs at the realized magnitude. Earlier tables give means of roots. The per-token calculation enumerated all possibilities, up to 4,096 on Chain. It happened to outperform two fixed center speeds on Chain, yet changed under mere temporal subdivision, with RMS disagreement .389 between Mixed and Fine. Both consistent mixtures had disagreements below $3\times10^{-15}$. The continuous prior still lost considerable accuracy to the sign-only floor on Chain, because knowing the magnitude rules out many possible paths.

[All mixture scores](../results/sweeps/readout_paths/means.csv) · [Precision study](readout_resolution.md) · [Convergence table](../results/sweeps/readout_resolution/means.csv)

### Approximating the mean and predicting the world

Averaging over the continuous prior requires an integral. On Chain with eight Gaussian nodes per sign the worst individual error against a 96-per-sign calculation was .0809. At 24 and 32 nodes it fell to $2.45\times10^{-8}$ and $1.03\times10^{-12}$. Across all conditions, 64 and 96 agreed within $4.47\times10^{-15}$. We checked all component paths at 48 with an independent transition. These are convergence checks. The high-order result has no finite-sample exactness guarantee.

One can also keep a smaller **common bank of trajectories** and change just the output layer. Use Gaussian nodes for the entire two-interval speed prior. Fixed reads each of the stored positions before averaging. Lift interpolates positions as a function of speed and then applies the sensor and integrates over that function. Interpolating the readings instead is equivalent to Fixed, verified within $2.34\times10^{-14}$. The turn count in a position matters.

| Chain, number of trajectories | Fixed RMS error | Lift RMS error | Wrap before interpolation | Fixed MSE against truth | Lift MSE against truth |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | .216 | .182 | .222 | .47085 | .45497 |
| 8 | .0805 | .0245 | .137 | .42449 | .42185 |
| 16 | .00474 | .0000270 | .0807 | .42227 | .42222 |
| 24 | .000141 | $3.66\times10^{-9}$ | .0629 | .42222 | .42222 |

The first three errors are relative to the numerical conditional mean. Lift reduced mean squared approximation error on all 24 draws at every count shown. At 16 trajectories the common bank took 2.66 ms per 256 cases, then .101 ms to read directly or .716 ms for the interpolating decoder. **The large numerical gain barely affected true prediction error** at that count. These results motivated a separate experiment before making any practical claim.

[Decoder design](readout_decoder.md) · [Results at all orders](../results/sweeps/readout_decoder/means.csv) · [Matched decoder implementation](../scripts/readout_decoder.py) · [Analytical memory bounds](readout_memory.md)

## When a weighted average competes with interpolation

The previous calculation used the same speed distribution for every schedule. Here give the competing readout a stronger option. It can change all its weights every time the durations change. They minimize squared discrepancy to the conditional mean under the **fitted** dynamics, averaged over starting positions. The weights need not be positive or sum to one. They cannot use the true speed, the starting position, test readings or the true law.

Use 64 new systems. Command A translates the unobserved coordinate and B uses that coordinate to set a sinusoidal speed in the visible one. The sensor reads a sinusoid with unknown phase. Training consists of 2,048 held commands per system with durations in $[1,2]$. The two readings per start come from independent resets. The test uses A then B with each duration drawn from the grid 1, 4, 16 and 64. Integrate over the first starting angle and the unobserved speed with the exact conditional risk formula, averaging over the 256 values of the second starting angle. This uses the stipulated speed distribution. Also report observed errors on the actual one speed per system.

[Model and scoring formula](speed_pilot.md) · [306 tests on 64 new systems](speed_replication.md) · [All results](../results/sweeps/speed_replication/means.csv) · [Tests](../results/sweeps/speed_replication/contrasts.csv) · [All paired differences](../results/sweeps/speed_replication/contrast_seeds.csv)

![Average risk and the two-trajectory comparison by duration pair for 64 uncertain systems](../results/sweeps/speed_comparisons.png)

| Trajectories | Fixed risk | Lift risk | Weighted risk | Fixed observed MSE | Lift observed MSE | Weighted observed MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | .48836 | .44294 | .37437 | .50238 | .45309 | .37594 |
| 4 | .40876 | .36996 | .36533 | .40504 | .37148 | .36483 |
| 8 | .37733 | .36001 | .35995 | .37646 | .35938 | .35907 |
| 16 | .36706 | .35779 | .35855 | .36342 | .35706 | .35758 |
| 32 | .36032 | .35722 | .35757 | .35919 | .35664 | .35711 |
| 64 | .35889 | .35722 | .35740 | .35843 | .35682 | .35682 |

The integrated floor averaged .35722. The specialist Spectral predictor evaluates a Bessel series specific to this motion and command order. It reached .35722 risk and .35664 observed MSE using fitted parameters. Zero gives .5 risk. All held-command checks passed. The largest RMSE there was below $1.56\times10^{-8}$. These are randomized parameter tests on a small known family.

* **Against fixed quadrature**, Lift cleared the rule on 24 of 102 comparisons, with no reverse decisions. Over the duration grid, with two or four trajectories, it reduced MSE by .0454 and .0388 on average, winning all 64 draws each. The differences also favored Lift on all 64 draws with more trajectories, but fell below the 5% requirement.
* **Against optimized weights**, Lift had no decisions in its favor. Twelve favored Weighted and 90 were inconclusive. At two trajectories the grid-average gain of Weighted over Lift was .0686 [.0668,.0704], 64 wins, adjusted probability $3.32\times10^{-17}$. At four trajectories the average gain was .00463, below both effect requirements. With 16 trajectories the direction reversed on every draw, but the mean reduction was only .000761. This is a small change relative to the ambiguity in the data.
* **Against zero**, Lift won 66, lost nine and had no decision in 27. For example at two trajectories, A and B each lasting 16, its risk was .6731. Weighted reached .4981 in the same setting. Avoiding gross errors by shrinking a prediction toward zero can look very different from learning the missing speed.

On a single CPU thread, the 16-trajectory bank took .069 ms per 256 cases. Fixed added .068 ms, Lift 3.19 ms with its high-order decoder, and Weighted .383 ms including the duration-specific solve. Spectral took 1.47 ms. Weighted uses the analytic integrals of this model. It is a privileged control and may be impractical elsewhere. Fixed interpolation matrices and quadrature generation are excluded from the timings.

The full comparison comprised 20,480 scores, 19,584 paired differences and exact non-timing replay. In the numerical checks the largest discrepancy from doubling the Lift quadrature was $2.70\times10^{-14}$. Direct averaging on a separate integration grid verified 768 values of the series mean and 6,912 risks for four draws, with maximum absolute differences below $2.64\times10^{-14}$ and $1.61\times10^{-14}$ respectively.

**What is left of the memory claim?** For a simplified family with bounded total duration, write $L=\log(1/\epsilon)$. Uniform approximation of the conditional mean using a fixed set of speeds **and fixed weights** needs asymptotically $L/(2\log\log L)$ trajectories. Interpolating the unwrapped phase before measuring can achieve the same tolerance with order $L/\log L$ states. Every continuous recurrent representation needs at least that order. For one switch, a duration-specific weighting can also attain this latter order. This distinction between a fixed output rule and one that sees the schedule is essential. See the [derivations, restrictions and prior work](readout_memory.md).

## Keeping a physical state through a switch

[Design](planar_pilot.md) · [32-draw protocol](planar_replication.md) · [All trials](../results/sweeps/planar_replication/report/trials.csv) · [Means](../results/sweeps/planar_replication/means.csv) · [Paired tests](../results/sweeps/planar_replication/contrasts.csv) · [Drift interactions](../results/sweeps/planar_replication/interactions.csv)

For every trial we give the learner the starting point, command and elapsed time. The only measurement is an unknown scalar reading of the final position. All 32,768 training records hold one of two commands for four equal intervals. At test, Switch takes the ID cases and changes just the last two commands. To relax the earlier shear assumption, we use four families of motion, each with two choices of drift. In Unit the initial estimate of the constant drift is correct. In Oblique the true drift differs in speed and direction. The nonconstant motion and sensor are unknown in both.

The direct Transformers map the tokens to a final reading. Field, a 106-parameter alternative, learns a periodic velocity and updates a two-dimensional position with RK4. It also learns the six coefficients of a trigonometric sensor. The **controller** variants instead use each of four Transformers to modify the drift at every token, keeping Field's physical state, its sensor and its update. All models see exactly the same commands and measurements, but the physical ones have stronger prior information.

![Comparison of direct and controller variants with a test of access to earlier commands](../results/sweeps/planar_switch.png)

Mean of per-draw RMSE, with the eight systems pooled by mean square within each draw. The last column counts draws passing the ID criterion in **all eight** systems. For reference the all-zero prediction scores .9374 on Switch.

| Model | ID | Switch | Short | Long | Chain | Draws qualified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | .088 | 1.258 | .608 | 1.024 | 1.189 | 32 |
| GRU | .091 | 1.235 | .609 | 1.016 | 1.166 | 32 |
| Liquid | .097 | 1.254 | .623 | 1.008 | 1.168 | 32 |
| Shear | .071 | 1.254 | .677 | 1.010 | 1.170 | 32 |
| Field | .170 | .294 | .446 | .615 | 1.324 | 31 |
| Refined | .171 | .287 | .439 | .592 | 1.302 | 31 |
| Field with SwiGLU | .105 | .320 | .506 | .701 | 1.345 | 32 |
| Field with GRU | .105 | .336 | .509 | .705 | 1.346 | 32 |
| Field with Liquid | .106 | .327 | .501 | .672 | 1.297 | 32 |
| Field with Shear | .101 | .330 | .494 | .606 | 1.150 | 32 |

* All four controllers improved on their respective direct Transformers on **all 11 panels**. All 44 differences also passed the test for gains beyond differences in ID. With Liquid the pooled difference was .9264, 32 wins, marginal paired 95% interval [.8685, .9843] and Holm probability $3.37\times10^{-7}$. These are dependent panels on the same draws.
* The direct Liquid did not beat GRU or SwiGLU in any of the 22 comparisons. No pair of controllers cleared the criterion either. Pooled GRU minus Liquid error with the field was .0083, interval [−.0070, .0235]. No controller cleared a comparison with Field alone. That control qualified on only seven of the eleven panels.
* The single-draw pilot suggested that learning a correction was more useful with Oblique drift. The pooled estimates all went in the opposite direction in replication. None of 20 interaction tests met the criteria. Only eight were fully qualified. With 24 commands in a chain, errors were large even for the more successful models. Good performance on one change of command does not establish long-horizon transfer.

All 4,608 planned fits completed on the first attempt with 4,299 ID passes. All 89,653,248 saved prediction positions including masks replayed exactly. Of 352 primary comparisons, 286 met the qualification rule, 76 favored the candidate, one favored the control and 275 gave no decision. In 75 the extra gain over ID also passed. The family of 724 tests includes the margins and drift comparisons. The 144 pilot trials are separate.

At width 32, direct Liquid used 21,745 parameters and the controller version 21,882. The median single-thread training times were 1.46 and 2.22 seconds. Field alone used .82 seconds. Median single-example latencies were .209, .485 and .202 ms respectively. Forward matrix counts were 171,008, 173,568 and 2,304 operations per example. These counts exclude elementwise and trigonometric work. The training times include different controller and solver costs, and the CPU measurements do not predict GPU throughput.

### Giving the controller just one command

[Interventions](planar_context.md) · [Comparison family](planar_context_replication.md) · [Panel means](../results/sweeps/planar_context_replication/means.csv) · [Tests](../results/sweeps/planar_context_replication/contrasts.csv) · [Paired changes](../results/sweeps/planar_context_replication/contrast_seeds.csv)

The controller in these experiments has only ever seen one command repeated in training. For a mixed sequence, we can run it once with A throughout and once with B throughout. At each token select the correction corresponding to the current command. Keep the original positions, start and intervals in those two controller inputs. The physical state **continues along the true sequence**. This doubles the number of controller sequences that must be computed, though both can run together. Causality means no future control is required.

This intervention preserves every held-command prediction. On the pilot it changed Switch little. Across 32 independent draws it often helped. Over the 512 trained controllers on the Oblique systems, the ordinary arithmetic mean of individual Switch RMSEs fell from .3894 to .2799. On the 512 Unit fits it went from .2054 to .2031. These descriptive averages give each fit equal weight. The registered tests below use per-draw pooling instead.

| Controller | Full Switch | Held Switch | Draws improved | Reduction and marginal 95% interval | Adjusted probability |
| --- | ---: | ---: | ---: | --- | ---: |
| SwiGLU | .320 | .264 | 30/32 | .056 [.037, .075] | .000139 |
| GRU | .336 | .270 | 30/32 | .066 [.042, .089] | .000139 |
| Liquid | .327 | .262 | 29/32 | .066 [.041, .091] | .00140 |
| Shear | .330 | .270 | 26/32 | .060 [.039, .082] | .264 |

The four rows use all eight systems. Despite comparable magnitudes, the last misses the adjusted sign rule. On Oblique alone, Liquid also misses with 27/32 wins and adjusted probability .0573. Across all panels and controllers, Held won 12 of 44 Switch comparisons against Full, with no losses. All twelve met the extra-over-ID test. Dropping all controller corrections or replacing them by a training mean could spoil ID, especially with Oblique drift. Full won 19 Switch comparisons against the mean correction and three against removal. Of 132 Switch comparisons including all three interventions, 79 qualified on every draw. The 660-test family includes long paths and subdivision consistency. We saved and replayed 4,096 evaluations from the 1,024 fitted controllers.

### Removing the controller after fitting

[Procedure](planar_phase.md) · [Registered comparisons](planar_phase_replication.md) · [Forecasts by panel](../results/sweeps/planar_phase_replication/means.csv) · [Tests](../results/sweeps/planar_phase_replication/contrasts.csv) · [Draws](../results/sweeps/planar_phase_replication/contrast_seeds.csv)

A flexible controller can compensate for an incorrect drift and sensor phase over a narrow time range. To check this, use its vector corrections on the first 2,048 training inputs. No additional reading is needed. Regress total correction against an intercept and time under each command. Fold the two slopes into the respective drifts and translate the fitted sensor by the intercept. Drop the entire controller. This Joint rule costs the same as Field at prediction, with the extra cost of fitting the controller and extracting its corrections.

![Estimated drift and phase errors before and after removing the controller, and changes in forecast error](../results/sweeps/planar_phase.png)

The regression explained .880 of the variation in integrated corrections on average for the 512 Oblique fits and .114 on Unit. Using the simulator just for scoring, the corrections reduced estimated drift error significantly under the full rule in **41 of 44** comparisons and phase error in **44 of 44**. For Liquid pooled across both drifts, the error of the mean velocities fell from .0901 to .0254 and the RMS sensor phase discrepancy from .1360 to .0568 turns. Neither diagnostic uses the prediction qualification gate.

Joint improved over the full controller in 30 qualified comparisons on Short, 28 on Long and 29 on Chain, with no reverse decisions on these endpoints. On Switch there were 19 reverse decisions and no positive ones in that pairing. Twenty-five Joint fits on Oblique failed ID. The example at right in the figure uses Unit with no disqualifications. Across the eight baselines 169 of the 352 panels per prediction endpoint qualified. The 1,848 tests also include the two parameter diagnostics. All 7,168 predictions by model and version and 1,024 diagnostic records replayed exactly. These are new evaluations using already trained models, with no new training seeds.

### Fitting the same 106 parameters from the same labels

[Pilot](planar_recovery.md) · [32-draw protocol](planar_recovery_replication.md) · [Means](../results/sweeps/planar_recovery_replication/means.csv) · [Tests](../results/sweeps/planar_recovery_replication/contrasts.csv) · [Every pair](../results/sweeps/planar_recovery_replication/contrast_seeds.csv)

We tested a different estimator in the exact same physical models. Use [integration against time weights](readout_maps.md) to solve for a two-band velocity field from the final readings. The results can be [copied](../scripts/planar_weights.py) into Field or Refined by a change of basis. Fit the last six sensor weights by linear regression on the endpoints predicted by that solver on the training bank. This still gets exactly one scalar per training sequence. No position after the start appears in either regression. Training the same 106 parameters by AdamW remains a separate control.

Wide instead [fits the short displacement](readout_shared.md) on a larger basis, through four frequencies in both directions. It stores maps at 65 times and has a more general 25-coefficient sensor. Field4 estimates velocity through two, uses a wider map for execution and fits the same 25-parameter sensor. Added noise perturbs **training measurements only**. There are no new sequence models trained on this noisy bank.

![Switch changes on eight systems under the two training methods and two noise levels](../results/sweeps/planar_recovery.png)

| Predictor | ID, clean | Switch, clean | Chain, clean | ID, noisy | Switch, noisy | Chain, noisy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local inversion | .0563 | .0568 | .195 | .1488 | .1618 | .737 |
| Shared through two | .0625 | .0649 | .254 | .1578 | .1468 | .930 |
| Wide | .0153 | **.0172** | **.095** | .1610 | .1795 | .961 |
| Field4 | .0492 | .0508 | .194 | .0710 | .0712 | **.423** |
| Inferred Field | .0990 | .0910 | .308 | .1131 | .1027 | .463 |
| Inferred Refined | .0526 | .0501 | .191 | .0784 | **.0703** | .423 |

Means pool the eight systems by RMS within draw, then average over the 32 draws. In the noisy Chain column Field4 and Refined differ by less than .001. Only Switch and its difference beyond ID have paired hypothesis tests here.

* Using inferred coefficients in Refined instead of fitting by AdamW gave .0501 versus .2866 pooled Switch error. All 32 differences favored inference, but one draw missed ID for AdamW, so **the pooled comparison does not qualify**. Seven panels qualified, including six single systems. Inference won in all seven, including the gain over ID. For Unit pooled the gain was .1590 [.1471, .1708]. Field gave the same seven wins. On Euler and Frozen the training fit won two panels apiece, with no wins for inference. A poor integrator can need different coefficients.
* The two high-frequency families favored Wide on clean data. Cells and Coupled favored Refined. Clean Wide beat inferred Refined by .0330 [.0310, .0349] pooled and lost to it by .1093 [.0996, .1189] after adding noise of standard deviation .1. Each direction held on all 32 pooled draws with adjusted probability $4.10\times10^{-7}$. Only the noisy difference cleared the extra-over-ID requirement on the pooled panel. The sign change is descriptive. There was no registered interaction test here.
* Wide and inferred Refined both beat the original Liquid, GRU and their two field controllers on all 11 panels with clean measurements, including the gain beyond ID. For inferred Refined versus the Liquid controller the pooled gain was .2773 [.2341, .3205]. The improvement here comes with a stronger physical assumption and a different estimation procedure. Nothing in that comparison singles out a recurrent cell.

All 9,216 solver evaluations replayed exactly, along with the intermediate arrays. 4,100 clean and 4,094 noisy estimates passed ID out of 4,608 each. The 880-test family gave 369 qualified Switch comparisons out of 440, 263 forward decisions, 49 reverse and 128 undecided. In 150 the gain beyond ID also passed with the same sign. The median time to form projections for all 16 banks in a draw was .746 seconds using shared factors on one CPU thread. Wide fitting then took a median .302 seconds per estimate. Loading and calibrating Refined took .083 seconds *after* estimating the field. The fixed number of steps, unequal numerical costs and priors all matter in these comparisons.

### Hiding the switch inside a direct Transformer

[Eight definitions](readout_routing.md) · [Test family](readout_routing_replication.md) · [Simple motions](../results/sweeps/readout_replication_routing/means.csv) · [Planar motions](../results/sweeps/planar_replication_routing/means.csv) · [All comparisons](../results/sweeps/routing_contrasts.csv) · [Draws](../results/sweeps/routing_seeds.csv)

Can we use the [controller intervention](#giving-the-controller-just-one-command) inside an ordinary Transformer? We took 4,672 saved models and ran each under eight rules. In addition to the true sequence, we can run a version held at A and one held at B. At each step choose the held residual corresponding to the current command. **Cell** routes these selected vectors through the last sublayer while keeping the actual mixed-command residual for the skip connection. **Hidden** sums the increments along the selected held hidden trajectories, then evaluates the original head. The methods have additional inference cost. They preserve the original held-command behavior by construction. All 37,376 evaluations replayed exactly, including checks against the original ID, Short and Long values and every unmodified prediction.

| Systems | Pairs against unchanged | Better | Worse | Pairs against zero | Better | Worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ten simple, 24 draws | 588 | 4 | 44 | 672 | 96 | 576 |
| Eight planar, 32 draws | 539 | 0 | 0 | 616 | 0 | 593 |

All 2,415 comparisons qualified. One Holm correction includes both studies and both columns of reference models. Cases missing from the decision counts did not reach all statistical and practical criteria.

* **All four gains** were from Cell on Slow, where speeds and amplitudes are divided by four. The gains belonged to Shear, Translation, Left and Parallel. On Shear, Switch error fell from .480 to .401, with 23/24 wins, marginal 95% interval [.055, .101] for the gain, and adjusted probability .00323. On that panel every method including Base beat zero. On each other simple panel every method lost to zero.
* **No intervention rescued Planar.** All 616 means were worse than zero. The most favorable mean across the eight systems was Shear with Hidden at 1.213 versus .937 for zero. Its gain over ordinary Shear of .0405 [.0305, .0505] with 29/32 wins and adjusted probability .00296 missed the registered 10% threshold. The Liquid Cell intervention changed the mean from 1.254 to 1.253, with 15/32 wins. These statements concern these seven modifications of each fitted model. They do not exclude other ways of using the held trajectories.

### Keeping the recurrent state orthogonal

[Calibration equations and pilot](unitary_pilot.md) · [Replication](unitary_replication.md) · [Means](../results/sweeps/unitary_replication/means.csv) · [Individual scores](../results/sweeps/unitary_replication) · [Contrasts](../results/sweeps/unitary_replication/contrasts.csv) · [Draws](../results/sweeps/unitary_replication/contrast_seeds.csv)

How far can a linear recurrence get with only final readings from constant commands? Use the same eight planar systems, 32 draws and fitted time integrals as [the recovery study](#fitting-the-same-106-parameters-from-the-same-labels). Keep an 81-dimensional state initialized at Fourier features of the observed starting point. Every token right-multiplies this row by a learned orthogonal matrix $\exp(tG_a)$ associated with its command. A general skew matrix fixing the constant feature has 3,160 parameters per command. **Fluid** ties many entries together using a single divergence-free velocity field. **Field** estimates an unrestricted field, then takes the skew part of its action. The number after either name is the largest frequency per axis in the shared velocity. Linear reads the resulting state through a fitted linear map. End extracts a position at the end and rebuilds its features for reading. Refresh also rebuilds those features between tokens.

![Comparison of reading the linear state and rebuilding it once or repeatedly](../results/sweeps/unitary_forecasts.png)

| Generator and readout | Clean ID | Switch | Chain | Noisy ID | Switch | Chain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Free Linear | .281 | .692 | 1.128 | .313 | .718 | 1.141 |
| Diagonal Linear | .261 | .319 | .820 | .261 | .318 | .821 |
| Fluid4 Linear | .068 | .089 | .420 | .075 | .096 | .469 |
| Field2 Linear | .087 | .108 | .443 | .105 | .122 | .532 |
| Field2 End | .056 | .061 | .425 | .075 | .078 | .519 |
| Field2 Refresh | .055 | .056 | .223 | .074 | .074 | .429 |
| Field4 Linear | .083 | .103 | .412 | .202 | .206 | .618 |
| Field4 End | .041 | .046 | .397 | .141 | .130 | .613 |
| Field4 Refresh | .037 | .038 | .160 | .114 | .119 | .482 |

Means of the 32 per-draw RMS aggregates. Noisy adds Gaussian training noise of standard deviation .1 and keeps clean evaluation. Complete ID qualification covers every table entry except Free, Diagonal and the noisy Field4 Linear and End. The ID gate requires less than half the zero predictor's RMSE on each system. Keep all draws in descriptive results.

* **A smaller matrix family learned much more from these data.** Fluid4 Linear beat Free Linear on all 32 pooled clean draws. Only 11/32 jointly passed ID so the pooled test did not qualify. It cleared the full rule in five individual system panels and the pooled Unit panel. These were the six fully qualified panels. The median rank of the Free solve on the first command was 604 out of 3,160. Eight integral columns cannot constrain every plane. The median fitted equation residual was actually smaller for Free (.0127) than Fluid4 (.0437). With clean labels Fluid4 Linear beat the original GRU and Liquid Transformers and both field controllers on Switch and Chain in each of 11 panels. Against the Liquid controller the pooled Switch gain was .239 with marginal 95% interval [.196, .282], adjusted probability $1.35\times10^{-6}$. These comparisons include different physical assumptions and estimation procedures.
* **Reading the same recurrent state differently mattered.** On clean Field4, End gained .0575 [.0547, .0602] on Switch over Linear. It passed on all 11 panels and the pooled improvement beyond ID also passed. Chain improved by .0142, below the pooled practical threshold. Dividing by a transported constant in Ratio helped on Switch but gave Chain .735. Its noisy version clipped 272 of 65,536 Switch denominators at .2.
* **Feedback helped most on Chain.** Rebuilding at each token in Field4 gained .237 [.223, .251] on clean Chain over End, winning all draws and passing on every panel. Its .00775 Switch gain [.00545, .01005] also passed pooled, with 30/32 wins. The extra-over-ID criterion failed there. There was a cost. Subdividing the same commands changed the resulting predictions by .0232 RMS on average. All versions with linear transitions agreed to below $9.45\times10^{-14}$ RMS. Noise reversed which bandwidth won on Switch under Refresh. Field4 gained .0178 clean and lost .0453 noisy against Field2. The reversal is descriptive. Under both noise conditions rebuilding each step with Free produced **zero** fully qualified draws.
* **The earlier benchmarks remain competitive.** With clean readings Field4 Refresh lost to Wide on all 32 pooled draws, with Switch disadvantage .0208. Noisy, it won all 32 with gain .0601. Using the same estimated velocity as the earlier inferred Refined model, Reference Refresh lost all 32 pooled Switch comparisons at both noise levels. Those means missed the 10% criterion. Clean Wide (.0172) and noisy inferred Refined (.0703) remain strong pooled baselines.

All 13,824 cases replayed exactly except elapsed time. 12,857 passed ID individually. In the 2,904-test family, 762 of 968 Switch comparisons qualified, 322 favored the listed candidate, 116 its control, and 211 also passed in the same direction beyond ID. Of 968 Chain comparisons, 281 favored the candidate and 107 the control. For clean Fluid4 the median solve took .016 seconds on one CPU thread, generating all state banks .157 seconds, and fitting and applying the Linear read .010 seconds. These reuse the earlier response projection. The figure separates the direct effect on the forecast from the qualification check. The [order criterion](switch_orders.md) examines what could remain unidentifiable even if that projection were perfect.

### Seven or eight tokens for the same observation

[Design](retiming_pilot.md) · [Replication](retiming_replication.md) · [Means](../results/sweeps/retiming_replication/means.csv) · [Paired checks](../results/sweeps/retiming_replication_checks/checks.csv) · [Tests](../results/sweeps/retiming_replication/contrasts.csv) · [Draws](../results/sweeps/retiming_replication/contrast_seeds.csv)

Hold a single command for time $T$ and measure the scalar at the end. Keep the same 32,768 measurements in the same order, but encode the time differently during training. Half always use four equal steps. For the remaining half use **Fixed** with the same four steps, **Jitter** with four unequal steps, **Even** with two or six, or **Adjacent** with three or five. The last three policies have identical multisets of step durations per command. Every test below starts at a new point. ID, Seven and Eight all use **exactly the same physical input and target** on the test side. ID uses four equal steps. Seven uses six equal and one double, in random order. Eight uses eight equal steps.

![Agreement of two fitted models and the opposite changes in seven- and eight-token error](../results/sweeps/retiming.png)

**A case where no amount of optimization can distinguish the two solutions.** Kick learns a constant velocity and a displacement per token under each command. Shifted has an extra half turn per token on one coordinate. Both can represent the same functions by changing the learned displacement. A whole turn vanishes exactly. With exclusively even training lengths their weights, losses, gradient norms and predictions at every tested even length were identical in **432 of 432** pairs. Yet on Seven the Even models had .322 and 1.452 pooled RMSE. Only 7 of 24 draws passed ID on all six systems in both fits. The left panel shows all 144 individual systems for this policy. Their simple averages were .280 and 1.450. In the six fully qualified panels across all four policies, Kick beat Shifted, including the improvement beyond ID.

The Adjacent policy removed the bitwise match in all 144 pairs and exposed a different problem. **Every** Shifted fit there failed ID. Identifiability of the translation model at the population level gives no assurance of finding good weights. The nonlinear systems can also violate the translation assumption.

| Direct Transformer | Seven after Even | Seven after Adjacent | Eight after Even | Eight after Adjacent | Change in Adjacent advantage [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | .331 | .389 | .909 | .414 | .553 [.530, .576] |
| GRU | .347 | .413 | .869 | .455 | .479 [.464, .494] |
| Liquid | .346 | .399 | .885 | .462 | .477 [.461, .494] |
| Shear | .313 | .347 | .717 | .375 | .376 [.357, .395] |

RMS across six systems within each draw, then the mean of 24 draws. Change is the reduction in error from Even to Adjacent at Eight minus that reduction at Seven. All four changes were positive on all 24 draws, with Holm-adjusted probability .000639 each. The same direction passed on **all 24** combinations of these four models and six panels. At Seven alone Even won 12 of those 24 comparisons, including the first three pooled rows in the table. The pooled Shear gain missed the relative 10% threshold. At Eight Adjacent won all 24. The degree of variation in token count and the joint distribution of adjacent steps also change between these training designs. These tests do not isolate parity as the sole cause.

* **Timing variation helped even without varying the count.** Jitter beat Fixed on Seven in all 24 direct comparisons, including the gain beyond ID. Pooled Liquid changed from .837 to .366, with ID changing from .094 to .149. None of those 24 comparisons gave a decision on Switch. Every direct model's pooled Switch mean was worse than predicting zero (.940).
* **The physical recurrence made a larger difference than the Transformer variant.** In all 96 tests on Seven, the Transformer used to control a learned velocity field beat the corresponding direct model, also beyond ID. All 96 passed on Eight and Switch too. Pooled Liquid after Even went from .346 to .128 on Seven and from 1.234 to .329 on Switch. Across the 48 direct comparisons of Liquid with SwiGLU or GRU and 72 comparisons of the Liquid controller with other Transformer controllers, **none** passed on Seven or Switch. Direct Liquid lost once on Eight, against SwiGLU on Unit after Adjacent.
* **History had no clear Switch advantage here.** Clock uses a 122-parameter physical predictor with corrections depending only on command and duration. On Even it gave .278 pooled Switch error, versus .319 to .329 for the four controllers with 21,882 to 21,962 parameters. Of 96 comparisons against Clock, 72 qualified. Controllers won 17 on Seven, none on Switch, and 11 on Long. One controller change between Seven and Eight passed the interaction test, GRU on Linear at .0202. The pooled changes were only .0105 to .0147 and none passed.

All 8,064 first attempts completed and 7,663 passed ID individually. The 187,858,944 stored values replayed exactly. In the family of 5,364 paired tests, 813 of 1,056 comparisons per ordinary endpoint qualified. On Seven 322 favored the candidate, 20 favored the control and 287 also passed in the same direction beyond ID. Of the 84 interactions, 60 qualified, 25 passed forward and two in reverse. The reverse decisions were for Kick on Linear and Vortices. No additional simulator readings were used to change training policy.

## Choosing the next measurement

[Question and systems](switch_acquisition.md) · [32-draw protocol](switch_acquisition_replication.md) · [Measurements](../results/sweeps/switch_acquisition_replication) · [Means](../results/sweeps/switch_acquisition_replication/means.csv) · [Decisions](../results/sweeps/switch_acquisition_replication/contrasts.csv) · [Each contrast on each draw](../results/sweeps/switch_acquisition_replication/contrast_seeds.csv)

A command has one common duration during training. The experimenter can choose the order, the initial vector and the number of repeats. Each reading returns one final scalar plus independent noise of standard deviation .1. How many **different settings** should split a fixed budget? One setting is one word at one starting direction. The [theory](switch_active.md) gives a worst-case count of 52 for a four-dimensional contraction model with three commands and a free sensor. The theory concerns identification and stability up to a constant. It leaves the ranking of noisy procedures open.

**Active Full** chooses what to measure by selecting the next parent word whose estimated column adds the most to the current span. **Fork** always uses the root and its three one-step extensions as parents. **Path** follows a single branch. Each uses 52 scalar settings. **Complete** uses all 40 parents up to three additional steps for 484 settings. The four Full methods use the same two regression problems and allow damping. Every noisy design uses every observation in the budget, with even replication up to rounding. There is one extra terminal token on the ordinary systems. The Grid systems allow a zero-length root.

![RMSE by number of noisy readings, with a reversal at the shorter measurement duration](../results/sweeps/switch_acquisition.png)

**Results with 32,768 readings at unit duration** follow. Probe uses time 1.25 per command on the target order. The entries are mean RMSE over 32 draws after pooling the two systems in each panel by RMS. Repeat tests fresh directions on the measured words, so its distribution depends on the design. Chain and Far average analytically over $6^{27}$ and $6^{81}$ sequences, allowing three commands at times .37 and 1.49. All five panels are development examples.

| Estimator | Sign | Damping | Grid Sign | Grid Damping | Dense |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fork Full | .57593 | .42858 | .11335 | .01020 | .04295 |
| Path Full | .46980 | .44027 | .09567 | .01094 | .09394 |
| Complete Full | .01564 | .02748 | .01390 | .00489 | .01456 |
| Active Full | .01186 | .01381 | .00983 | .00492 | .02072 |
| Weighted, same readings as Active | .01396 | .01671 | .02516 | .00630 | .02216 |
| Active Skew, same readings as Active | .00668 | .19049 | .00798 | .82446† | .12477 |
| Rotation, 22 settings | .00904 | .28498 | .00822 | .82558† | .15271 |
| Active Full, Repeat | .00851 | .00846 | .00668 | .00340 | .00659 |
| Active Full, Chain | .09248 | .08613 | .53148 | .00018 | .08760 |
| Active Full, Far | .24619 | .20404 | 1.03007 | <.00001 | .19682 |

† Failed the Repeat gate. Grid Damping decays strongly with duration. Its small long-run errors can reflect vanishing targets.

* **Order choice.** Over Fork, Active Full gained .5641 on Sign with marginal paired 95% interval [.4750, .6532] and .4148 on Damping [.3462, .4833]. Each difference favored the adaptive design on 32/32 draws, Holm-adjusted probability $2.91\times10^{-6}$ across 6,240 tests. Both also beat Path and improved beyond Repeat. Compared with Dense, the gain over Fork was .5418 larger on Sign and .3925 larger on Damping. No comparison of Active Full against Complete Full on Probe cleared the decision rule at this budget and step.
* **A reversal.** At 4,840 observations with training time .35, Active Full beat Complete on Sign, .3034 versus .4186. Complete beat Active Full on Dense, .1785 versus .2856. Each direction held in 30/32 draws and cleared the full rule. The difference of the improvements, .2224 [.1853, .2595], passed the registered interaction test, adjusted probability .0000722. At the same budget and unit time Active Full beat Complete on Sign and Grid Sign. The advantage of asking fewer distinct questions depends on what the dynamics hide.
* **Clock choice.** At all three noisy budgets in all five panels, Active Full at unit time beat the same procedure at .35 on Probe and beyond Repeat. Only seven of those 15 differences passed on Far. Even for the same number of scalar observations, changing the clock changes elapsed time and the signal available in each one.
* **Prior.** Allowing only rotations helped Active Skew on Sign by .00518 [.00395, .00641] with 32,768 readings at unit time. On Damping it cost .1767 [.1612, .1921]. Using 22 rather than 52 settings with a skew constraint gave no Probe decision on Sign against Active Skew at any noisy setting. The weighted fit used in the theorem did worse than the direct fit on Grid Sign at all three unit-time budgets. No noisy Probe comparison of those two favored Weighted.
* **What remains invisible.** For Active Full at the largest budget and unit time, the first three hidden pairs beat the common-prediction floor on Probe. Grid Damping had a floor of only .0000252. Active Full exceeded it by .00490 [.00413, .00566]. Even on the unit-duration test its predictions separated the worlds by just .00000125 in half-distance, versus .0000120 for the targets. On Grid Sign that same statistic was .01936 versus .01830, yet Far error exceeded one. Recovering the short answer need not preserve phase at long times.

With exact readings the largest Probe error in the 640 estimates per method was below $4.3\times10^{-12}$ for each of Active Full, Weighted and Complete Full. These use unequal total counts. The fixed fork and path left errors on noiseless data. Median simulation times at 32,768 readings on the unit clock were .48 ms to measure Active Full and 6.30 ms to fit it, versus 2.14 and 8.93 ms for Complete Full on a single CPU thread. This excludes any cost of physically running a system or communicating between rounds.

### Reproduction and failed attempts

The pilot at 57649 had a low-bit replay discrepancy caused by randomized norm estimation in the matrix logarithm. The [full comparison](../results/sweeps/switch_acquisition_precision/changes.csv) against its seeded rerun changed 1,106 of 5,015,213 array entries by at most $1.41\times10^{-14}$. No qualification or query changed. The pilot was excluded from the 32 fresh draws. Their log computations are seeded and every non-timing value replayed.

Four Path Full estimates reached the 100,000-step cap on nearly singular input matrices. Both members of Grid Sign at 4,840 readings, unit time, on 57717 and of Damping at 32,768, .35, on 57719. The [first attempt](switch_acquisition_continuation.md) and [paired recovery](switch_acquisition_pairs.md) reports describe the fixed-penalty restart. Both [complete draws](../results/sweeps/switch_acquisition_pairs) passed the original solver tolerance and reproduced all 2,538 earlier raw archives byte for byte. All four solver stops count as failures for comparison eligibility. They remain in means. Of 25,600 scores, 24,082 passed Repeat and 24,078 also qualified on the first attempt. We retained 12,800 acquisition transcripts with 122,318,080 scalar replies, reusing random draws for pairing, and 51,200 paired decompositions.

Of 1,170 paired Probe tests, 1,063 qualified fully. The candidate won 381 and lost 55. In 345 the difference beyond Repeat passed in the same direction. The full family includes the other metrics, the four floor comparisons per setting and the contrasts against Dense. The methods within a draw share one random input. Neither the number of recorded readings nor the number of forecast sequences is the inference sample size.

## When the missing pattern first appears

[Design](motifs_pilot.md) · [Replication](motifs_replication.md) · [15 architectures](../motifs/models.py) · [All 8,640 fits](../results/sweeps/motifs_replication/report/trials.csv) · [Means](../results/sweeps/motifs_replication/means.csv) · [Paired tests](../results/sweeps/motifs_replication/contrasts.csv) · [All paired changes](../results/sweeps/motifs_replication/contrast_seeds.csv) · [2,880 equality checks](../results/sweeps/motifs_replication_checks/checks.csv)

Take one measurement after nine commands. What can it tell us about the answer after three or four commands? Each fit gets a **single order** of commands, repeated with 32,768 different starting states and durations. For each alternative order we hold fixed the counts of letters, counts of adjacent pairs, endpoints, starting states, durations by command and occurrence, and training seed.

| Name | Order | What changes in the available information |
| --- | --- | --- |
| Two | ABACBCBAC | Contains every two-letter change, misses CAB |
| Three | ABACBACBC | Contains every three-letter pattern without adjacent repeats, misses CABA |
| Four | ABCBACBAC | Contains every four-letter pattern without adjacent repeats |

Containment is by subsequence. A hidden choice of rotation sign can affect a reading only when C, A and B occur in that order. A separate pair of systems differs by damping that can be measured only when C, A, B and A occur in that order. The Probe is that short sequence with durations between 1 and 1.55. Each of the 32 draws changes the physical law, coordinates, observations and training randomness. The Dense panel uses two general systems, one rotating and one dissipative, with the same two probes. Within a panel, pool squared error over the two systems and take the square root **before** averaging over draws. All are development tests.

![Mean errors by order and method](../results/sweeps/motifs_fit.png)

For the [physical model](switch_orders.md), positive intervals of durations and varied starts suffice in the population whenever the order covers all required patterns. [Integrating the suffix covariance](switch_instance.md) gives the more specific answer for these draws. On Sign, Two leaves a two-dimensional rotation plane unobserved. On Damping, both Two and Three leave one direction unobserved. The corresponding subspaces become fully visible at the indicated change of order. Both Dense systems already have full ranks at Two on all draws.

On the blind orders the two possible labels for every training record coincide exactly. In **all 1,440** paired neural fits the resulting weights, numerical training histories apart from time, and predictions on shared records agreed bit for bit. Each check differed in all 1,440 exposed pairs. For any predictor forced to give the same answer in two worlds, half the RMS separation of the targets is an exact lower bound on pooled RMSE. The mean blind bounds are .6187 for Sign and .2003 for Damping. A predictor with access to both targets could attain these bounds by predicting the midpoint.

### What changed for the Transformers?

All 15 architectures used 512 AdamW updates at batch size 64. The loss has 294,912 slots and only 32,768 nontrivial scalar labels. For brevity the table shows the order with the most coverage. A star includes at least one fit whose ID error was at least half the error of predicting zero. This disqualifies a comparison under the locked rule. All runs stay in the means.

| Model on Four | Parameters | ID on Sign | Probe on Sign | Probe on Damping | Probe on Dense |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero | 0 | — | 1.006 | .909 | .896 |
| SwiGLU | 21,697 | .216 | 1.352 | 1.183 | 1.303* |
| GRU | 21,729 | .214 | 1.311 | 1.147 | 1.243 |
| Liquid | 21,649 | .222 | 1.340 | 1.134 | 1.247* |
| Read Liquid | 21,620 | .148 | 1.607 | 1.592 | 1.542 |
| Full | 52 | .208 | .580 | .385 | .663* |
| Full, integrated equations | 52 | .013 | .014 | .017 | .025 |

For the original liquid sublayer, **none of 18** comparisons with the GRU or SwiGLU sublayer on Probe met the decision rule. Twelve fully qualified. Each direct Transformer and each version constrained to be linear in the start had a higher mean Probe error than predicting zero on all nine combinations of panel and order. Read Liquid improved mean ID error on all nine and worsened Probe on all nine. The small Full cell with the correct motion family did much better on Probe. It still struggled, particularly when it needed to learn damping. The standalone GRU and the model that ignores duration each passed ID on just two of 576 fits.

Median single-thread CPU training times were 2.08 seconds for SwiGLU, 2.48 for GRU, 2.61 for Liquid and 1.13 for Full. The 8,640 gradient fits all completed on their first attempt and 7,391 passed ID. Replay matched all 194,641,920 forecast entries. In the 1,554-test Holm family, 212 of 333 Probe contrasts qualified. There were 63 wins and 16 losses for the designated candidates. Of those decisions 76 also passed after subtracting the change in ID error.

## Fitting the generators from integrated equations

[Estimation argument](switch_fit.md) · [Estimator and controls](motifs_recovery.md) · [Replication](motifs_recovery_replication.md) · [Means](../results/sweeps/motifs_recovery_replication/means.csv) · [Contrasts](../results/sweeps/motifs_recovery_replication/contrasts.csv) · [Thresholds](../results/sweeps/motifs_recovery_replication/thresholds.csv) · [Per-draw interaction](../results/sweeps/motifs_recovery_replication/threshold_seeds.csv) · [Per-draw contrasts](../results/sweeps/motifs_recovery_replication/contrast_seeds.csv)

Keep the same 32,768 readings. Integrate the evolution equations against smooth test functions, transferring derivatives onto the known functions. Fit each matrix by bounded linear regression after removing the estimated effect of earlier commands. Use half of the observations to estimate a polynomial correction for the other half, then swap. The correction reduces the variance of the integrals. The final predictor uses just three matrices and a sensor. During fitting the procedure uses auxiliary regressions with 880 coefficients, double precision and known bounds on the sensor and matrices. This comparison holds the deployment form and training records fixed. Compute, parameter constraints, precision and objectives differ.

| Full integral fit, mean Probe RMSE | Two | Three | Four | Where is the large drop? |
| --- | ---: | ---: | ---: | --- |
| Sign | .7545 | .0125 | .0138 | Two to Three |
| Damping | .2747 | .2893 | .0169 | Three to Four |
| Dense | .0284 | .0253 | .0249 | Neither |
| Sign, training noise .1 | .7597 | .0365 | .0387 | Two to Three |
| Damping, training noise .1 | .2937 | .2968 | .0400 | Three to Four |
| Dense, training noise .1 | .0482 | .0494 | .0450 | Neither |

With the original readings the drop on Sign was .7421 with marginal paired 95% interval [.6970, .7871]. On Damping it was .2725 [.2480, .2969]. Each held on all 32 draws, each passed after subtracting the improvement on ID, and neither adjacent step on Dense passed. Adding training noise left reductions of .7233 and .2569, again on every draw. After training on Four, changing from gradient Full to the integral fit reduced Probe RMSE by .5658 [.5033, .6284] on Sign and by .3679 [.3260, .4098] on Damping. Both passed beyond the improvement in ID. The corresponding comparison on Dense fell one draw short of qualification, despite a gain in all 32.

The longer test concatenates three shuffled nine-token blocks. On this 27-token Chain with Four training, the Full integral errors were .070, .055 and .078 in the same panel order. Gradient Full had 1.088, .892 and .843. For Liquid they were 1.163, 1.100 and .902. With the added observation noise the integral errors rose to .207, .128 and .132. Assuming pure rotation helped Sign, with .0036 on Probe in Four. That assumption excluded actual damping and left .2505 there, worse than the blind reference on all 32 draws.

![Changes in probe error at the two information thresholds](../results/sweeps/motifs_effect.png)

For the interaction, subtract the later drop from the earlier one on Sign and do the reverse on Damping. Sum these two differences. The result was 1.031 [.958, 1.103] with the integral fit, .985 [.892, 1.078] with noisy integral fitting, .285 [.205, .365] with gradient Full and .015 [−.125, .155] with Liquid. The first three passed, with 32, 32 and 29 wins. Liquid had 15. A positive interaction on its own can be driven by one system. Test each component and the absolute levels as well.

Of 45 comparisons between an exposed gradient fit and its corresponding blind bound, none beat the bound, 31 were worse, seven were undecided and seven failed qualification. The Full integral fit beat the bound for Sign in Three and Four and for Damping in Four, in every draw both with and without added noise. This demonstrates predictive use of information absent from the blind experiments.

All 9,216 scores and 3,072 two-world decompositions replayed. Of these scores 9,106 passed ID. Median moment computation was .91 seconds **shared** across all label columns within one draw and order. The median Full control fit was .077 seconds for the matrix solves. Forecasting and auxiliary checks are separate. In the 2,264-test Holm family 323 of 432 ordinary Probe pairs qualified, with 140 candidate wins, 19 losses and 102 same-direction decisions beyond ID. Fifteen of 24 fully qualified interaction tests passed, out of 31 attempted. All paired intervals are marginal and all comparisons reuse the same 32 draws.

## What another optimizer can do

[Pilot](motifs_gauss.md) · [Comparison rules](motifs_gauss_replication.md) · [All panel means](../results/sweeps/motifs_gauss_replication/means.csv) · [Exposed draws](../results/sweeps/motifs_gauss_replication/exposed.csv) · [Contrasts](../results/sweeps/motifs_gauss_replication/contrasts.csv) · [Paired values](../results/sweeps/motifs_gauss_replication/contrast_seeds.csv) · [Threshold changes](../results/sweeps/motifs_gauss_replication/thresholds.csv)

The integral comparison leaves an alternative explanation. The 52-parameter model may be straightforward to fit by ordinary prediction loss given a sufficiently effective optimizer. We took a damped Gauss–Newton step on each of 128 batches of 256 consecutive records from the same observation banks. The last matrix-based method can consume the records once. Constructing an update and checking acceptance both use the current batch.

**Full** uses the original learned skew entries and triangular damping factors. **Direct** takes a step on the matrix entries themselves and projects onto the dissipative cone. Both learn the four sensor entries. Both impose the same physical bounds used by integral fitting. The initial physical models match. The test-time PyTorch implementations can be identical. Even a singular positive semidefinite damping matrix has a lower triangular square root, computed here by symmetric eigendecomposition and QR.

We checked the fitting derivatives against central differences and automatic differentiation. We also copied the integral results into the original models and verified them on **all** development queries. Across 8,640 new fits and 2,304 copies, the largest prediction difference between the original PyTorch class and an independent matrix exponential calculation was below $1.78\times10^{-14}$ in double precision and $6.67\times10^{-6}$ in single precision. All 10,944 scores passed ID. All blinded pairs passed parameter and prediction equality checks. The four workers initially lacked a common output directory. [All 1,368 initial raw arrays](../results/sweeps/motifs_gauss_replication/initial_arrays.json) on the first four draws were preserved and the replacement files agreed byte for byte. All 32 draws and the pilot then replayed exactly.

### The clean result

Changing the optimizer and the training bounds nearly erased the earlier errors where information was available. For example on Four, replacing AdamW by Cold Full reduced Probe error on Sign by .580 [.517, .642] and on Damping by .385 [.343, .426]. These reductions passed on all 32 draws, and after subtracting the ID gain. The median training time for this pass on one CPU thread was .226 seconds for Full and .223 for Direct, excluding separate scoring. The original AdamW run used smaller batches, more parameter updates, single precision and automatic differentiation. This is a comparison at fixed scalar labels, with different computational procedures.

| Cold Direct, mean Probe RMSE | Two | Three | Four |
| --- | ---: | ---: | ---: |
| Sign | .661 | $2.52\times10^{-8}$ | $2.55\times10^{-8}$ |
| Damping | .231 | .217 | $2.37\times10^{-8}$ |
| Dense | $2.92\times10^{-8}$ | $2.97\times10^{-8}$ | $2.73\times10^{-8}$ |
| Sign, noise .1 | .650 | .0368 | .0386 |
| Damping, noise .1 | .215 | .221 | .0443 |
| Dense, noise .1 | .0715 | .0737 | .0683 |

The three blind conditions remain difficult even with very low ID error. On Sign Two, for example, the .661 error comes with an ID error of .0071. For the **six exposed conditions** count Sign in Three and Four, Damping in Four and all three Dense orders. Each contains two systems. On clean data, Cold Direct beat the integral fit on all 32 draws in each of the six comparisons. They all passed the decision rule. With noise .1 none of these six comparisons passed in either direction. Although the mean errors on Dense were then lower with integral fitting, the adjusted tests were inconclusive.

Across 192 exposed panels the clean Cold Direct mean was $2.68\times10^{-8}$ on Probe, $2.57\times10^{-8}$ on Swap and $4.86\times10^{-8}$ on Chain. All **384 individual exposed scores** on Probe were below $5.5\times10^{-8}$. At these levels, rounding of the simulator's scalar labels matters. A warm start from the integral fit also worked very well. The warm mean Probe score was $3.43\times10^{-7}$. The difference is much smaller than the practical threshold.

![Distribution of clean and noisy probe errors](../results/sweeps/motifs_gauss.png)

In Full, the clean exposed median was $2.34\times10^{-7}$ but three individual fits had Probe RMSE over .1. On Rotation in Three at 57105 the error was .898. On Decay in Two and Rotation in Four at 57114 it was .504 and .314. Their training RMSEs were .428, .327 and .478. Each passed the relatively loose ID criterion. Another pass over the same records left the first of these errors at .785. Starting at the integral estimates brought all Full errors on the 192 exposed panels below .013. Direct from scratch looked better on this tail. Its comparisons with Full on Dense failed the practical and interval rule despite winning in all draws. We keep both that outcome and the rare large errors visible.

In the 2,304-test family, 458 of 468 paired Probe comparisons qualified. Of the directed candidates 127 won and 15 lost. In 97 decisions the improvement beyond ID also passed. All 15 fitted methods passed the interaction between order changes and the two obstructions. Of 45 comparisons with a blind bound, 41 beat that reference, and the four estimates restricted to rotations lost on Damping. Positive interaction alone therefore remains an insufficient diagnostic.

## Averaging before enforcing stability

[Batch design](motifs_batch.md) · [Means](../results/sweeps/motifs_batch_replication/means.csv) · [Contrasts](../results/sweeps/motifs_batch_replication/contrasts.csv) · [Thresholds](../results/sweeps/motifs_batch_replication/thresholds.csv) · [All paired draws](../results/sweeps/motifs_batch_replication/contrast_seeds.csv) · [Errors by condition](../results/sweeps/motifs_batch_replication/exposed.csv) · [Damping argument](switch_projection.md)

The noisy Cold Direct estimate can depend strongly on the last batch. We kept the initial 64 batches fixed in all comparisons. **Large** takes four more steps with batches of 4,096. **Growing** takes four increasingly large batches, ending with 9,216 observations. **Mean** averages the last 64 accepted or retained parameter states of the original run. **Proposals** averages those 64 unconstrained trial states after the step-length cap, including rejected trials, and enforces feasibility once on the resulting average. The optimizer that produces the trials still enforces the constraint at every step. Each method sees the same 32,768 scalar labels once.

| Mean Probe RMSE on Four | Sign | Damping | Dense |
| --- | ---: | ---: | ---: |
| Final estimate | .0386 | .0443 | .0683 |
| Mean | .0323 | .0327 | .0547 |
| Large | .0391 | .0346 | .0478 |
| Growing | .0309 | .0271 | .0424 |
| Proposals | .0188 | .0147 | .0303 |

In the paired comparison with Final on Four, Proposals gained .0198 [.0164, .0231] on Sign, .0297 [.0250, .0343] on Damping and .0380 [.0013, .0747] on Dense. The first two gained on 31 and 32 draws, the third on 31. All passed the decision rule. **None passed as an improvement beyond ID.** On Sign and Damping the reduction in ID error was actually larger. These results support a better fit. The order comparison still determines whether that fit can transfer.

Of 2,304 scores, 2,302 qualified. The 662-test family had 125 fully eligible paired Probe tests out of 135. The designated candidates won 50 and lost five. In 25 of those decisions the change beyond ID passed in the same direction. All predictions and training records replayed exactly.

### Two reasons the order of averaging matters

![Spurious damping and three fits that improved late](../results/sweeps/motifs_window.png)

The [descriptive analysis](motifs_window.md) used the same noisy data and checked 3,456 forecast sets. First, separate feasibility from acceptance. Compare all 64 trial proposals, including rejections in both cases. Project each trial before averaging or project the average once. In each of **512 exposed pure-rotation fits** the second estimate had less false damping, measured by negative trace per coordinate. The mean dropped from .01073 to .00589. This quantity was zero in the true systems. In the [full projection check](../results/sweeps/motifs_damping/projection.csv) the separate radius limit was inactive on every one of those 512. Across all systems and orders, 342 of 221,184 individual command matrices and no final averages required a radius reduction. For the cone alone, convexity forces this direction of change in the trace. Forecast error can still move either way.

Second, estimates early in the averaging window can be very poor. Of the 192 exposed panels on noisy Proposals, three exceeded .1. The individual Rotation fits causing these errors were still at training RMSE above .30 after roughly 100 updates. All ended below .13 on their last eight batches. After examining them, we tried the longest of 8, 16, 32 and 64 final proposals on which the mean squared error of every eight-batch block was at most twice the smallest. The table shows individual Probe errors.

| Draw and order | Fixed 64 | Selected via training loss | Warm start, fixed 64 |
| --- | ---: | ---: | ---: |
| 57114 Two | .523 | .020 | .012 |
| 57128 Two | .889 | .032 | .019 |
| 57128 Four | .817 | .031 | .007 |

This rule used 16 proposals on the three difficult fits and 64 on the other 573 cold fits. It used 64 throughout for the warm start from the integral estimates. This is an exploratory repair chosen with knowledge of the failure cases. Its independent evaluation follows the [frozen 96-draw protocol](motifs_validation.md).

## What replicated on 96 fresh draws

The [independent check](motifs_validation.md) used 96 fresh systems per condition and paired fits on each system. All 3,456 fits finished on the first attempt. All 10,368 estimates passed ID, including the worst probe miss. Four estimates on each noisy task reuse the trajectory of Final. The unit for inference is the draw. The table instead describes individual errors, with one entry per system and order on which the needed pattern is exposed, plus the general Dense controls. Blind cases are analyzed separately. Each row includes 1,152 errors. Clean uses noiseless labels and the remaining rows have training noise of standard deviation .1.

| Estimate | Mean Probe RMSE | Median | Maximum | Above .1 | Draws affected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | .000300 | $2.51\times10^{-8}$ | .262 | 1 | 1 |
| Final | .05210 | .04369 | .376 | 91 | 61 |
| Mean of post-update states | .03341 | .03154 | .505 | 2 | 2 |
| Project each proposal first | .03753 | .03487 | .501 | 2 | 2 |
| Average proposals first | .01519 | .01406 | .511 | 1 | 1 |
| Select the window from training | .01517 | .01406 | .511 | 1 | 1 |

![Error tails and fitted damping on the independent systems](../results/sweeps/motifs_validation.png)

**The order of operations replicated.** On Sign in Three and Four, Damping in Four and all three Dense panels, Proposals beat each of Final, Mean and Projected. All 18 decisions survived a single correction for 468 tests, with at least 94 of 96 paired wins per comparison. No Probe gain over Final also qualified as a gain beyond ID. Averaging before imposing stability reduced fitted damping on **all 1,728** noisy fits, including the blind ones. A smaller estimated damping need not be more accurate when damping is present. On the 576 dissipative systems mean absolute error in damping fell from .01697 to .01382.

**The training-selected window barely changed anything.** It chose 32 instead of 64 batches just once in 1,728 fits, on Rotation in Two at draw 57884. Probe RMSE fell from .04673 to .01437. It kept 64 on the larger error at 57818. This procedure did not beat the fixed window in any panel. The only two exposed clean fits with Probe error above $10^{-7}$ were also Rotation in Two (.08419 and .26175). The worst error on Four was below $4.2\times10^{-8}$.

**The jump at the predicted order replicated.** With fixed noisy averaging, mean pooled Probe RMSE on Sign was .658, .0159 and .0184 in Two, Three and Four. Damping gave .227, .230 and .0149. The extra improvement at the predicted threshold compared to the other adjacent change was .645 on Sign (marginal 95% interval .626 to .663) and .219 on Damping (.206 to .233). All 96 draws agreed in each case. Other fits, including Clean, also passed both location tests. The average two-world bounds for a common predictor were .629 and .203. This information effect survived the occasional optimization failure.

[Individual exposed measurements](../results/sweeps/motifs_validation/exposed.csv) · [Means](../results/sweeps/motifs_validation/means.csv) · [Paired comparisons](../results/sweeps/motifs_validation/contrasts.csv) · [Threshold tests](../results/sweeps/motifs_validation/thresholds.csv) · [Raw-data generator and fitter](../scripts/motifs_validation.py)

### What happened to the late misses?

After seeing the results I selected the three draws with training RMSE more than .03 above the noise level in any exposed Clean or Proposals fit. The [diagnostic](motifs_continue.md) ran all 36 Dense cases on these draws through two more passes of the same data. It also tried a one-pass restart using a different random initialization. The table gives Probe errors for all five flagged cases. No additional label was supplied.

| Draw | Order | Law | Training noise | First | Twice | Three passes | Restart |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 57818 | Three | Rotation | .1 | .5112 | .01778 | .01757 | .5435 |
| 57851 | Two | Rotation | 0 | .08419 | .01405 | .000916 | $2.2\times10^{-8}$ |
| 57851 | Two | Decay | .1 | .09333 | .00430 | .00430 | .00431 |
| 57884 | Two | Rotation | 0 | .26175 | $2.9\times10^{-8}$ | $2.9\times10^{-8}$ | $2.9\times10^{-8}$ |
| 57884 | Two | Rotation | .1 | .04673 | .00966 | .00967 | .00949 |

The second pass reduced error on every flagged case. Across the 18 noisy Dense cases the largest error after another pass was .0202 or less. The restart gave three errors over .1. This points to incomplete optimization on these cases. The rates of failure on the original test stand. Replaying the same data cannot separate two systems which always give identical training labels. [All 144 scores and pre-update losses](../results/sweeps/motifs_continue/scores.csv)

## How often to repeat a starting point

If measuring the same input twice merely halves measurement variance, why not always take a fresh input instead? With unknown input features the second label at the same point can also estimate a product of conditional means. For rotations this can distinguish a change in angular speed from a change in the amplitude of a weakly observed feature.

The [rate analysis](switch_repeats.md) predicts a transition under a cap on the number of measurements at each new input. To test the idea without optimizer error, use two possible systems and the exact predictor minimizing expected squared error for that prior. The initial input is a scalar. The two candidate dynamics differ in speed and in how the raw input becomes a pair of initial coordinates. Some inputs contribute an unknown sign to the second coordinate. Both maps have identity second moment. On a short observation, the altered input map almost cancels the change of speed. The cancellation breaks at longer times.

In the [replication](switch_repeat_bayes_replication.md), 256 independent draws paired the same inputs, noise and signed durations across candidate systems. Each label is one scalar reading with unit Gaussian noise. The test scale is fixed at each label budget for the first comparison. The entries below are the percentage of the initial uncertainty about which speed is correct that remains after all labels, averaged over both worlds. A fair guess with no information gives 100%. A posterior concentrated on the right speed gives 0%.

| Labels | One per start | 64 per start | 256 per start | 1,024 per start | One start |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 96.1 | 44.6 | 28.1 | 33.0 | 67.6 |
| 16,384 | 96.1 | 40.0 | 16.6 | 9.0 | 68.8 |
| 65,536 | 95.9 | 35.7 | 7.9 | 0.9 | 69.7 |

All six prespecified comparisons passed. The intervals for 256 readings per start lay at least 15.3 percentage points below the intervals at both extremes. These simultaneous 95% Hoeffding bounds across 43 means cover Monte Carlo error. They do not establish the best repeat count in a larger family.

![Posterior uncertainty at three budgets for fixed and changing alternatives](../results/sweeps/switch_repeats.png)

**What this changed in the actual forecast.** At 16,384 observations, integrating over the entire new input space gave the following RMSEs for the two candidate systems together. Common only sees observations on the part of the input domain with no unknown signs. Bit is told the correct speed. Signs knows the sign table and still has to infer the speed. These last two are privileged diagnostics.

| Readings per start | Prior only | Common | Bayes | Bit | Signs | Bayes at time one |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | .1694 | .1692 | .1673 | .1068 | .0068 | .0383 |
| 256 | .1694 | .1693 | .1188 | .1069 | .0272 | .0383 |
| 1,024 | .1694 | .1692 | .1148 | .1069 | .0401 | .0383 |
| 16,384 | .1694 | .1693 | .1529 | .1069 | .1256 | .0383 |

At 1,024 repeats the Bayes predictor nearly reached the forecast accuracy of one told the speed. At a single reading per start the predictor told the signs was especially accurate. Information about the hidden input map can substitute for repetition. Time-one error alone gave little indication of the difference.

**Which part is unavoidable?** In the second comparison the alternative and forecast time both vary with the cap, according to the [two-world construction](switch_repeat_bayes.md). This selects a harder pair as measurements can repeat. Even knowing both possible systems, the optimal predictor retained 94.5% to 96.9% of prior uncertainty across the 23 conditions. Every lower confidence endpoint exceeded 82%. The separate Gaussian likelihood calculation guarantees at least 74.7% in expectation across these specific cases. Here the separation on the two original feature supports ranged from .249 to .431 in RMS units. This is a deliberately constructed case of ambiguity. Neither this calculation nor this experiment says that ordinary sensor readings have these rates.

[All summary statistics](../results/sweeps/switch_repeat_bayes_replication/means.csv) · [Decision intervals](../results/sweeps/switch_repeat_bayes_replication/decisions.csv) · [Likelihood and projection code](../scripts/switch_repeat_bayes.py) · [Checks against exact enumeration and integration](../tests/test_switch_repeat.py)

## Learning the coordinates of the reset

Can a model trained in one command order extrapolate to a new order and a new starting range at the same time? In the [matched orders](motifs_pilot.md), the number of commands and all adjacent pair counts agree. A longer subsequence can reveal a sign or damping effect hidden by another order. Now hide the initial physical coordinates behind an unknown orthogonal projection of 14 degree-one and degree-two features of four recorded variables. Each learner sees just one scalar at the end of a training path. The [17 architectures](encoders_pilot.md) see the raw variables, the features, or an explicit relationship between those features and the output.

In the [32-draw replication](encoders_replication.md), 6,362 of 9,792 fits passed the earlier short-test requirement. All 251,928,576 saved values replayed exactly. **All 1,632 blind pairs** had exactly matching fitted weights, training traces apart from time and predictions under both hidden systems. For all 1,632 pairs where the commands expose the difference, all three checks differed.

![The reset head wins every pair on changed starts and loses every pair when the commands change too](../results/sweeps/encoder_starts.png)

Consider the Sign systems trained on Four. Every draw qualified for the following pair. Lift gives the polynomial features to Liquid on the first token. Head runs Liquid on commands alone, predicts 14 coefficients and takes their inner product with those same features. The table gives mean RMSE and the mean paired reduction with Head. The intervals are marginal 95% Student intervals across 32 draws.

| Test | Lift | Head | Reduction | Head wins |
| --- | ---: | ---: | --- | ---: |
| Ordinary order and starts | .332 | .242 | .090 | Descriptive |
| New starting range, same order | 2.937 | 1.095 | 1.842 [1.716, 1.968] | 32 |
| New commands, ordinary starts | 1.498 | 1.773 | −.275 [−.357, −.194] | 3 |
| Both changes | 4.517 | 7.782 | −3.264 [−3.692, −2.837] | 0 |

All three transfer differences survived correction, including the reversal on the joint test. A head with the right dependence on the starting point can multiply a large error in the inferred command coefficients by large feature values outside training. The measurements establish the reversal. They do not attribute all of the error to this mechanism. Among 540 direct Liquid comparisons with corresponding SwiGLU, GRU and raw CfC controls only 84 met the strict all-draw qualification. None passed every decision threshold in either direction. Of the entire 3,496-test family, 81 favored the candidate and 44 the comparator. There were 3,146 incompletely qualified comparisons.

[Every attempt](../results/sweeps/encoders_replication/report/trials.csv) · [All mean errors](../results/sweeps/encoders_replication/means.csv) · [Tests](../results/sweeps/encoders_replication/contrasts.csv) · [Pair checks](../results/sweeps/encoders_replication_checks/checks.csv)

## Fitting the coordinates and motion together

These are the **same 32,768 scalar training observations per system**. The [direct estimator](encoders_identification.md) knows the feature dictionary, latent dimension, matrix exponential evolution and generator class. It estimates an initial subspace from integrated equations and can update it jointly with the sensor and dynamics using damped Gauss–Newton steps. The implementation uses double precision. It has different prior knowledge and optimization cost from a generic sequence model.

![The learned dictionary projection succeeds when the order exposes the necessary physical effect](../results/sweeps/encoder_fit.png)

With clean measurements, joint fitting from the integrated estimate (**Warm**) gave these Probe RMSEs. The new command words are CAB or CABA. Columns average the paired systems within each draw by RMS and then average the 32 draws.

| Training order | Sign | Damping | General |
| --- | ---: | ---: | ---: |
| Two | .7165 | .2587 | $3.82\times10^{-8}$ |
| Three | $3.24\times10^{-8}$ | .3015 | $3.71\times10^{-8}$ |
| Four | $3.19\times10^{-8}$ | $3.08\times10^{-8}$ | $3.44\times10^{-8}$ |

The change occurs at Three for Sign and at Four for Damping. Across the 384 individual exposed cases (12 per draw), the mean clean Probe RMSE dropped from .06865 with corrected moments to .01046 after refining the motion with the estimated frame fixed. Joint optimization reached $3.37\times10^{-8}$ with a worst case below $7.79\times10^{-8}$. A random start did just as well. The joint test with changed starting ranges also reached a mean of $1.46\times10^{-7}$. These small numbers are close to label rounding. A random motion with just the estimated starting frame occasionally failed badly, with two errors over .1.

After adding independent training noise of standard deviation .1, the fixed frame, Warm, random start and privileged true frame gave mean Probe RMSE .01937, .02161, .02160 and .01545 respectively. The fixed frame's worst error was .1125 against .0511 or less for Warm. Joint refinement improved clean accuracy much more than noisy accuracy. The cold start beat Warm in three clean paired Probe comparisons, all in blind conditions. None can infer the missing sign or damping on those records.

The [replication](encoders_identification_replication.md) included 11,520 estimates from 9,600 distinct fits, all replayed. The family of 3,520 tests produced 979 forward and 126 reverse decisions, with 656 incomplete qualifications. The exposed average weights individual cases equally. Inference always pairs independent draws.

[Every condition](../results/sweeps/encoders_identification_replication/means.csv) · [Case-level errors](../results/sweeps/encoders_identification_replication/exposed.csv) · [Tails](../results/sweeps/encoders_identification_replication/tails.csv) · [Tests](../results/sweeps/encoders_identification_replication/contrasts.csv)

## Random commands and a single noisy reading

A trajectory starts at two angles. A command holds one angle still and moves the other by a sine and cosine of the held angle. The phase varies by command type. At the last token the model learns which angle to read and the phase of the question. Train on 32,768 examples of four commands per system, with one scalar answer corrupted by noise of standard deviation .2. Evaluate against the noiseless answer on fresh paths. The model sees the starting angles only at the beginning. The [pilot](mixing_pilot.md) and [architecture replication](mixing_replication.md) specify the precise law, including two independently trained command strengths with coupled inputs. See [the limiting risk calculation](mixing.md) for the associated prediction problem.

![Mean errors through 96 commands for qualified models including both versions of the field](../results/sweeps/mixing_fit.png)

On Mild, all 32 Liquid, SwiGLU and GRU Transformers passed the training-length check. With 16 commands their mean RMSEs were .7375, .7378 and .7415. The mean improvement of Liquid over SwiGLU had a marginal paired 95% interval of [−.00095, .00140]. The small difference from GRU fell far short of the practical threshold. The matched transformer arms yielded **no reliable advantage for Liquid** here. Liquid beat the standalone GRU at 16. On Strong the entire general group failed the training-length requirement. This comparison therefore cannot establish which extrapolates better after learning the task.

**What mattered on Mild?** Give a network the role of each axis and linear dependence on the two applied control amplitudes. Learn two arbitrary velocity coefficients for each type with a SiLU network. In one version the input angle is always taken at reset. The other reads the current angle at every step. Updating the angle cut 16-command error from .4420 to .0402, with a mean improvement interval of [.3897, .4140]. Both passed ID on every draw. The improvement persisted after subtracting the change on ID. Using a single harmonic and the true coupling of sine and cosine reduced error further to .0104. This eight-parameter prior has a large advantage in physical knowledge.

**What survived stronger motion?** With Strong inputs, the single-harmonic model Tied scored .1777. Adding a second harmonic scored .2719. Approximating each rotation by four normalized Euler steps scored .7893. All three qualified on 32 draws and both gains for Tied passed, including beyond ID. The comparison with Free, which dropped the known coefficient tying, was inconclusive. Tied and the four-step model gave similar 16-command results when both training and test commands were Mild. Keeping Mild training and changing to Strong at test separated them (.399 versus .931). Errors at 96 Strong commands were close to $\sqrt2$, consistent in size with two unrelated readings of variance one.

The 32-draw run recorded 1,152 first attempts. Seven Strong Field fits finished training and failed a numerical check. All 1,145 successful fits replayed exactly over 102,005,760 entries. All seven failures reproduced at the original tolerance. The [compact means](../results/sweeps/mixing_replication/means.csv) include supplementary predictions for failed models. The [540 tests](../results/sweeps/mixing_replication/contrasts.csv) disqualify every pair containing one. The [original ledger](../results/sweeps/mixing_replication/report/trials.csv) retains the failures and has no score for them.

## Predicting through uncertainty

At a long horizon it can be better to predict a smaller signal. This is a statement about squared loss. A single simulated trajectory can look physically correct yet be out of phase by the time of the question.

The [direct estimator](mixing_identification.md) correlates the terminal reading with one marked command and the initial angle, estimates each phase and fits all four jointly by Gauss–Newton. On Strong the average Euclidean phase error across 32 independent draws fell from .11157 to .00134 radians. Starting that solver at zero passed ID only once. Initializing with the fitted Tied coefficients followed by projection to the circle and the same solver achieved almost the same errors as the direct estimator. The result depends on physical knowledge and the fitting procedure.

![Error as a function of horizon and of the estimated growth along the predicted trajectory](../results/sweeps/mixing_risk.png)

For uncertainty estimates, use only the training response derivatives at the fitted phases and the known noise level. At test time compare a point forecast with a cutoff based on trajectory derivatives, a continuous reduction in amplitude based on phase sensitivity, and an average over 32 Gaussian perturbations arranged in opposite pairs. The perturbed forecasts cost additional simulation time. The same 32 systems, training observations and evaluation paths underlie each row of this table. Scores here are **MSE**. Zero has population MSE one.

| Strong commands | Point | Cutoff | Continuous | Average of 32 | Zero on this sample |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | .0555 | .0523 | .0403 | .0386 | 1.0077 |
| 32 | .2058 | .1935 | .1599 | .1386 | 1.0100 |
| 48 | .7989 | .5908 | .5415 | .4731 | .9962 |
| 64 | 1.4054 | .8820 | .8529 | .7869 | 1.0065 |
| 96 | 1.9279 | 1.0094 | 1.0052 | 1.0041 | 1.0060 |

At the [specified horizon of 48](mixing_identification_replication.md), averaging reduced error against the point forecast on 32 of 32 draws, by .326 on average (marginal paired 95% interval [.287, .365]). It beat both other uncertainty methods on every draw. The cutoff kept 51.9% of predictions. The original error for those retained was .223, compared with 1.421 on the rest. Predicting zero on the latter improved over always using the point estimate on 31 draws. At 64, the averaged estimate still beat zero on every draw. At 96 it beat zero on just 17 draws with an improvement interval of [−.0104, .0141].

All 5,184 scores replayed exactly. These are 320 phase estimates with multiple horizons and prediction rules, with the original unprojected Tied forecasts also scored. The question is whether the trained model should trust its forecast on each particular path. This is separate from whether the equations apply on a new physical system.

[All methods and horizons](../results/sweeps/mixing_identification_replication/means.csv) · [180 paired tests](../results/sweeps/mixing_identification_replication/contrasts.csv) · [Individual differences](../results/sweeps/mixing_identification_replication/contrast_seeds.csv)

## The same path in a different batch

Seven of the 32 Strong Field runs failed the harness check. Does that mean the other 25 produce numerically stable forecasts? The [all-row diagnostic](mixing_precision.md) found that **all 32** gave different predictions above both precision thresholds on some of the 96-command paths. All Mild Field fits stayed within both tolerances. This compares single-row evaluation with the training study's evaluation batch of 128. The original harness checks the first row against a batch of four and can miss rare sensitive paths. These counts measure a related, more extensive check on the saved fits.

![Root mean square discrepancy from batching, and the fraction outside each tolerance](../results/sweeps/mixing_precision.png)

Across all 8,192 Strong inputs, 2,399 single-precision states already differed in their last bits after a single command. By the end, 4,940 **answers** differed by more than .01. The table reports the absolute difference between single-row and batched outputs in RMS, then the count of inputs outside both precision tolerances. The last column counts systems with any such input. No examples were dropped.

| Length | Single precision | Double precision | Inputs over both | Systems |
| ---: | ---: | ---: | ---: | ---: |
| 4 | $2.96\times10^{-7}$ | $5.11\times10^{-16}$ | 0 | 0 |
| 16 | $6.38\times10^{-6}$ | $1.19\times10^{-14}$ | 0 | 0 |
| 32 | .000366 | $8.14\times10^{-13}$ | 0 | 0 |
| 48 | .01096 | $3.65\times10^{-11}$ | 2 | 2 |
| 64 | .1242 | $6.50\times10^{-9}$ | 53 | 27 |
| 96 | .6682 | $2.70\times10^{-6}$ | 1,436 | 32 |

Identical weights can reproduce a bad aggregate error while giving very different individual predictions. At 96 the pooled test RMSE for batches of 128 was 1.411 in single precision and 1.418 in double. Independent evaluation of the learned network in extended precision also gave 1.418. The largest coordinate discrepancy from a 70-digit reference on the selected extreme paths was $3.13\times10^{-8}$ or less. The reference checks arithmetic for the fitted rule. The model can still disagree with the generating equations. The phase estimator in the preceding section is a separate calculation.

[All outputs by precision, including the originally accepted subset](../results/sweeps/mixing_precision/means.csv) · [Batched, individual and extended-precision calculations](../scripts/mixing_precision.py) · [Replay of the original failures](../scripts/mixing_replay.py)

## Choosing the next command using earlier answers

The forecast experiment above used random training paths. If a learner can choose the paths, how much information can it get from short ones? On a synthetic system with **known dynamics up to four phases**, each experiment starts at zero and returns one noisy number. The learner can specify the control angles precisely. The [adaptive design](mixing_design.md) keeps its **predicted** path near zero, where small phase errors are amplified most strongly. It uses the response to revise its estimate and builds the next, slightly longer experiment around that estimate. Spread chooses different angles at random for each group of four readings. Once picks them from the initial coarse fit and never adjusts again. All three have identical counts of tokens and labels and use the same solver. The controls and resets differ from those in the gradient comparison, so the scores should be compared within this experiment.

![Phase errors at four training lengths and prediction risks through 192 commands](../results/sweeps/mixing_active.png)

Training up to length 16 gives the following average test MSE for the uncertainty-weighted Soft forecast. An independent unit is one system with fresh phases, measurement noise and random test words. Each mean averages 64 systems, each with 1,024 words. The [evaluation method](mixing_active.md#how-we-apply-exactly-the-same-test-inputs) integrates over the random question and starting angles. The test words are coupled across policies. Zero has population risk one.

| Design | Labels | Commands | Median phase error | 96 | 128 | 160 | 192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 32,768 | 379,328 | .0000355 | .7902 | .9564 | .9943 | .9999 |
| Once | 32,768 | 379,328 | $2.83\times10^{-7}$ | .3906 | .7922 | .9596 | .9951 |
| Spread | 32,768 | 379,328 | $2.21\times10^{-8}$ | .1464 | .5588 | .8727 | .9764 |
| Adaptive | 32,768 | 379,328 | $2.59\times10^{-11}$ | .0011 | .0563 | .3229 | .6807 |
| Spread | 4,096 | 47,776 | $7.94\times10^{-7}$ | .6439 | .9577 | 1.0160 | 1.0091 |
| Adaptive | 4,096 | 47,776 | $6.48\times10^{-11}$ | .0027 | .0873 | .4000 | .7476 |

At the [prespecified comparison](mixing_active_replication.md), moving from Spread to Adaptive reduced risk at 128 commands by .5024 on average (marginal paired 95% interval [.4703, .5345]). All 64 systems benefited. The exact two-sided sign test gave $p=8.51\times10^{-17}$ or smaller after Holm correction over 784 tests. With one eighth as many labels, Adaptive still beat the larger Spread design on all 64 by .4715 on average [.4407, .5022]. Stopping adaptation after the initial estimate actually lost to Spread at the larger budget, cap 16 and horizon 128. The choice must be updated as the experiment length grows for this method to work reliably.

All 784 pairs qualified. Of these, 459 favored the candidate, 23 favored the comparator and 302 did not pass all thresholds. The largest mean absolute per-word discrepancy between double and extended precision for Soft in a single system was below $9\times10^{-7}$. The corresponding worst mean for the Point forecast was .014, with a single discrepancy above 3.76. Both use the same double-precision training procedure. These results depend on controlled experiments, a noiseless reset, precise actuation, known equations and noisy scalar readings. They establish no gain for a particular neural architecture.

[All fits](../results/sweeps/mixing_active_replication/fits.csv) · [All forecasts](../results/sweeps/mixing_active_replication/means.csv) · [Paired decisions](../results/sweeps/mixing_active_replication/contrasts.csv) · [Error kernel](mixing_risk.md) · [Unobserved actuator noise](mixing_jitter.md)

## Four directions and one reading

A device can execute an angle accurately and still have a very small menu of directions. Compare rounding the current phase estimate once (**Snap**) with simulating the predicted motion and rounding the current phase **plus the predicted held angle** before each movement (**Track**). The learner sends an entire list before getting any observation. Neither learns the actual state during the list. Both can choose the sign and coordinate of the final sine or cosine reading. Both require the same two magnitudes for calibration and subsequent commands. This [test](mixing_grid_pilot.md) limits the physical controls while leaving the learner's internal arithmetic and the additive-noise scalar report in double precision.

![Increasing the number of control bits and comparing accumulated phase error and prediction](../results/sweeps/mixing_grid.png)

At 32,768 labels and maximum training length 16, the following table shows the mean Soft test MSE at 128 commands on 64 fresh systems. Unrestricted Adaptive achieved .0551. Randomly spreading the centers gave .5702. Lower is better.

| Bits per angle | Directions | Snap | Track |
| ---: | ---: | ---: | ---: |
| 2 | 4 | .8630 | .1161 |
| 3 | 8 | .8179 | .0687 |
| 4 | 16 | .8041 | .0608 |
| 6 | 64 | .8049 | .0562 |
| 12 | 4,096 | .5212 | .0551 |
| 20 | 1,048,576 | .2496 | .0551 |
| 28 | 268,435,456 | .0605 | .0551 |

Track beat Snap on the primary two-bit comparison on 64 of 64 systems, by .7469 on average (marginal paired 95% interval [.7186, .7752], exact two-sided sign test corrected over 1,122 decisions $p<1.22\times10^{-16}$). Two bits still lost to unrestricted controls on every system, by .0610 on average. At four bits the average deficit fell to .00575. The latter was detectable but smaller than the prespecified practical threshold. At 4,096 labels with two bits the corresponding results were .1717 with Track and .9228 with Snap. Of [1,122 planned comparisons](mixing_grid_replication.md), 449 went forward, 221 reversed and 452 did not pass all criteria. All qualified. The worst system mean absolute change in Soft loss across precisions was below .000003. The largest individual change was .00305 or less.

Resetting to an exact real-valued position gave .0585 with the four directions. Using the first two commands to mimic that reset with real-valued strengths gave .1625. These use stronger hardware. The [proof](mixing_grid.md) explains why an increasing but small angular alphabet suffices even without either capability. At a fixed two bits it gives an exponential gain bound, with a possible early stopping rule that the empirical version omits.

[Every condition](../results/sweeps/mixing_grid_replication/means.csv) · [Estimation errors](../results/sweeps/mixing_grid_replication/fits.csv) · [Paired tests](../results/sweeps/mixing_grid_replication/contrasts.csv)

## When the apparatus changes a command

A coarse command that is executed exactly is very different from a precise command that arrives at an unknown angle. Now rotate each **training** command by an independent Gaussian error that is invisible to the learner. Test commands remain exact. At a standard deviation of .0001 radians, the strongest training sequences amplify noise so much that the original Adaptive method predicts worse than zero by length 96. A simple response is to stop amplifying sooner. Another is to repeat the initial held movement with independent errors, then amplify the accumulated signal. The [bound](mixing_jitter.md) predicts that this can recover a square-root gain in phase precision as more training commands are made available.

![Repeating the held movement can help under noisy control, with a remaining gap to exact commands](../results/sweeps/mixing_jitter.png)

In this [experiment](mixing_jitter_pilot.md) methods choose a list of up to 16 commands for each of 32,768 independent readings at the primary setting. Stop and Repeat use the known noise scale to bound the predicted noise in a reading. Both reduce the influence of noisy readings using a linearized variance. Discount reweights but continues to alternate the axes at every step. All methods fit the four phases. This table shows average test MSE on 64 fresh systems with training jitter .0001 radians, except for the privileged last row.

| Policy | Active commands | Last calibration experiment | 64 test commands | 96 | 128 |
| --- | ---: | --- | ---: | ---: | ---: |
| Spread | 379,328 | Random centers | .5947 | 1.4628 | 1.4525 |
| Ignore jitter | 379,328 | Alternate all the way | .2642 | 1.2280 | 1.7643 |
| Discount | 379,328 | Alternate all the way | .2136 | .7859 | .9934 |
| Stop | 172,088 | Alternate for six commands | .1186 | .6345 | .9343 |
| Repeat | 379,328 | Repeat 12 times then alternate four | .0540 | .4900 | .8762 |
| Exact actuation | 379,328 | Alternate all the way | <.0001 | .0011 | .0561 |

On the [primary pair](mixing_jitter_replication.md), Repeat beat Stop by .1445 on average at horizon 96, with a marginal paired 95% interval of [.1313, .1577]. All 64 systems benefited, adjusted $p<8\times10^{-17}$. **Stop could use fewer commands**. These are equal label budgets and equal allowed durations. The comparison with Discount at the same active token count favored Repeat by .2958, [.2757, .3160]. Raising the cap from 16 to 64 brought Repeat down to .3689 at 96, with 1,516,544 active commands. With .01 radians of noise and cap 16, Repeat gave .9995 at horizon 128, essentially losing the useful signal. Even at noise $10^{-8}$ the error there was .1325, compared to .0561 with exact actuation.

All 737 comparisons passed the qualification checks, 326 favored the candidate, 37 the control and 374 missed at least one decision threshold. The maximum mean absolute change in Soft loss between double and extended precision per system was .000493 or less. An individual path differed by .422. These extreme discrepancies merit a separate arithmetic check.

[Every stage and active cost](../results/sweeps/mixing_jitter_replication/schedules.csv) · [All errors](../results/sweeps/mixing_jitter_replication/means.csv) · [Paired tests](../results/sweeps/mixing_jitter_replication/contrasts.csv)

## Do individual arithmetic errors change the comparisons?

Among 8,384 fitted parameter vectors in the last three replications we found 84 individual Soft forecast losses differing by more than .001 between double and extended precision. One came from Grid, 83 from the actuator experiment. For every such path we [reconstructed the physical commands](mixing_extremes.md) and evaluated both absolute trajectories at 80 and 110 decimal digits. The references agreed on rounding to double. At the original rounded phase offsets the worst deviation of extended precision was .0000688, against .422 for double. A separate error source is taking the angle difference in double precision at the beginning. Using the unrounded difference of the saved phase vectors changed eight of these losses by more than .001.

The [subtraction check](mixing_offsets.md) extended this last test to the entire replication. Of 8,384 input differences 2,598 changed in their last digits. Recomputing every affected trajectory gave ten Soft discrepancies above .001. The worst individual Soft shift was .0208. Every corresponding system mean changed by less than .000022. **None of the 2,643 paired decisions changed.** The largest change in mean paired effect was below $2.81\times10^{-7}$. These diagnostics leave the training arithmetic unchanged.

[All 84 extreme cases](../results/sweeps/mixing_extremes/outliers.csv) · [All three heads](../results/sweeps/mixing_offsets/sensitivity.csv) · [Repeated comparisons](../results/sweeps/mixing_offsets/contrasts.csv)

## What a million features of the start can predict

Remove fitting error altogether. On the Strong task, store any $r$ features of the starting angles and predict with an affine readout. The coefficients of that readout may use **all** the commands, the question and the true phases. [Sorting Fourier power](mixing_width.md) gives the optimal MSE in this class. This is also a lower bound for an $r$-dimensional affine recurrent state whose transitions depend only on commands and whose output is affine. Re-reading the start through attention, or using arbitrary nonlinear state updates, takes us outside that claim.

![Best possible prediction from fixed features of the start as a function of command count](../results/sweeps/mixing_width.png)

| Features | First length with MSE at least .5 | Best MSE at 48 | Best MSE at 96 |
| ---: | ---: | ---: | ---: |
| 80 | 12 | .981 | 1.000 |
| 1,088 | 22 | .933 | .998 |
| 16,640 | 32 | .821 | .994 |
| 263,168 | 42 | .639–.640 | .980–.982 |
| 1,000,000 | 47 | .535–.537 | .964–.972 |
| 1,050,624 | 47 | .531–.533 | .963–.971 |

First crossings agree at both ends of every numerical interval shown. A specific linear streaming implementation with 1,050,624 real state coordinates reaches .583 MSE at 48. Its state cost omits the cost of the transition matrices. In contrast, propagating nonlinear angles with the **true** dynamics in exact arithmetic gives zero error with just two state coordinates. The [larger numerical check](mixing_tail.md) bounded omitted power with a reference square of radius 8,192. The intervals account for truncation analytically. Floating-point error is checked separately, without certified rounding.

[Bounds for 29 widths and 97 lengths](../results/sweeps/mixing_tail/comparison.csv) · [Original transform and alternative padding](../results/sweeps/mixing_width/numerical.csv) · [Growth of the required width](mixing_spectrum.md)

## Holding the start and question fixed

On Mild, predicting from the initial position alone has population RMSE .4124 at four commands. This passes the short-test threshold of half the error of predicting zero. We therefore asked the 1,152 saved models a second question. If **only the commands** change, how well does the prediction change along with them?

Use two independent command lists with the same starting angles and final question. Subtract the predictions for the two lists and compare this difference to the true difference. The [response score](mixing_twins_pilot.md) is one minus the squared error of the difference divided by the squared change of the target, both averaged over 1,024 pairs. Predicting the same thing twice scores zero. The test uses fresh inputs on the same 32 systems, without retraining.

![Ordinary error and scores against paired command replacement](../results/sweeps/mixing_twins.png)

| Model | Mild short tests passed | Mild four-command score | Strong four-command score | Strong 16-command score |
| --- | ---: | ---: | ---: | ---: |
| SwiGLU | 32 | .0059 | .0037 | −.0034 |
| Liquid | 32 | .0045 | .0031 | −.0034 |
| GRU | 32 | .0082 | .0045 | −.0030 |
| CfC | 32 | .0044 | .0032 | −.0035 |
| Additive, true phases | — | .8659 | .1559 | .0001 |
| Frozen | 32 | .9266 | .1194 | −.9096 |
| Free | 32 | .9998 | .9999 | .9521 |
| Tied | 32 | .9999 | .9999 | .9651 |

**All 32 Mild Liquid fits fell below the specified response minimum of .10**. The mean score was .00449 with marginal 95% interval [.00086, .00812]. The adjusted two-sided sign-test probability against the minimum was below $2.74\times 10^{-7}$. Mild SwiGLU, GRU and CfC also missed the minimum on every system. There is no qualifying extrapolation comparison here among these four models. The short tests in the table are the original harness checks. The last column for Frozen and the general networks shows descriptive failures at a new length.

Tied and Free have much stronger structural information. Both update the angles after each command. Frozen uses the starting angles in every speed calculation. Additive knows the exact phases but can only add isolated command effects. Its performance drops sharply as control strength increases, even at the original length. Changing just one random command at 16 Strong steps gives .959 for Tied, .945 for Free and less than .001 in absolute value for Additive. At 32 steps even Tied averages only .324 for a single replacement.

Of [588 specified tests](mixing_twins_replication.md), 334 qualified, 147 favored the candidate, 96 the control and 91 did not meet all decision criteria. Failed Field runs remain in the descriptive tables and disqualify affected decisions. The [interaction analysis](mixing_interactions.md) gives a population interpretation of this test.

[All models and lengths](../results/sweeps/mixing_twins_replication/means.csv) · [Order estimates](../results/sweeps/mixing_twins_replication/interactions.csv) · [Tests](../results/sweeps/mixing_twins_replication/contrasts.csv) · [Matched scores](../results/sweeps/mixing_twins_replication/contrast_seeds.csv)

## How many commands must interact?

Suppose a predictor can use the start and question freely at every step. It can sum as many functions as desired, each using a different selection of at most $d$ of the $m$ commands. How large must $d$ be to explain half the target power? The [marked Fourier calculation](mixing_interactions.md) gives the answer for the best possible predictor of this form. It includes arbitrary adaptive strategies that query at most $d$ commands. It leaves open architectures applying a nonlinear function to a summary that already uses all the commands.

![Interaction order needed to explain half the target energy for two strengths of the same smooth commands](../results/sweeps/mixing_orders.png)

| Length | Minimum order for half, Mild | Minimum order for half, Strong | Maximum Strong power explained using half the commands per term |
| ---: | ---: | ---: | ---: |
| 4 | 0 | 3 | .4478 |
| 8 | 0 | 6 | .2339 |
| 16 | 1 | 14 | .06736 |
| 32 | 2 | 29 | .00590–.00591 |
| 48 | 4 | 45 | .000529–.000644 |
| 64 | 6 | 61 | .000048–.000424 |

The first three columns agree at both ends of the [numerical bounds](mixing_orders.md). All entries use the true phases. Order zero means predicting from just the start and query. At 32 Strong commands, even omitting only the highest order irreducibly costs about .147 MSE. At 64 the corresponding loss is between .124 and .145. The [proof](mixing_interactions.md#why-only-finitely-many-steps-are-missed) gives a positive limiting cost on Strong and shows that every fixed gain over zero requires interactions that omit only a bounded number of commands.

Two independent checks use the previous experiment. At four Strong commands the calculated powers for orders 0 through 4 are .0691, .1405, .2382, .2926 and .2596. The [16-way combinations](../results/sweeps/mixing_twins_replication/interactions.csv) gave .0729, .1354, .2440, .2932 and .2583. At 32 Strong commands replacing a single uniformly chosen input should give half squared change between .89038 and .89079, compared with .89139 observed. On Mild the values were .08789 and .08847. The observed values have sampling error. The population calculation uses a deterministic recursion with bounded exit terms and ordinary floating-point arithmetic.

[All 4,288 cumulative powers](../results/sweeps/mixing_orders/bounds.csv) · [Both frequency cutoffs and single-command effects](../results/sweeps/mixing_orders/numerical.csv) · [Implementation](../scripts/mixing_orders.py)

## Updating the predicted position or changing the cell

There is a large performance improvement that survives the replacement test. **Where the model evaluates the field** accounts for much of it. The [paired training study](impact_replication.md) used 32 new systems, two amplitudes, three ways of presenting the same number of noisy terminal observations and 27 architectures. Each model saw four commands per training trajectory. With Fixed and Live the only change in the code is which angle supplies the features in the velocity update. Both models are trained from the same initialization. Fixed always uses the start. Live uses the most recent predicted angles. Both predict a matrix of coefficients using just the history of command types and durations.

![Prediction error by model and amplitude, including failures of the short checks](../results/sweeps/impact.png)

With independent training trajectories, mean 16-step RMSE on Mild fell by **.39231** for Liquid, paired 95% interval [.38368, .40093], 32 of 32 improvements. The excess error above four-step RMSE fell by .30115 [.29383, .30846]. Both Holm probabilities were .00000168 over the 3,600 comparisons. Fixed failed the short fit threshold on every Strong draw. Its comparison there cannot establish an extrapolation benefit.

| Model | Mild 4 | Mild response at 4 | Mild 16 | Strong 4 | Strong 16 | Strong 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Liquid | .417 | .005 | .739 | .965 | 1.005 | 1.007 |
| Fixed Liquid | .115 | .922 | .450 | .906 | 1.386 | 1.419 |
| Live Liquid | .024 | .997 | .058 | .060 | .620 | 1.195 |
| Live SwiGLU | .024 | .997 | .056 | .060 | .616 | 1.195 |
| Live GRU | .025 | .996 | .060 | .062 | .635 | 1.212 |
| Live CfC | .024 | .997 | .057 | .060 | .620 | 1.203 |
| Live table, 64 parameters | .013 | .999 | .031 | .027 | .400 | 1.062 |
| Tied, 8 parameters | .005 | 1.000 | .010 | .009 | .184 | .801 |

Entries other than response are mean per-system RMSE. Raw Liquid failed the combined short tests on every draw in this panel. Its longer results are descriptive. The first four Live models differ in the second Transformer sublayer. The table replaces the entire Transformer with four learned arrays, without supplying the true axes. Tied is given the correct wiring and field form. A Live state update still needs sequential evaluation when SwiGLU supplies the coefficients.

Across the two amplitudes and three training designs **none of 18** Live Liquid comparisons with the three other Live hybrids reached a 16-step decision. The Live table beat Live Liquid in all six, including on short error and the excess error. On Strong IID data its 16-step advantage was .22043 [.20494, .23593] in 32 of 32 pairs. Even that table averaged worse than a zero forecast at 32 Strong commands.

Using shared starts in training, or additionally upweighting the difference between responses ninefold, did little for Raw Liquid. The ordinary Mild short RMSE test passed all 96 attempts. The replacement check passed zero, zero and one of the 32 systems with independent, paired and reweighted trajectories respectively. Among 24 comparisons of the four Live hybrids across training methods, the later method improved 16-step predictions in none and worsened them in five. All comparisons use the same number of scalar readings.

[Inputs and architecture changes](impact_pilot.md) · [All means](../results/sweeps/impact_replication/means.csv) · [Paired decisions](../results/sweeps/impact_replication/contrasts.csv) · [Individual differences](../results/sweeps/impact_replication/contrast_seeds.csv)

## What is in the frozen weights?

The [same-weight test](impact_reduction_replication.md) used a fresh bank of paired commands and **zero additional training readings**. Replace each history-dependent coefficient generator by its mean over the distribution of training prefixes at a fixed current type. This gives a 64-number table for each trained network. Then choose the stronger cross-axis block for each command, impose the form of a circle and normalize its radius. The inferred assignment was always correct for the tested Live networks and tables. Neither the axes nor any observations of the true field entered these reductions.

![Each constraint added to a frozen network or table, measured on fresh 16-step and 32-step tests](../results/sweeps/impact_reduction.png)

| Model trained on independent Strong examples | Original | Mean | Axis | Circle | Unit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Live Liquid | .6157 | .6003 | .3986 | .3365 | .2822 |
| Live SwiGLU | .6125 | .6025 | .4002 | .3392 | .2857 |
| Live GRU | .6318 | .6037 | .4019 | .3436 | .2857 |
| Live CfC | .6098 | .5993 | .3953 | .3343 | .2802 |
| Live table | .3979 | unchanged | .2385 | .1809 | .1277 |

Entries are mean RMSE over 32 systems at 16 Strong commands. The primary Liquid comparison of Unit with Mean improved by **.31816** [.29093, .34539], 32 of 32 wins and Holm probability .00000101 over 2,160 tests. At 32 steps the original and Unit Liquid forecasts gave 1.1966 and .8949. The original and Unit table gave 1.0450 and .6614. These are effects of progressively stronger assumptions on the same fitted tensors.

There is a [projection identity](impact_reduction_pilot.md#one-loss-that-averaging-always-improves) for the local velocity error on true states. In the Strong IID condition, averaging removed 7.6% of that error in Liquid and 13.6% in GRU on average. There is no corresponding theorem for the terminal prediction. Of 48 forecast comparisons of Mean versus the unreduced network at 16 steps only three showed an improvement meeting the criteria. Choosing one cross-axis block improved on Mean in 48, fitting a circle on top of that helped in 39 and constraining its radius helped in 48. All 48 comparisons include the same 32 systems under varied training and testing conditions. They are dependent.

The projected table beat the original Tied model at 16 steps in all 12 panels. In the displayed condition the errors were .1277 and .1907, with the lower error on 31 of 32 draws. The [Tied training rule](../mixing/models.py) fits free sine and cosine coefficients per command. This left an important mismatch in how the two models were scored.

[Reduction means](../results/sweeps/impact_reduction_replication/means.csv) · [Local error components](../results/sweeps/impact_reduction_replication/local.csv) · [Paired decisions](../results/sweeps/impact_reduction_replication/contrasts.csv)

### When both radius constraints match

In a [separate follow-up](impact_radius.md) using the very same test paths, we normalized Tied too. This removed 49.7% of its local squared coefficient error under Strong IID training. At 16 Strong commands the RMSE fell from .1907 to **.1384**, 32 improvements in 32 pairs, mean benefit .05229 [.04033, .06425]. The corresponding comparison with the projected table now gave .1384 versus .1277. Tied won 11 of 32 pairs, a mean disadvantage of .01070 with marginal 95% interval [.00036, .02105]. This missed both the 10% effect size requirement and the corrected probability threshold.

Across all twelve panels at 16 steps the normalized Tied and normalized table comparison passed in neither direction. This does not establish equivalence. Normalized Tied beat each of the four normalized hybrids on all twelve panels and improved on its own unnormalized predictions on eleven. The available evidence favors estimating the motion geometry, with little reason here to prefer a large history-dependent coefficient network.

[Matched scores](../results/sweeps/impact_radius/means.csv) · [All 288 decisions](../results/sweeps/impact_radius/contrasts.csv)

## How many extra steps does one more bit of initial precision buy?

[Two decision problems](mixing_sensitivity.md) · [1,746 numerical intervals](../results/sweeps/mixing_sensitivity/bounds.csv) · [Implementation](../scripts/mixing_sensitivity.py)

Use the exact Strong equations and phases, fully observed commands and a fresh terminal question. In the first problem add a wrapped Gaussian error of standard deviation $1/D$ to each initial angle. In the second give an exact reset but bound the root mean squared norm of a predictor's gradient in that reset by $D$. For each problem price the optimal prediction from the averaged Fourier powers. The Gaussian response attenuates each mode exponentially in squared frequency. The optimal gradient-constrained forecast shrinks each coefficient by a rational factor.

| $D$ | First step with optimal MSE above .5 under reset noise | First step with optimal MSE above .5 under gradient limit |
| ---: | ---: | ---: |
| 2 | 4 | 17 |
| 4 | 9 | 22 |
| 8 | 14 | 28 |
| 16 | 19 | 33 |
| 32 | 24 | 38 |
| 64 | 29 | 44 |
| 128 | 34 | 49 |
| 256 | 39 | 54–56 |
| 512 | 44 | 59–66 |
| 1,024 | 49 | 63 or later |

At every doubling in this table the reset-noise horizon increases by **five commands**. For example, at $D=1024$ the intervals for MSE at 48 and 49 are [.4835, .4898] and [.5037, .5104], rounded outwards. In the gradient case a budget of 128 has its transition at the very same step 49. Repeating that numerical ratio at larger sizes would require tighter bounds. The grid loses power on leaving the square of radius 8,192. The uncertainty reflects censoring, aliasing, binning and scalar optimization, with no rigorous floating-point error certificate. The largest mass discrepancy and removed negative mass were each below $4.5\times10^{-15}$.

![Optimal MSE rises with forecast length for a noisy reset or a limit on input gradients.](../results/sweeps/mixing_sensitivity.png)

## From learning a coefficient to learning an entire velocity

[Unknown curves and theorem](curves.md) · [Adaptive experiment](curves_adaptive.md) · [Learning lower bound](curves_lower.md) · [Stability](curves_robust.md) · [Attention depth](curves_depth.md) · [Revisiting past pulses](curves_reads.md) · [Varying memory](curves_schedule.md)

The earlier example required fitting four phases. The new model hides which coordinate moves as well as the direction in five dimensions that turns a supplied control into motion. Norm and speed are both fixed. This keeps the random amounts of local stretching comparable while allowing infinitely many unknowns. A scalar noisy terminal reading can be used to calibrate the flow. The proposed theorem prices the competing demands of spatial coverage, noise and length of the calibration path. Its proof depends on a hidden twist in the tangent field and on a learning strategy that amplifies a measured difference on purpose.

The memory question changes when a recurrent predictor can read a fraction of the original inputs again. At the critical costs for calibration and memory, rereading half the pulses gives proposed limiting MSE $5/8$. Each constraint in isolation gives $1/2$. They act on two overlapping portions of the same growth history. The proof concerns indexed reads and specified forms of raw input retention, with no automatic extension to learned attention keys. These are research drafts pending mathematical review.

### Independent estimate of the horizon

[Two Poisson equations](mixing_growth.md) · [Eight discretizations](../results/sweeps/mixing_growth/growth.csv) · [Three independent checks](../results/sweeps/mixing_growth/errors.csv)

Numerically the log growth per Strong command is $\lambda\simeq .13515872$ and its asymptotic standard deviation is $\nu\simeq .37587431$. We used no forecast errors to obtain these two numbers. On the largest grid the estimated errors from the two equation residuals are below $6.8\times10^{-11}$ and $1.3\times10^{-8}$ respectively, without a formal bound on machine rounding. Integrating the variance of just the first shear would omit serial dependence.

Thus the leading half-error horizon is **5.1284 commands per bit in each angle** in the long-run limit. The finite increments of five are close to that rate. The same calculation gives .3900 working bits per command in the asymptotic peak-storage problem for two angles. For a [schedule that can shrink](curves_storage.md) the leading **sum** of working bits over a word of length $m$ with no rereads is about $.1950m^2$. These statements allow an order-$\sqrt m$ uncertainty region in the location of the forecast transition and do not predict how many fixed-point bits a short practical implementation needs.

### Multiple sources of uncertainty on a single path

[Observation model and error analysis](mixing_kicks.md) · [871 estimates with simultaneous intervals](../results/sweeps/mixing_kicks/means.csv) · [Sampler](../scripts/mixing_paths.py)

How much does the same difficulty affect different parts of a forecast? Take the Strong sine system with **known** dynamics. Hide independent Gaussian shifts in both coordinates from the forecaster. For a perturbation with $j$ commands to go, set its standard deviation per angle to $\exp(-\lambda j)$, matching the usual growth over the remaining commands. The best MSE is a joint expectation over one backward path of integer Fourier frequencies. Independent perturbations act on overlapping portions of that path.

| Commands | Start only | Midpoint only | Both | Both, threshold approximation |
| ---: | ---: | ---: | ---: | ---: |
| 16 | .5856 | .6028 | .7550 | .6497 |
| 64 | .5509 | .5679 | .6969 | .6436 |
| 256 | .5262 | .5363 | .6598 | .6342 |
| 1,024 | .5128 | .5192 | .6423 | .6302 |
| 2,048 | .5084 | .5128 | **.6372** | .6286 |
| Predicted limit | .5000 | .5000 | .6250 | .6250 |

The fourth data column replaces gradual attenuation by a hard cutoff on log frequency. At 2,048 commands the interval for the two actual shifts is [.6322, .6423]. Even this length **does not reach the limit** to the precision of the calculation. Moving the second perturbation to one quarter or three quarters of the remaining path gives .6816 and .5934, respectively, with predictions of $2/3$ and $7/12$ in the limit.

For perturbations at **every** position including the start and very end, multiply all the standard deviations by $\exp(-\nu\sqrt m)$ for total length $m$. The MSE at 2,048 is .3544 [.3494, .3595], compared with .1634 [.1583, .1685] under only the initial perturbation at that precision. The continuous limit predicts .3173 and .1587 respectively. Counting just whether the log frequency ever exceeds the threshold gives .3141 [.3090, .3191]. A path can accumulate many small losses without ever passing that threshold.

![Single and repeated disturbances in a known system. Shading includes sampling and kernel approximation error.](../results/sweeps/mixing_kicks.png)

The 262,144 paths use integer coordinates with 536,870,912 recorded transitions. We approximate large shift probabilities with a discrete distribution sampled by integer rejection. The largest simultaneous bias allowance is .000592 after rounding up. The two-sided sampling allowance is .004473, jointly across times, questions and approximation costs. This calculation assumes independent random draws and excludes arithmetic roundoff. All 96 overlaps with the separate finite grid calculation passed. No point estimate missed a grid interval by more than .001073. This checks a prediction about how growth accumulates in a known system. Unknown functions and restricted internal memory enter the preceding theoretical argument through additional steps that this simulation cannot validate.

## Does a liquid graft help learn a rule for coupled motion?

In [two linked studies](curves_replication.md) the learner saw noisy terminal readings after four commands. A hidden rule determines which of two angles moves and how that motion depends on the other angle. We drew 32 new systems in each of six conditions. All methods used the same examples within each draw. The [first study](curves_pilot.md) tested 21 architectures. The [second](velnorm_pilot.md) changed three restrictions on a velocity predictor in four Transformer variants, adding 28 architectures.

**The coupling pattern helped.** For Strong Loops, the primary test, restricting learned tables of frequencies through seven to exclude each coordinate's effect on itself (Cross7) lowered 16-command RMSE from .84212 to .62120 compared with the unrestricted Full7. The improvement was .22091 [.19992, .24191], 32/32 wins, Holm-adjusted sign probability .00000350. Four-command RMSE already improved by .14296. The extra improvement over that was .07795 [.05888, .09703], 31 wins and adjusted probability .0000821. Five of six 16-command comparisons passed. On Strong Circle no Full7 fit met both short criteria. The table methods encode domain knowledge about the motion, with no attention or recurrent neural sublayer.

![Matched errors and eligibility after capping the liquid velocity predictor](../results/sweeps/curve_coupling.png)

**The cap prevented specific numerical failures.** All 32 unrestricted Series Liquid fits on Strong Circle failed a double-precision check of whether predictions depend on the size of the batch. Keeping the root mean square field and its derivative within the known bounds changed this to zero failures (adjusted probability .00000350). None of the 32 capped fits met both short criteria on Strong Circle. The same change on Strong Ripple and Strong Loops also eliminated all 32 failures each, with only 5 and 14 eligible fits left. Passing a numerical check says little about learning the short task.

Of 180 matched comparisons of Liquid with SwiGLU, GRU or CfC across heads and conditions, **101** had 32 eligible pairs for long forecasts. No matched 16-command RMSE difference passed. The only decisions among these comparisons were six higher failure rates and nine larger discrepancies under subdivision with Liquid. A missing pair blocks an inference. The result leaves open the performance of more reliably trained variants.

The 9,408 first attempts produced 8,767 successful fits, 6,361 eligible fits and 641 batch-shape failures. Replay reproduced 484,780,032 scalar predictions exactly on completed fits. Failure diagnostics are separate and never upgrade a failed fit. Of the [7,506 planned tests](../results/sweeps/curves_replication/contrasts.csv), 1,914 met the criteria in one direction or the other. [All 26,688 seed pairs](../results/sweeps/curves_replication/contrast_seeds.csv) · [Original means](../results/sweeps/curves_replication/means.csv) · [Restricted means](../results/sweeps/velnorm_replication/means.csv)

## Which frequencies should a learned motion law keep?

[Conditional moments and pilot](curves_identification.md) · [32-system design](curves_identification_replication.md) · [Means](../results/sweeps/curves_identification_replication/means.csv) · [960 comparisons](../results/sweeps/curves_identification_replication/contrasts.csv) · [Paired changes](../results/sweeps/curves_identification_replication/contrast_seeds.csv)

These learners received the **same** 32,768 noisy terminal scalars from four-command paths as the 49 neural and table candidates. Every stored example was checked against the parent data. Infer the balanced assignment from responses predicted without command directions, then fit coefficients of the moving coordinate from the actual controls. Smooth starts with a moment estimate projected onto a speed ball. Cold starts from zero. Both then fit all 300 coefficients via nonlinear least squares. Select starts with Smooth, applies a group threshold and refits.

| Geometry | Cold | Smooth | Select | Soft Select | Coefficients after selection |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mild Circle | .0448 | .0448 | **.0164** | .0164 | 40 |
| Strong Circle | .3213 | .3213 | **.1615** | .1496 | 40 |
| Mild Ripple | .0452 | .0452 | **.0257** | .0257 | 100 |
| Strong Ripple | .2970 | .2970 | **.1974** | .1958 | 100 |
| Mild Loops | .0508 | .0508 | .0589 | .0589 | 192.81 |
| Strong Loops | .4978 | .4978 | .4964 | .4865 | 248.75 |

Entries are 16-command RMSE averaged over systems, except the last column. Bold marks Select improvements over Smooth meeting all criteria at this horizon. The predeclared Strong Ripple comparison favored Select on all 32 draws, mean reduction .09961, paired 95% interval [.08897, .11026], Holm-adjusted $p=4.47\times10^{-7}$. The reduction beyond the short fit was .09111 [.08067, .10155]. Smooth and Cold were nearly identical here. The evidence supports pruning on this law without demonstrating a special advantage for the projected initialization.

On Strong Loops, which is generally outside the seven-frequency basis, the corresponding change was .00146 with 18 wins and no decision. On Mild Loops selection **hurt**. Using the local covariance to attenuate predictions did not yield a qualifying 16-step gain over unattenuated Select on any of the six tasks. Select beat Cross7 on every task at 16. That comparison changes the optimizer and how much structure is imposed. It cannot isolate a benefit of feature selection.

All 192 system and task combinations recovered the wiring. The 1,536 fitted estimates and 22,464 scored conditions replayed. No test prediction differed by more than $1.64\times10^{-7}$ between arithmetic checks. The [source](../scripts/curves_identification.py) stores the incremental time for selection and refitting separately. Deploying Select from scratch also requires the earlier estimation stages.

![Starting the full fit from zero or a projected estimate gave similar errors. Group selection improved the two finite harmonic laws.](../results/sweeps/curves_identification.png)

## Can a better measurement buy a longer forecast?

[Probe construction](curves_active.md) · [Predeclared tests](curves_active_replication.md) · [Means and gates](../results/sweeps/curves_active_replication/means.csv) · [All 4,824 decisions](../results/sweeps/curves_active_replication/contrasts.csv) · [Draws](../results/sweeps/curves_active_replication/contrast_seeds.csv)

This time the learner may choose resets, commands and the terminal question. It still receives a single scalar with standard deviation .2 noise. Both Repeat and Stretch are adaptive. They use paired positive and negative probes to measure four directions perpendicular to a current estimate of velocity. Repeat reuses the first command. Stretch alternates which angle moves, using nearby fitted velocities to estimate how to magnify a small displacement. The difference is large even though **every pair has matching numbers of scalar readings and commands**.

At 32,768 labels, 64 locations per type and cap four, both use 69,272 commands. The nominal linear gain of the four-command probe is four for Repeat and 33 for Stretch. After calibration, both interpolate with the same normalized periodic cubic and simulate at the current predicted angles. Test paths are independent with Strong controls.

| Law | 4 Repeat | 4 Stretch | 16 Repeat | 16 Stretch | 32 Repeat | 32 Stretch | 48 Repeat | 48 Stretch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Circle | .0252 | .0031 | .3755 | .0739 | 1.0378 | .5730 | 1.3082 | 1.0403 |
| Ripple | .0253 | .0033 | .3415 | .0786 | .9677 | .5325 | 1.2653 | .9988 |
| Loops | .0246 | .0037 | .3120 | **.0826** | .8576 | .4907 | 1.1713 | .9214 |

The columns give average RMSE at the indicated test length. The **primary Loops contrast** at 16 commands favored Stretch on 32 of 32 systems. The paired reduction was .22937 [.22143, .23732], Holm-adjusted $p=2.25\times10^{-6}$. Even after subtracting each procedure's four-step error the advantage was .20851 [.20045, .21658]. The replacement response at 16 rose from .9010 to .9929. All three laws passed the 16, 32 and 48-step paired criteria here. At 48 the absolute error is already near or above a zero predictor's RMSE of one. A paired improvement is a weaker result than a good forecast.

![With matched calibration budgets, Stretch reduces error across three laws, with degradation at longer lengths.](../results/sweeps/curves_active.png)

### The limit of simply amplifying more

Across 84 equal-cost Stretch versus Repeat pairs, 67 favored Stretch at horizon 16 and all 67 passed the increase-in-error criterion too. No 16-step pair favored Repeat. By 48 only 33 of 84 comparisons favored Stretch. All 7,296 fits passed both short gates. No wiring mistakes occurred. At 24, 32 and 48 there were respectively 93, 260 and 439 fits with a discrepancy over $10^{-5}$ between ordinary double and extended arithmetic. The corresponding comparisons were disqualified at that length. The separate [higher precision check](curves_active_precision.md) leaves these decisions untouched.

At 32,768 labels and 64 nodes increasing the cap from four to eight while retaining Stretch reduced 16-step RMSE from .0739 to .0026 on Circle and from .0786 to .0405 on Ripple. It increased to .1064 on Loops with no decision. The longer design used 117,944 commands. Across the three laws with 131,072 labels and cap eight, changing **only** grid density from 128 to 256 points per type took 16-step Stretch errors from .0015, .0043 and .0153 up to .4052, .4383 and .4062. Every one of 32 draws on each law favored the coarser grid. An estimator with more spatial resolution can start the amplification with fewer, noisier readings of direction at every point. Which part of this process fails first needs a separate intervention.

These results concern active measurement in a controlled system. They do not turn the new learner into a direct competitor on a fixed set of recorded paths. The four-command iid experiment above answers the latter question.

### A separate arithmetic check over 32 systems

The [decimal replay](curves_active_precision.md) recomputed the largest discrepancy of each fit at each length and all other values where double and extended differed by more than $10^{-5}$. The 65- and 105-digit results agreed on conversion to binary64 for all 142,322 selected responses. Of the 99,338 flagged differences, 81,001 came from Base, 10,217 from Single, 8,120 from Stretch and none from Repeat. In the largest absolute discrepancy from extended precision on [draw 62126](../results/sweeps/curves_active_precision_replication/62126/checks.csv), Ripple, 131,072 labels, 256 nodes, cap eight, word 733 at 48 commands, ordinary double gave $-1.358$, extended gave $-1.256$, and both decimal evaluations gave $+1.389$. More precision can change even the sign. This is error **in evaluating the fitted system**, distinct from error in learning it.

Among the inspected responses no extended deviation from the high-precision calculation exceeded $5.7\times10^{-10}$ through length 16. At 24 the largest was below $3\times10^{-6}$. At 32 and 48 respectively, two and 3,316 inspected values missed by more than .001. Selection by disagreement cannot exclude cases where the two conventional implementations agree on the same wrong answer. The published score tables still use the originally specified arithmetic and the comparisons retain every original exclusion.

## Which direction estimate broke the fine grid?

[Two-location intervention](curves_window.md) · [Replication](curves_window_replication.md) · [Means](../results/sweeps/curves_window_replication/means.csv) · [4,608 paired tests](../results/sweeps/curves_window_replication/contrasts.csv) · [Directions at each stage](../results/sweeps/curves_window_replication/alignment.csv)

Stretch needs a direction at the site under calibration and another at a common reference point for the other angle. The latter estimate is reused at many sites. After taking identical initial readings, change just the choice of neighbors for estimating each slope. On 32 fresh systems, take 131,072 scalar readings at 256 locations per type with cap eight (474,296 commands). The entries are mean 16-command RMSE.

| Law | Adjacent | Pool at site | Pool at reference | Pool at both | Use both true directions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Circle | .2904† | .2041 | .0082 | .0015 | .0015 |
| Ripple | .2915 | .2109 | .0332 | .0178 | .0184 |
| Loops | .3542 | .2962 | .0962 | **.0749** | .0734 |

The Loops primary reduction was .27925 [.22005, .33844], 32 of 32 wins, Holm-adjusted $p=2.15\times10^{-6}$. For the increase from length four to 16 the reduction was .24000 [.19365, .28635]. Changing the shared reference alone gave a .25795 reduction, against .05796 when changing only the site. Estimated mean cosine at the reference in round two increased from .545 to .992. At that round the site direction has yet to be used.

The reference directions from the simulator are a privileged diagnostic. Even using both true directions gave no qualifying reduction over Pool on Loops here. At 128 locations, Pool at both gave **.00836**, beating the finer grid on every draw. The remaining deficit at 256 locations involves more than a bad choice of slopes. The higher density also changes the number of readings contributing to each estimate of velocity.

![Sharing a more precise estimate gives most of the reduction on Loops. The coarser grid still forecasts better.](../results/sweeps/curves_window.png)

All 4,800 fits passed the short gates and recovered the axis assignments. †One Circle fit in the Adjacent column failed the arithmetic check at 16, disqualifying its corresponding comparisons. On draw 62227 word 282 the error between ordinary and extended precision was $1.96\times10^{-5}$. An independent calculation at 65 and 105 digits agreed on rounding, within $6.6\times10^{-9}$ of the extended result. The gate stays closed. At horizons 24, 32 and 48, seven, ten and 29 fits respectively failed this check. Every fit, command and noisy reading replayed.
