# Separating the input clock from continuous evolution

14 December 2026 UTC. Development replication, designed after the [18-arm pilot](exposure_pilot.md), the [same-weight intervention](duration_embedding.md) and partial results of the [context controls](interval_controls.md). Synthetic laws are known. In the first pilot all 72 models learned ID. Removing the change of the embedded duration improved fourfold error in 35 of the 36 token and hybrid trials. The unchanged true interval still went to each timed recurrence. On the cubic law the original diagonal, paired and feedback hybrids had fourfold errors .0744, .0673 and .0677. The three corresponding direct models had .0168, .0265 and .0103. The direct feedback rule captured both directions of the five-command reversal on the absolute and cubic plants, though its absolute-law final error exceeded that of the direct diagonal control. These single-seed findings motivate the comparison. They do not establish a benefit.

## Data and resources

Use all 36 models of the two pilots with the same generators, RMSE and ID check. Each model gets width 32, 768 optimizer updates, 48 warm-up steps and batch size 32. Keep the shared optimizer settings. The [configuration](../configs/exposure_replication.json) fixes 16 paired training seeds, case seed 968051, 128 independent histories per stochastic evaluation bank and evaluation batch size 64. Evaluation histories are shared across seeds and models. The four order histories are deterministic. This is 2,304 fits and 1,358,954,496 input tokens. Each law and seed has the same inputs as the corresponding other laws and all architectures trained at that seed. Check this directly. The training and evaluation cases are generated independently.

Use the four school cards under the [sweep budget](sweep_protocol.md), conditional on measured throughput and a remaining allowance sufficient for fitting and replay. Cap workers at 180 minutes each and check availability before each trial. Run forward, gradient and causality checks in advance. Preserve every attempt and all raw predictions. Verify replay, including training inputs, report hashes and checkpoint identity, before interpreting comparisons. The original CPU pilots remain separate.

## Interventions

Run the [duration projection test](duration_embedding.md) on every trained token and hybrid model, at $\alpha=1,0,-1,2$. Changes to this input projection leave the trained outputs unchanged at $1/8$. Verify equality on ID, persistent and extended sequences. All four variants get the true duration everywhere else. Here “fixed” means $\alpha=0$. Every unmarked model is the original, including all models outside the test. Each intervention uses the same checkpoint and is paired with that checkpoint's original prediction. Report negative and doubled slopes as sensitivity checks only. Do not select a slope on OOD scores.

For every original architecture, compute the order contrast, directions and last-query errors, reaggregation drift, and downstream tracer diagnostics by the [two-pilot procedure](interval_controls.md). Record the first three statistics separately. A correct contrast can conceal two incorrect signs. The [order bound](order_reversal.md) concerns the direct and local diagonal models with linear observation. It does not constrain attention models conditioning their transitions on a prefix. Check that those two commuting models have contrast below $10^{-5}$ in absolute value. For direct, local and event models with linear observation and exact interval means, flag any reaggregation drift above $10^{-5}$. Check the stored signals against a fourfold split, including unchanged, fresh and longer tests. The independent readings for the asymmetric field come from a high-accuracy numerical solver.

## Primary comparisons

Within each of the four laws use one list of 24 comparisons. The outcome is the RMSE over the full path on 96 fresh commands at $1/32$. The milder test uses 48 at $1/16$. All comparisons refer to these same commands. We count training seeds as paired units conditional on the evaluation bank. The 96 tests share **one Holm adjustment**.

| Candidate | Controls | Count per law |
| --- | --- | ---: |
| Fixed embedding of SwiGLU, GRU, liquid, hybrid diagonal, hybrid feedback, hybrid endpoint | Each corresponding original | 6 |
| Hybrid feedback | SwiGLU, GRU, liquid, hybrid diagonal, hybrid pair, hybrid endpoint | 6 |
| Fixed hybrid feedback | Fixed GRU, liquid, hybrid diagonal, hybrid pair, hybrid endpoint, with the embedding fixed in all five | 5 |
| Event feedback with linear head | Event diagonal and event reflection with linear head, feedback with normalized head, feedback with residual and normalized head, pointwise feedback with linear head | 5 |
| Direct feedback with convex linear head | Direct diagonal and direct reflection with the same head | 2 |

The first row isolates the duration embedding in already trained models. The second tests the original FFN replacement. The third tests it when the input duration shortcut is removed from both competitors. Event and direct comparisons change the way context and observation are handled. Separate a benefit from changing the observation equation from a benefit at fixed readout. The data law is especially favorable to the feedback form on the cubic system. The linear, absolute and asymmetric equations test specificity.

Use per-seed benefit equal to control RMSE minus candidate RMSE. Report both paired scores, both ID qualifications, mean benefit, a two-sided 95% paired Student interval and an exact two-sided sign-flip probability under the symmetric null. A comparison with a failed ID check or repeated attempt in either arm receives raw probability one for multiplicity correction. Missing or inconsistent evidence blocks a positive claim. Require all 16 eligible pairs, adjusted probability below .05, lower interval endpoint above zero, mean gain of at least .001 **and** at least 10% of control RMSE, and no mean reversal on the milder test. The harness's standard results against GRU, the order test and the downstream transport scores are diagnostics outside this decision rule.
