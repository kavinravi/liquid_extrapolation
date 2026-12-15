# Coupled Electric Drives at a finer time resolution

**14 December 2026 UTC. New physical follow-up.** This design follows the [fixed-clock interpolation result](fractional_replication.md). Only input values, array names, shapes and the documentation were inspected to design it. The goal is to ask whether extra times **within the same known command** can be predicted from models that saw only coarse endpoints. There are no intermediate measurements given to any model. Using endpoints from the same physical system makes this a time-resolution test. It is not evidence for arbitrary changes in dynamics.

## Source and indexing

Use the [Uppsala data](https://uu.diva-portal.org/smash/get/diva2:1165531/FULLTEXT01.zip) by T. Wigren and M. Schoukens, *Coupled Electric Drives Data Set and Reference Models*, Uppsala University, Department of Information Technology, technical report 2017-024 (2017), sections 1 and 2. The [benchmark description](https://www.nonlinearbenchmark.org/benchmarks/coupled-electric-drives) describes a belt, pulley and motors with a sensor insensitive to the sign of rotation. Its [standard Python split](https://github.com/MaartenSchoukens/nonlinear_benchmarks/blob/master/nonlinear_benchmarks/benchmarks.py#L43-L91) uses the last 100 of 500 samples on two amplitude-modulated records. We use those two as our primary test records. The three binary records have exactly proportional commands, so we also report them as a separate descriptive group. This is a custom pooled training protocol with coarse supervision. **No leaderboard comparison.** The SHA-256 of the original archive is 4379a002295891865ebbf9da15fd1ce253c4ba6586954db525ed6d63d8bb223e.

Zero-based indices. Interpret $u[k]$ as a held voltage from sample $k$ to $k+1$. Compare the resulting endpoint to $z[k+1]$. A recording has a 20 ms sample period and a nominal 100 ms command grid. The report does not establish exact analog latency. As a sensitivity check also score these fixed predictions against $z[k]$ on the same interior steps. Do not fit, select or rotate by test alignment. On the two amplitude-modulated records, sample **349** differs from both adjacent levels in an otherwise exact five-sample grid. Exclude that region. Check exact constancy for every block used.

| Region | Inputs used | Outputs |
| --- | --- | --- |
| Train | 0 through 249 | 5, 10, …, 250 |
| Validation | 0 through 339 | 255, 260, …, 340 |
| Test initialization | 350 through 399 with a fresh zero state | None supplied |
| Test | 400 through 499 | 401 through 499 for the primary alignment |

Fit all five recordings jointly. A training batch contains those same five prefixes, always in the order 1, 2, 3, 11, 12. Each fit uses **250 distinct coarse labels** 384 times at width 12. No tuning or seed selection. Use the [same harness](harness.md), with a single validation condition and model-specific input encoding $[u/2,0.1]$. The time ratio in the cell is one at 0.1 seconds. Keep the output in the published units. The final 18 coarse validation steps determine qualification at half the RMS of always predicting zero. The warm prefix contains previously seen inputs. Its predictions are archived but it contributes no validation errors. All inference starts from zero with no measured state or response as input.

## Architecture choices

Use the [fixed-step](fractional.md) GRU and feedback models with event attention, separately with signed linear output, magnitude of the signed output, or magnitude of the odd component $s(u)=(f(u)-f(-u))/2$. The latter costs two evaluations with shared weights. Magnitude implements the unsigned sensor. Antisymmetry adds a prior about the reversal of rotation and can be wrong with asymmetric friction, offsets or an unknown initial state. Include pointwise GRU and feedback, input-only relaxation, the damped-pair model and a token SwiGLU Transformer, all with the odd prior and magnitude readout. The [configuration](../configs/drive_dev.json) has 132 fits.

## Finer predictions

Use the **same coarse history** and identical predicted endpoints in every interpolation rule. At each command start obtain a signed model prediction $s_0$ at that time and predictions $s_1,s_2,s_3$ after extending the **current held voltage** for one, two or three whole steps. No actual future voltage or measurement enters these calculations. Use $s_{-1}$ from the real input history only. Score times 0.2, 0.4, 0.6, 0.8 of the current step. Include left and right endpoints as constant predictors, linear, quadratic, cubic and the centered cubic through $-1,0,1,2$. The centered rule needs the same two forward evaluations as quadratic, plus a past state. For each polynomial compare applying magnitude before interpolation to applying it after interpolation in the signed coordinate. Do not clamp a negative prediction from an interpolation of magnitudes. The linear-head models have identical predictions under this change. A full command has its true duration throughout all coarse histories. This evaluates **dense output**. It differs from carrying a fractional hidden state into the next command.

Fit a rectified linear finite impulse response on the same endpoints, and a stable third-order continuous-time linear filter with magnitude readout, using the physics as a prior and training labels only. Include a mean response and plain linear regression. Record all restart results. No reference uses coefficients identified from the published test measurements. Keep all measured data and example-level predictions private. Publish compact scores and digests.

## Deciding what transfers

Use all **160** primary interior measurements together per seed (two records, twenty commands, four interior points), plus separate groups for the 38 coarse endpoints, each record, and the three binary inputs. The first four primary models are the odd GRU and feedback, with and without event attention. Specify two Holm families.

1. Does interpolation of the signed coordinate before taking magnitude help? For each of the four models compare signed versus magnitude interpolation with both the linear and quadratic rules. Eight comparisons.
2. Does signed quadratic beat signed linear and signed centered cubic? Two controls for each of the four models, eight comparisons. Linear is cheaper. Centered cubic matches the forward-call budget.

For each paired difference use control RMSE minus candidate RMSE, an individual paired 95% Student interval and two-sided exact paired sign reversals across twelve training seeds. Require all 12 ID passes on the model, finite outcomes, at least 10% mean improvement, positive lower interval endpoint, adjusted p below 0.05, and no mean reversal on the three binary records or under the one-sample timing sensitivity for the primary records. Keep failed or missing tests as p = 1. Treat any restart of an otherwise failed neural fit as descriptive. The 12 seeds measure fitting variability on these same paths. They confer no independence on the measurements or physical systems. Report the strong physical references alongside any positive result. No general performance claim from a single device.

Open the withheld outputs only after the model checks, full fit replay and reference checks. Keep the original outputs and log anomalies.
