# Can hidden feedback forecast which material will arrive?

14 December 2026 UTC. Development replication. The [one-seed pilot](../results/sweeps/volume_pilot_scores/scores.csv) is known. Here we fix new seeds, schedules, optimizer budget, competitors and decisions before generating this cohort. The purpose is to test an explanatory mechanism under a known transport law. A separate pilot or replication of the same generator cannot establish external validity.

## Evidence at the design stage

The [three laws](volume.md) gave 37 ID passes in 51 pilot fits. All 12 direct Transformer fits missed ID. The seven neural clocks that use history all passed on all three laws. The clock using standalone feedback had lower conditional fourfold errors than the standalone GRU in this seed (.167 vs .581, .322 vs .432 and .416 vs .475). On the two-block Transformer, feedback had **higher** mean conditional error in every law than the corresponding GRU. The matching scalar law trained by AdamW reached .055, .058 and .061. Giving a nonlinear least-squares procedure the correct family and only eight training schedules gave conditional errors below $6\times10^{-9}$ in all three cases. These single-seed results motivate the replication. They do not select a winning model.

## Data, compute and eligibility

Keep the [pilot laws and input distributions](volume_pilot.md) and use [the same 17 models](../configs/volume_replication.json). Double width to 32 and increase training to 1,536 steps, 96 warm-up steps and 32 examples per update for every trained arm, to allow the direct baselines and small coefficients more time to learn. Use no model-specific tuning. AdamW uses the harness defaults. The positive actuator parameters start with log-rate uniform on $[0,1.25]$, amplitude equal to 0.9 times sigmoid of a uniform draw on $[-0.45,1.1]$ and log-strength uniform on $[-0.35,0.8]$ where needed. For the adaptive affine control, the log-rate slope starts at zero. These parameter initials match wherever the parametrizations coincide.

The 12 training seeds give equal task counts on the four workers, selected by hash alone as [recorded](sweep_log.md). Use new case seed 958057 and 128 shared drive schedules for each split. All tasks of a seed see identical input arrays. Use independent pressure and tracer innovations when the protocol calls for fresh commands. Keep the simulator and learned volume arithmetic in double precision. Store training labels and predictions as binary32. Run on the four authorized ml2 cards if within [the total hardware limits](sweep_protocol.md). Include all 612 trials, remaining within 180 minutes per worker. Conduct an initial compatibility check on the target hardware before training. Keep any failed or interrupted attempts, per-token losses, model outputs, parameters, timing and replay. Retain both full-history models and tiny structure-aware controls even with very different cost.

## Decisions

The primary outcome per fitted clock is the square root of mean conditional MSE on the fourfold switch rate. Compute MSE exactly over **all** $2^{96}$ sign choices per pressure history using the row energies of the difference of the two material matrices. Average over the 128 pressure histories before the square root. A model only qualifies on a given seed if the original empirical ID RMSE is below half the zero-predictor ID RMSE. Require the entire associated fit and replay to be clean. A direct model that uses payload values internally has no such conditional score. Report its empirical RMSE and the ordinary harness paired results separately.

Use one family of eight paired comparisons per law, 24 in total.

1. Standalone feedback clock versus standalone GRU.
2. Feedback clock in the two-block Transformer versus GRU in the same trunk.
3. The same feedback clock versus input-conditioned affine relaxation.
4. The same feedback clock versus SwiGLU.
5. Standalone feedback clock versus the two-block feedback clock. This changes context.
6. The actuator matching the data law versus the adaptive affine clock.
7. The matching actuator versus the cubic actuator on the linear and absolute-value laws, and versus the absolute-value actuator on the cubic law.
8. The matching actuator versus cubic endpoint quadrature. The last comparison isolates quadrature only on the cubic task.

Use benefit equal to control minus candidate conditional RMSE. Report individual paired values and Student 95% intervals over seeds, conditional on the pressure test bank. Use exact two-sided sign flips with a symmetric null and Holm correction over all 24, setting unqualified tests to probability one. A pass requires 12 of 12 qualified pairs, a positive lower interval endpoint, adjusted probability below .05, mean gain at least .01 and at least 10% of the control error, and no mean reversal on the twofold shift. A result on one law or one context is specific to that setting. Recombination, double durations, persistent drives, long paths, worst-case signs, clock speed and volume errors are separate diagnostics.

## Physical and numerical controls

Use the [independent scoring code](../scripts/volume_scores.py) exercised in the pilot. It reconstructs all saved predictions using the study device, checks overlap independently, and saves the maximizing row, an attaining sign pattern and the corresponding predicted and true histories for every tested clock. The conditional calculation concerns ideal linear readout given estimated speeds. Report its numerical discrepancy on archived random traces. Measure the order probes, the rank obstruction and whether the original flux is recovered after reaggregating four equal pieces. A subdivision result concerns fixed controls. Switching tests change the controls.

Report unit speed, the true simulator and five separate direct nonlinear least-squares fits in binary64. Each fit uses only the first eight training trajectories of that seed and the same flux labels available to AdamW. Always start at rate 1.5, amplitude 0.45, strength 1 or adaptive log-rate slope zero. Fit each candidate separately with positive bounded coefficients except that the adaptive slope can have either sign. Allow up to 100 objective evaluations under SciPy's accounting, recording all calls including finite differences. All initializations and bounds are in the scoring script. Report solver status, errors and timing even when a fit fails. None of these references increases the model training seed count. The data-generating choice of a law is privileged information.
