# One unknown speed for the whole trajectory

15 December 2026. Post-hoc diagnostic on the [24 readout draws](readout_replication.md) after reviewing all comparisons. This is a separate analysis. The measurement error on the blind sensor suggested a failure of committing to a single value of an unobserved parameter. Test two changes without fitting to a single switch or seeing any new training examples.

## Copying parameters into the same cell

Use the final Project calibration from the [weak equations](readout_identification.md). It assumes the same shear directions and observation modes as the 18-parameter Shear2 cell. Insert each estimated drift minus the cell's base into the residual speed slot, the two pairs of shear coefficients into the motion update, negating the second command's coefficients for the orientation convention, and half of each sensor coefficient into the measurement layer. The same weights must work for every split and trajectory. Check the result in float64 against NumPy and repeat in float32, the original training precision. Compare with turning off motion feedback (Held), truncating to one harmonic (Shear1) and replacing the integral by a left evaluation (Euler), in float32 without refitting. Reuse all 240 draws and systems, including cases where the original AdamW fit failed ID. Report the unqualified ones separately.

## Keeping multiple possibilities

On these data Project has rank six for both commands except Blind A, whose rank is one. For a rank-one A and full-rank B, retain the fitted constant first speed, both fitted B modes, the B drift and the fitted first-coordinate sensor. Impose zero on the unobserved A harmonics. Supply a prior on the remaining constant speed. This additional information matches the reduced family. The prior gives equal mass to the two signs and magnitude uniform on [.9,1.1]. Use quadrature of order eight per sign and check against order 24. Average **final readings** from multiple trajectories. Reuse each speed throughout a trajectory. Do not choose weights or command signs using any test result.

Compare to the following deterministic controls on the same measurements.

* Fix the missing speed to its average, zero.
* Fix it at plus or minus one, reporting both.
* Mix the two center speeds once for the whole path.
* Independently redraw one of these two speeds for every A token. Obtain the exact average by enumerating all sign choices, including on the 24-token chain.

For every method verify identical forecasts in the positive and negative worlds. Report paired MSE, oracle sign-only floor, excess over that floor, and consistency under subdivision. A single speed is constant over the system. A marginal distribution on speeds per token can give an incorrect law for even two successive A tokens. No hypothesis tests are added. These are descriptive checks on reused observations.

## Limits

Archive all responses, component predictions and cell parameters. Repeat the computation and verify hashes. Use one low-priority CPU thread for at most 20 minutes plus 20 minutes for verification, 2 GiB storage. No GPUs.
