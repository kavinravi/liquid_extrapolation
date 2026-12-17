# What did the learned time constant do?

17 December 2026 UTC · [Training design](charge_pilot.md) · [Export](../scripts/charge_export.py) · [Untrained predictions](../scripts/charge_controls.py) · [Measurements](../scripts/charge_measure.py) · [Analysis](../scripts/charge_summary.py)

This supplement fixes the evaluation before training. Keep the eightfold long-program error and the fraction beating a single clock in both directions as the original comparisons. Add the [positive mixture](rate_cone.md) comparison separately. A physical average of 16 clocks is subject to that restriction. A signed 16-coordinate head is free to leave it. Both versions are trained.

## Original responses and changes to the same model

Verify one successful attempt for each fit. Recreate the training and test inputs and compare source and data hashes on ML2. Preserve all eight long-program outputs per device and the eight signed pulse outputs (rise, then fall, in order of increasing time). Verify the reported long RMSE and means of the maximum pulse errors directly from those values. The local archive retains all these measurements. The full training and evaluation arrays remain on ML2.

For each full-flow model with sixteen voltage bins, record its predicted capacitance profile per device. Require the original ML2 weights to reproduce the long and pulse outputs on CPU within .0002. This covers seven models per seed including the unanchored, raw-input and sorted dense controls. The main crossing tests always use the archived GPU outputs. The five-digit margin distinguishes scores. It is not a bound on error in the learned real-valued function.

For fixed calibration, the output is affine in the scalar state. A pulse of duration zero from 0 or 1 recovers its value at either endpoint, so these two existing **predictions** determine the entire readout. Recover that head and hold it and the predicted table fixed. Use binary64 for the following interventions. Require that reinstating the learned flow reproduces all eight pulse forecasts and every long command within .0002. Test the reconstruction also on independent short programs in [the readout checks](../tests/test_charge_export.py).

* Move with the rate from the bin occupied on entry. Reevaluate the rate 1, 4, 16, 64 or 256 times per command. Compare linear interpolation at entry with 1, 16 or 256 updates.
* Separately replace the predicted table by its mean or use only the value at the source-specific starting endpoint (zero for charge and one for discharge). Reverse the voltage order of the table while keeping the physical command fixed. Also substitute .095 for every positive duration.
* Measure RMSE between log capacitance and the true log profile at bin centers. Subtract each device's mean log error to measure distortion of shape after removing scale. Count the fraction of devices where the direction of change from lowest to highest bin is right. Never use the true profile inside a predictor.

Keep the parent model's ordinary qualification for every intervention. Count all devices and report average counts out of 256 across the eight training seeds. Check zero crossings for each fixed single-rate implementation on both directions and for the nonnegative parallel bank on the arbitrary-width test. If a check fails, audit the measurement or the model.

## What fits without a Transformer?

Use identical observed calibration tokens. None of these controls receives hidden device parameters.

1. Use a constant geometric mean of the measured segment capacitances.
2. Linearly interpolate their logs at the segment midpoints, extending by the nearest endpoint value. Sample the interpolant at 16 and 256 voltage-bin centers. For each, either solve the predicted flow or interpolate its capacitance once at command entry and freeze it there.
3. Apply the same two integration rules to the unmodified sixteen-bin Gaussian prior used by Anchor.
4. Fit the correct four-coefficient model to the eight calibration **intervals**. Write $r=|x-V_0|$, $u=|x-V_t|$. The integrals of $1,\rho,\rho^2,\rho^3$ against $d\rho/\rho$ from $u$ to $r$ are $\log(r/u)$ and $(r^k-u^k)/k$ for $k=1,2,3$. Expand the four cubic Bernstein functions in these powers of distance, reversing the basis for charging. This yields eight linear equations in the coefficients with elapsed time as response. Use nonnegative least squares with a lower bound of .0001 per coefficient. Then solve the fitted equation on the new program. This control knows the simulator family. It tests the value of precise prior knowledge in a noiseless experiment.

All eight controls report every split, the same gate and crossings. [Solver tests](../tests/test_charge_controls.py) check the integral and inversion independently. [Analysis checks](../tests/test_charge_summary.py) include failed gates, fixed tables and unrelated readouts.

## Reproduction

After the harness and exact GPU replay, run the first two commands on ML2 in the original source environment with CUDA disabled. Use an empty directory for the export. Transfer the two checked measurements to the private export directory for the recording step. The final command also works from the compact report and recorded arrays.

~~~sh
python -m scripts.charge_export sweeps charge_pilot_export --record
python -m scripts.charge_export sweeps charge_pilot_export
python -m scripts.charge_summary --record
python -m scripts.charge_summary
~~~

The coverage of this experiment is limited. At width eight, a separate four-update CPU test on seed 996518 found that the same readings in another row order could shift two smooth interpolation models by up to .000021 over a long sequence. Float64 replay eliminated this discrepancy. The ordinary harness stopped those attempts. The width-32 study uses identical checks, including the strict row permutation tolerance. The corresponding width-32 smoke test passed all 45 arms. No endpoint or fit was removed from the planned experiment.
