# Can eight readings guide a pulse on an unfamiliar device?

17 December 2026 UTC · [Pilot](charge_pilot.md) · [Profile preparation](../scripts/varactor.py) · [Inference](../scripts/varactor_export.py) · [Decision scoring](../scripts/varactor_summary.py)

## An external family of response curves

Reserve all 51 distinct four-parameter profiles from Table 2 of [Skyworks application note 200315C](https://www.skyworksinc.com/-/media/SkyWorks/Documents/Products/1-100/Varactor_SPICE_Model_AN_200315C.pdf). Use equation 2 for the voltage dependence. These are **simulated trajectories with a manufacturer's fitted profiles**. They are neither recordings from these parts nor predictions of a complete RF circuit. The note discusses limitations of its fitted curves. We deliberately ignore series resistance, inductance, losses and parasitics beyond the parallel capacitance. Use no part identifiers, product classes or parameters as inputs.

Normalize the reverse bias to $V=(V_R-1)/3$ and capacitance to 10 pF. The time unit is the product of the external resistance and 10 pF. Over $V\in[0,1]$ set

$$
 C(V)=\frac{C_P+C_{J0}(1+(1+3V)/V_J)^{-M}}{10}
$$

with both capacitance coefficients in pF and the junction potential in volts. This family uses a different functional form from the training cubics. All these profiles decrease with voltage. Their endpoint ratios run from 1.48 to 8.65. Normalized endpoint capacitances range from .0597 to 7.112, including values outside the support used in training. Parameters and ranges were inspected before this plan. Do not use any trajectory outcome to select parts, calibration times, methods or scenarios.

## Decision

Use **one common calibration program** drawn from the pilot protocol with generator seed 166021. The eight reset voltages, sources and durations are identical across parts. Simulate two observation conditions. The primary condition treats the eight final voltage readings as in the pilot. A secondary paired check rounds each final voltage to the nearest of 1,024 evenly spaced levels in the unit interval before computing the effective capacitance. Keep reset settings and durations known. All subsequent queries start afresh. Solve the equation separately from the cubic generator by integrating the change in log distance with an adaptive eighth-order solver. Validate with direct integration in voltage and constant profiles.

Drive from zero toward one or from one toward zero. Each request is to traverse 25%, 50%, 75% or 90% of the range. Choose one duration from zero and $.14\,2^{k/8}$ for every integer $k$ from $-48$ to $56$ (106 choices). Times are rounded to float32. Each candidate is evaluated independently at the same reset voltage with the same calibration. Every predictor sees the same options. Return the **first** index minimizing predicted absolute endpoint error, without clipping, fitting a gain or estimating a new device parameter from the test. Evaluate the actual error under the simulated profile.

The primary outcome is mean excess absolute endpoint error over the best of the very same choices with the true profile. Average over the 408 requests within each training seed first. Smaller is better. Also report the absolute error, fraction within .025 of full scale, agreement with the optimal choice, mean absolute and root mean square error over all candidate endpoints and the share of adjacent predictions that reverse direction by more than .00001. Break out the two directions. Use the same gate and four-time crossings as the [original protocol](charge_measure.md) and report their denominators. An ordinary gate failure gives zero crossings. It remains in the decision averages.

## Comparisons and scope

Test every trained charge_pilot model on both observation conditions with unchanged weights and the eight untrained estimators. Compare Graft and Anchor separately with their matched alternatives and with every unstructured, multiple-update and dense control. Show the best structural estimator even if it dominates. Retain all predicted curves, all eight decisions per part per model and seed, and the anonymous synthetic observations. These 51 named profiles form one component catalog. Eight training draws reuse the same cases. Do not generalize a success rate to the device market, attach eight times as many independent observations or infer measured hardware performance. The two conditions provide no validation of a real converter or controller.

The private source PDF has SHA-256 f07a724830393d0be7c94613403983483acd80e0d6935c4e1ebd9a277aa6c9cc. The compact evaluation needs only the simulated observations. Only the eight calibration responses per device, with their indicated precision, are supplied to the ML2 inference job. The test labels stay local. CPU inference uses one thread, with CUDA disabled. Keep exact training and calibration identities. Verify predictions twice before scoring.

## Reproduction

The [simulated support](../results/sweeps/varactor_support.npy) and [simulated answers](../results/sweeps/varactor_target.npy) are sufficient for scoring the archived curves. The optional first step reads the published PDF through pypdfium2 to verify those arrays. To prepare an empty copy first, add `--record` to that step. The second and third commands run in the checked ML2 source directory, with CUDA hidden. After verifying the exported response hashes, place the export under `results/sweeps/private/`. The recording step copies the two measurement files and preserves all decisions. The final command uses only compact measurements.

~~~sh
python -m scripts.varactor varactor200315C.pdf
python -m scripts.varactor_export sweeps varactor_export results/sweeps/varactor_support.npy --record
python -m scripts.varactor_export sweeps varactor_export results/sweeps/varactor_support.npy
python -m scripts.varactor_summary --record
python -m scripts.varactor_summary
~~~

Entry $r$ in `choices.npy` corresponds to row $r$ of `fits.csv`, in order without the header. Axes after the row are profile index, direction (up, down), and requested fraction in increasing order. Values are zero-based indices in the duration list. The prediction array keeps measurement precision as the second axis, then profile, direction and duration. The accompanying JSON links its first axis to training trials. Each untrained reference gets seed −1.
