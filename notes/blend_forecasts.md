# Can an instrument measure the difference between two unfamiliar responses?

16 December 2026 UTC · [Generator and checks](../blends/__init__.py) · [First cohort](../configs/blend_a.json) · [Second cohort](../configs/blend_b.json) · [Identification rules](context_basis.md) · [Paired-device bound](context_pilot.md)

We know the two non-neural control results on the four original pilot draws. The first neural pilot is still running, no pilot predictions have been inspected and the basis models are untrained. This document fixes the mechanism test, model list and evidence rules before seeing either pilot. Use 32 fresh training draws and new device banks. Keep the cohorts together for interpretation. These are simulated devices.

## A conditional prediction

A single sensor may measure an average or a difference between physical responses. Suppose the instrument is calibrated using only that combined signal. Can a model trained on individual instruments predict the combined reading from a new command schedule? Can it still do this when the query intervals are roughly twice the longest training step?

We expect the restriction to a linear function of the **measurements**, with a potentially nonlinear function of the **commands**, to help especially on differential readings. A nonlinear learner is free to exploit regularities specific to individual systems. A linear readout calibrated using a shared basis is forced to apply the superposition rule even when training has never shown two systems in combination. This prediction does not require the physical dynamics to be linear. We also expect timed recurrence to matter most when applying that basis over longer holds to a delayed response. Each prediction can fail independently.

## What changes at test time?

Use the [same system families, 12-step observations, paired orientation, noise and restart](context_pilot.md). Train one network per family on 65,536 independent single devices to predict every next command response on a separate query after calibration. Training horizons, optimizer settings, labels and all preexisting evaluations stay fixed. Do not give the learner either true rates or an indicator of the test condition.

Each seed provides 256 paired evaluations. A and B have identical calibration and query controls, intervals and modes, but independent device draws and independent calibration noise. Each has an unseen bit determining how mode labels map to fast and slow behavior. In the twin episode flip both bits while keeping controls, base rates, noise and the reporting rule unchanged. Controls by themselves cannot distinguish the two cases. The calibration measurements are the only distinguishing information.

* ID, Mild, Longer, Equal and Uneven follow A with the original queries. Longer uses intervals .56 to .64, beyond .175 to .325 in training. Equal and Uneven are alternative subdivisions at the same physical endpoints as Longer.
* Second uses B with the same long intervals. Mean uses $(A+B)/2$, Difference uses $(A-B)/2$, and Gain uses $3A$. Combine **both** the calibration readings, including noise, and the future targets. The learner has access to one combined signal only, never the two sets of measurements or the mixing weights. The evaluation code keeps separate single-device predictions for diagnostic checks.
* Rates adds a third single device with base rates outside training. Draw both rates independently. For training support $[l,h]$ choose $[l-.8,l-.55]$ or $[h+.55,h+.8]$ with equal probability, then sample uniformly within that band. Keep calibration durations ordinary and use the same long query.

For fixed commands let $e_A,e_B$ be the forecast errors on single devices. For a predictor linear in calibration measurements the errors on the mean and difference are $(e_A+e_B)/2$ and $(e_A-e_B)/2$. Thus

$$
E_{\rm mean}^2+E_{\rm difference}^2=(E_A^2+E_B^2)/2
$$

for RMSEs pooled over the identical examples. The gain error is three times the original error. Verify these identities, response additivity and calibration swaps using saved predictions. Exact arithmetic only guarantees consistency. A severe failure can survive a rescaling or reappear through cancellation. Report error relative to the actual signal for each mixture. Effects of Gain alone do not qualify as discovery.

## Comparisons

Direct prompting uses SwiGLU, GRU, power GRU, affine, liquid, fixed-clock liquid, two stages in both blocks and two versions with the calibration measurements removed. Ridge uses SwiGLU, GRU, power GRU, affine, liquid, fixed-clock liquid, two stages in both blocks, low-rank feedback and two standalone recurrent networks. Match uses SwiGLU, GRU, liquid, affine and two stages in both blocks. The same attention trunk, width, target and supervision apply unless the model is explicitly a standalone control. [Definitions and prior art](context_prior.md).

Use three physical references. **Dictionary** picks the [closest of 180 candidate systems](context_controls.md) from the calibration alone. **Filters** uses those same 180 responses as features in the identical Ridge solver with kernel divided by feature count and diagonal penalty .001. These two do not receive the identity of the family, rates, mixing weights or membership of the test grid. **Moments** is a privileged reference using the true family and the ordinary [98-entry quadrature prior](context_controls.md). Let $C$ and $Q$ be the centered calibration and query tables for those entries with columns indexing the grid. With $s$ equal to the sum of mixture coefficients and bars denoting prior means, predict

$$
s\bar q + (QC^\top/98)(CC^\top/98+.005^2 I)^{-1}(r-s\bar c).
$$

This minimizes average squared error among affine estimators under the discrete prior. The factor from the sum of squared mixture weights cancels from signal and noise covariance because the components are independent. Use the ordinary prior even at Rates. This is neither a lower bound for nonlinear estimators nor exact for a continuous prior. Report it separately from controls without privileged information.

For each device family, compare all unordered pairs of 27 methods on the ten RMSEs, Longer minus ID, Rates minus Longer, Uneven minus Equal, and three changes in normalized error. Normalize each RMSE by that condition's RMS target. For Mean and Difference subtract the average of the two normalized single-device errors. For Gain subtract the normalized Longer error. In addition, compare each method with the exact [ignorance floor](context_pilot.md) at Longer, Mean, Difference and Rates. There are $4(351\cdot16+27\cdot4)=22,896$ comparisons. Keep the whole table, seed scores, per-device-pair predictions, calibration-swap errors and timing.

## Which results support a claim?

1. **Transfer of calibration.** Require crossing the floor on Longer and Difference. The bound concerns models denied the calibration readings. A blind control must never beat it. Compare against the two explicit neural controls with no measurements.
2. **Unseen differences.** Require Ridge to beat the same encoder with Direct prompting on Difference and the corresponding change in normalized error. Compare Match to distinguish separating the two command paths from exploiting linearity. To describe a useful new forecast also require Difference RMSE below half the RMS signal and a win on Difference over both nonprivileged physical controls. Report the comparison with Moments even if a strong physical prior already suffices.
3. **Attribution to the graft.** Compare liquid with ordinary SwiGLU, ordinary GRU, affine and the fixed-clock version within the same adaptation rule where available. An advantage on Longer must include less increase from ID. Check power GRU, two-stage, low-rank and standalone alternatives. Apply the same requirement on Difference and the normalized change to attribute a differential capability specifically to the graft. Compare delayed systems separately from Direct. A result on one law only applies to that law. Require all three delayed laws for a common claim. Use Rates and Uneven as distinct checks of transfer.

Use the 32 draws as independent units. Report means, paired differences, unadjusted two-sided 95% Student intervals on those differences and exact two-sided sign probabilities excluding exact zero ties. Correct the full family using Holm at .05. All 32 draws of both methods must qualify on ordinary calibration RMSE below half the zero predictor's error. Give other comparisons probability one for correction. Require a strictly signed interval consistent with a strict majority of all draws, a corrected probability at most .05 and a mean benefit in that direction of at least 10% of the absolute mean of the worse method and at least .002 in raw units or .01 in normalized changes. Treat a floor as qualified by construction. Use these same thresholds for losses. Preserve all first attempts and require exact replay.

## Resources

Two cohorts of 16 independent seeds, 84168–84183 and 84220–84235, are the first two consecutive blocks of length 16 starting at or after 83001 with balanced assignments across the four GPUs for all four tasks. Both use the original 2,048 updates, batch 32, width 48 and peak rate .003. Each cohort has 1,536 neural fits. Use four free ML2 RTX PRO 6000s only. Allow 160 minutes training plus 45 minutes replay per worker per cohort. Keep up to 55 GiB scratch and 35 GiB compressed in total. Run numerical references on one low-priority local CPU thread for at most an hour per cohort, including verification. Keep all inputs, predictions, checkpoints, per-step traces and verification logs. Stop on contention.
