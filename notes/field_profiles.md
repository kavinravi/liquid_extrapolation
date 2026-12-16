# Does feedback help when the training frequencies change?

16 December 2026 UTC · [Flow and equation](fieldpath.md) · [Data and two transfers](flux_pilot.md) · [Waveform groups](flux_groups.md) · [Fixed regression](../scripts/field_controls.py) · [Checks](../tests/test_field_controls.py) · [Development table](../results/sweeps/flux_pilot_profiles.csv)

## Design observation

On 3C92 only, flexible feedforward replacements did worse than a simple bank of fixed magnetic operators on the Dense test. A subsequent screen of 192 settings per training band motivated a single comparison that keeps the number of features, the output solver, the equilibrium and the rate at equilibrium fixed. We already know the original development results. The table gives reductions in long-step trajectory RMSE of positive feedback versus zero, in percent. All these fits qualified on the usual validation check. The three columns at each frequency give the diagonal penalties.

| Time constant, ticks | Dense .0001 | Dense .001 | Dense .01 | Fast .0001 | Fast .001 | Fast .01 |
|---|---:|---:|---:|---:|---:|---:|
| 8 | −.09 | −.13 | .01 | 13.78 | 20.29 | 17.71 |
| 32 | .95 | .54 | −.16 | 34.47 | 30.47 | 22.83 |
| 128 | −1.16 | 2.66 | 1.51 | 21.73 | 27.65 | 15.71 |
| No leak | 2.68 | 2.29 | 1.84 | 7.02 | 7.60 | 2.94 |

All 12 settings favored positive feedback on Fast. The same switch changed Dense by less than 3% in either direction. On the most favorable Fast configuration for trajectory RMSE, the feedback model still made 33 errors on 74 returns. The model using the same parameters on Dense made 22. The comparison spans settings on one material. Treating settings as independent trials would overstate confidence.

## Fixed change to the update

Use the same training bank as the [numerical controls](flux_controls.md), including the nine observations and temperature and all 16 targets on 65,536 training windows drawn with seed 131167. Start each displacement coordinate at zero before the first history displacement. Use the exact [velocity update](fieldpath.md#velocity-and-elapsed-time-in-a-feedforward-sublayer) with $d=\Delta B/R$ and $\ell=\Delta t/\tau$. Fix twelve radii as in the bank. Compare $\rho$ at +.85, 0 and −.85. In every case the exposure is $|d|+\ell$, target $m=d/(|d|+\ell)$ and feedback coefficient $a=\rho m$. Zero exposure holds the state. Keep the same timescales across all signs. A zero in the ticks column codes no leak.

Replace both Stop and Dahl in the original bank by just these twelve channels. Keep three powers of $B/0.1$, normalized speed, its sign and its product with absolute normalized speed, and eight filters of speed. Subtract values at the anchor, include a second copy times temperature and fit 52 coefficients to the error after the common linear slope. Use the same diagonal ridge regression with penalties .0001, .001 and .01. Each comparison refits the linear weights within the permitted training bank. This tests a change in the functions available to the solver. The coefficients do not have to agree across signs. It is a fixed basis control for Transformer experiments.

## Prediction before looking at the four reserved response files

Primary setting is **32 ticks and .0001**, motivated by 3C92. Use 3C95, FEC007, FEC014 and T37. In each material fit to its own Dense and Fast partitions and test on the same held slow trajectories. Exclude a claim if any compared fit fails validation. Use relative RMSE reduction, $1-\mathrm{RMSE}_{+}/\mathrm{RMSE}_{0}$ within each material and band, then average the four reductions equally. Test the following predictions separately.

1. Fast versus zero feedback. Require lower long-step error on all four materials, at least 10% mean reduction, and a mean reduction of at least 10% after leaving out any one material. Repeat against negative feedback.
2. Localization. For positive versus zero require a strictly larger effect on Fast than Dense for each material, and a mean difference of at least ten percentage points even when dropping any material. Report the signed Dense effect and whether the absolute mean is smaller than 5%. This compares two training distributions at one test distribution. Frequency, excursion sizes and measurement artifacts can all change.
3. Robustness. Repeat the direction and magnitude criteria for the primary comparison and localization on the separate waveform groups, dropping groups connected to development or fitting and weighting retained groups equally per material. As sensitivity checks report the full 36-variant panel per band and the count of settings satisfying each criterion. Do not replace the primary. No claim about new materials from a significance test on four materials, waveform rows or parameter settings.
4. Usefulness. Compare the primary positive model to the original Bank under the same validation and transfer criteria. Also report the return sign error, the error equally weighted over with-approach and opposite-approach signs and endpoint RMSE. A trajectory advantage does not count as a decision advantage. The neural comparison is separate.

Use one CPU thread with CUDA hidden, first recording, then regenerating and comparing all forecasts. Allow 40 minutes per pass and at most 4 GiB additional private storage. The development code checked the prior overlapping predictions from a separate implementation. Keep the new inputs by hash, predictions, coefficients, outputs and timers. No responses of the four confirmation materials have been inspected for this protocol.

~~~sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.field_controls pilot --record
python -m scripts.field_controls pilot
python -m scripts.field_controls confirmation --record
python -m scripts.field_controls confirmation
~~~

These commands depend on the matching private control archives, including the training windows, from the [baseline runs](flux_controls.md#rebuilding).
