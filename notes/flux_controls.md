# Comparing magnetic forecasts to simple predictors

16 December 2026 UTC · [Pilot](flux_pilot.md) · [Control code](../scripts/flux_controls.py) · [Control scores](../results/sweeps/flux_pilot_controls.csv) · [Checks](../tests/test_flux_controls.py) · [Forecast export](../scripts/flux_export.py)

Use the pilot's first training bank, draw 131167. This supplies 65,536 windows, all 16 future targets in each and the training scale. Use the same nine initial observations as each corresponding study at inference. The controls work on exactly the same positions as the neural methods. No future $H$ enters a feature or a deployment update. These are independent baselines. They do not implement the entire gain-scheduled circuit or observer in the [MagNet extrapolation preprint](https://arxiv.org/abs/2611.02222).

## Three elementary forecasts

* **Persist** carries the most recent field strength forward.
* **Slope** adds the common training projection of the change in $B$. Its coefficient is $\sum BH/\sum B^2$, using full training rows. Normalize by the RMS of training $H$ for the regression.
* **Tangent** fits a slope to the eight historical changes relative to the present. Shrink it toward Slope with a squared-displacement penalty of $(.005\ {\rm T})^2$.

All three predict zero net change at the matched return. A tie scores half an error when testing the direction of change.

## Responses fitted from the training windows

Every other control predicts a correction to Slope. Accumulate the cross-products in blocks of 1,024 windows in double precision. For design $X$ and residual $y$, solve $(G+.001D)w=X^\top y$ with $G=X^\top X$ and $D$ its diagonal with floor $10^{-12}$. Use the following choices of features.

* **Point** gets the current and initial inputs, initial field, displacement, current and initial secant speeds, temperature, time step and selected powers and products. No recurrence. It is allowed to distinguish the last approach from the first.
* **Stop** uses the changes in the first three powers of $B/0.1$ and in twelve states $q$ initialized at zero at the first historical observation. The rule is $q\gets\operatorname{clip}(q+\Delta B/R,-1,1)$, with $R$ geometrically spaced from .5 to 160 mT.
* **Dahl** replaces each stop by exponential relaxation toward $\operatorname{sign}\Delta B$ with gain $1-\exp(-|\Delta B|/R)$. The state stays fixed when $B$ does.
* **Bank** combines both state banks with the polynomial features, the signed speed, its sign and its product with its magnitude, and eight exponentially smoothed speeds. The filters initialize at zero and have time constants from one to 128 ticks on a geometric grid. Use exact updates for a constant speed on each segment. Center every column on its value at the origin, then include a second copy multiplied by scaled temperature. This gives 76 coefficients.
* **Adapt** uses Bank as a prior. Let $A$ contain its first eight feature rows for the observed history, centered on the present. Let $e$ be their observed field changes less Slope and the Bank estimate. Let $C$ be the diagonal matrix of reciprocal mean squared training features with mean square floored at $10^{-10}$. Add $CA^\top(ACA^\top+.1\cdot76 I)^{-1}e$ to the coefficients. No refit on query steps.

**Boost** fits a histogram gradient-boosting regressor to the same residuals at one uniformly sampled forecast step per training window. Include Point, Tangent and a fixed subset of Stop, Dahl and speed filters. Use scikit-learn 1.7.1, 150 iterations, learning rate .06, at most 15 leaves, at least 40 examples per leaf, L2 penalty one, no early stopping and seed 300128. The step selection uses seed 300127. Keep every training example, prediction, selected training target and staged tree loss privately. Verify all arrays on a second fit.

Only the ordinary 16 time points count toward error on each longer path. Inserting points by linear interpolation does not change the exact Stop or Dahl response at those times. Supplying measurements instead can introduce a reversal hidden between two observations. These are distinct interventions.

## Development outcomes

At 3C92, scoring the field in A/m after undoing the training-only scale gives the following values. The return column counts incorrect directions among 74 events.

| Fit on slow signals | Short validation RMSE | Coarse RMSE | Return RMSE | Return errors |
|---|---:|---:|---:|---:|
| Persist | 4.057 | 9.078 | 2.477 | 37 |
| Slope | 2.596 | 6.002 | 2.477 | 37 |
| Tangent | 2.560 | 5.196 | 2.477 | 37 |
| Point | 1.500 | 4.602 | 2.056 | 23 |
| Stop | 1.091 | 2.387 | 2.093 | 20 |
| Dahl | 1.080 | 2.368 | 2.213 | 25 |
| Bank | 0.949 | 2.267 | 2.040 | 17 |
| Adapt | 1.706 | 3.460 | 2.201 | 16 |
| Boost | 0.807 | 2.746 | 2.186 | 29 |

Boost won on ordinary short intervals. The hand-built filter bank won on the longer trajectory. Adapting it reduced errors at the return by one event while increasing overall RMSE. Reversing the sign of the incoming displacement alone made 21 errors. With high-frequency training, the lowest coarse RMSE among these methods was 5.137 for Adapt, which failed its validation check. Bank and Boost passed that check and scored 5.562 and 5.318. The two training settings use the same held slow windows.

Also report whether a model predicts both kinds of return. The exploratory split separates cases where $H$ changes with the initial direction of $B$ from changes against it, then averages the two conditional error rates. This gives a rule based only on the direction a score of .5. This split was motivated by the imbalance of 21 versus 53 cases in 3C92. It does not balance all possible cues. Include single-sign rules in both orientations using the previous field, flux density, direction, change of speed, recent change of field and a constant.

## Rebuilding

With the input directory set as in the [data protocol](flux_pilot.md), run the following on a single CPU thread in a fresh private output area. The first command creates immutable files. The second recomputes them and requires exact equality. The ML2 export reads the recorded fit directories, regenerates every training window and checks the stored scores and SHA-256 records before pooling. It records the per-waveform errors, maximum discrepancies after insertion, every return prediction, and digests of the source rows, origins and intervals. The compact mode of the summary uses the exported decision rows.

~~~sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.flux_controls pilot --record
python -m scripts.flux_controls pilot
python -m scripts.flux_export "$studies" "$private/flux_pilot_export" flux_pilot_low flux_pilot_high --record
python -m scripts.flux_export "$studies" "$private/flux_pilot_export" flux_pilot_low flux_pilot_high
python -m scripts.flux_summary
python -m scripts.flux_summary --compact
~~~
