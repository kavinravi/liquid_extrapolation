# Do thresholds make a frozen Transformer jump?

16 December 2026 UTC · [Code](../spans/__init__.py) · [Configuration](../configs/span_pilot.json) · [Original intervention](hold_pilot.md) · [Checks](../scripts/span_verify.py)

The earlier rule used one token per held command and assigned each command a number of copies. The number doubled at .325, .65 and 1.30. This creates a discontinuity even when the actual sensor response changes smoothly. Can we remove it, retain accuracy on long commands and spend less time than explicit repetition?

## Test panel

Use the same eight training draws per simulator as in the clock pilot, six original networks and 33 variants. All 1,248 trials are inference only. The case seed 153411 is new and gives 128 pairs of devices per law. Keep the original twelve calibration readings. No forecast sees the actual future duration sequence in advance.

Keep the familiar twelve-command path and hold each command for twice, four times and eight times a short duration in .28 to .32. Add three irregular paths. **Spread** samples each hold log uniformly from .175 to 2.56, **Uniform** uses the same quantiles on a linear scale, and **Alternate** switches between short and eight-piece holds. Also evaluate six paths with every duration set to .0001 below or above one of the three doubling thresholds. At each threshold compute the RMS difference between predictions for the two paths, and separately between the true responses. We perturb all twelve commands together. These are paired changes on a finite panel, not worst-case bounds.

## What to change

Keep the [frozen two-stage weights and the original Decay calculation](hold_pilot.md). For every command duration $d$ use a possibly fractional count $n$. Always leave the full interval in the recurrent update and use $d/n$ in the embedding. Duration leaves the original attention positions untouched. End, Average and Decay also use $n$ for the attention distance and mass. Average uniformly weights the intermediate first-stage responses. Decay instead uses the corresponding output rate to weight each input coordinate.

* Binary uses the old power of two. Ceil is the smallest positive integer satisfying $d/n\le .325$.
* Clip uses $\max(1,d/.325)$. Slow and Mean use $1+\max(0,d-.325)/c$ for $c=.30$ and $.25$, respectively. The shorter duration tends to $c$ as the true interval increases. All three counts are continuous. The denominator is positive. Grouped attention and the geometric ratios have finite, continuous extensions to positive real counts. A fractional count has no literal interpretation as copies.
* For each architecture include the original, Binary End, Slow End and Binary literal repetition. For the two-stage model retain all five clocks with End, Duration and Decay. Add Slow Average and Ceil repetition. To implement different integer counts inside a batch, make actual copies, pad to eight times the length **after** each path, then gather the true endpoints. Check against unpadded models. No padding can affect the selected causal forecasts.

## Interpretation and cost

Compare Spread RMSE and its increase from ID, all three paired changes, all four systems, calibration bounds, and performance relative to actual copies. For a continuity claim check the limiting calculation as well as finite differences. Test the same forecasts on Uniform, Alternate and eight-piece holds. This is an exploratory panel. Use no significance claim from it.

For a single query, use the study's first familiar example and set every query duration to 2.4. Keep the calibration inputs intact. Record five warm-ups and 25 synchronized forward timings after warm-up for the twelve long tokens. For every original also time the **pre-expanded 96 tokens** of length .30, including calibration but excluding expansion and endpoint gathering. The timing for the ragged copy implementation includes both operations. Compare with the original model on the expanded input before claiming a benefit. Report medians, forward operations on supported operators and normal ID cost separately. These are full forward passes in eager PyTorch, not a cache, kernel benchmark or closed-loop control. Cost fields and all timing samples stay attached to the same trials.

Four free ML2 RTX PRO 6000 Blackwell boards, stop on contention. Allow up to 80 minutes per worker, 45 more for replay, 22 GiB scratch and 14 GiB compressed. Preserve all timings, scores, inputs, predictions, checkpoints, trial records and hardware samples. Check source weights and require unchanged ordinary predictions within .0001, exact replay and no training updates.
