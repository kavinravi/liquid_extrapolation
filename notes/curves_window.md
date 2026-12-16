# Why can finer calibration fail?

16 December 2026 UTC. [Original active procedure](curves_active.md) · [Implementation](../scripts/curves_window.py) · [Tests](../tests/test_curves_window.py)

When changing from 128 to 256 points per type made Stretch 8 worse on every system, it changed both the precision of the value estimates and the problem of finding a tangent from them. Vary only the latter choice. Keep resets, noise, counts, caps, update formula, gains, interpolation, forecast computation and first-stage measurements the same as in [the parent study](curves_active_replication.md). Later controls adapt to the measured data.

## Slope measurements

For spacing $\Delta=2\pi/K$ and noisy vectors $V_i$, fit a line with an intercept through a symmetric window. The slope is
$$
 \widehat w_i=
 \frac{\sum_{k=1}^H k(V_{i+k}-V_{i-k})}
 {2\Delta \sum_{k=1}^H k^2}.
$$
Use periodic indices. If independent centered errors have coordinate variance $\sigma^2$, the corresponding coordinate variance of the slope noise is $\sigma^2/(2\Delta^2\sum_{k=1}^H k^2)$. For a noiseless unit-speed curve with derivative Lipschitz constant $C$, each centered difference has dot product with the true unit tangent at least $1-C^2(k\Delta)^2/6$ by integrating the derivative. The window slope is a weighted average of such differences. Larger windows trade lower variance for distortion on tightly curved arcs. These formulas motivate the design. Errors of the adaptive estimates can be dependent, heteroscedastic and biased.

At refinement round $l\ge2$, project the direction perpendicular to the current estimated velocity and normalize it as before. Compare these choices.

* **Near** uses $H=1$ throughout. This is the original policy.
* **Pool** uses $H=\max(1,\lfloor K/(32\cdot2^{l-2})\rfloor)$. The window shrinks as accuracy is expected to improve. At 256 nodes the radii are 8, 4, 2 then 1.
* **Fixed** uses $H=\max(1,\lfloor K/32\rfloor)$ for every round.
* **Ideal** uses the true unit tangent at that node, still projecting against the estimated velocity. This requires privileged information and serves only to diagnose the derivative estimation step. Its value and forecast estimates still have to be learned.

An alternating word uses **two** estimates. The site is the point being calibrated. Its direction is used at commands 3, 5 and 7 when present. The partner is a different type chosen for the opposite axis, always at the same node zero. It supplies commands 2, 4, 6 and 8. Cross Near, Pool and Ideal independently at the two positions. Add Fixed at both, giving ten designs. In tables the site always comes first. When recording alignment to true tangents also record the potential site slope at round two, even though it becomes operative only in round three. For this diagnostic, partner membership uses the true axes. Count wiring errors separately.

## Pilot

Use Circle, Ripple and Loops with the Strong command law. Try 32,768 readings with 64 or 128 sites and cap four, and with 64 sites and cap eight. Also try 131,072 readings with 128 or 256 sites and cap eight. At each setting fit all ten policies and evaluate on 1,024 fresh paths as before. Save inputs, readings, forecasts and directional diagnostics. Use pilot 62992 with one low-priority CPU worker and allow 10 minutes including replay and 3 GiB private storage. No GPU.

One timing system 62889 suggested pooling one partner across sites may account for much of the change. At 256 nodes, eight commands and the larger budget the Loops field RMSE went from .0181 to .00148 on changing that partner alone and to .00109 on changing both. The 15 checks included direct linear regression, separate site and partner changes, recovery of the original estimates and all original commands and readings on five settings, and the return to adjacent differences in later rounds.
