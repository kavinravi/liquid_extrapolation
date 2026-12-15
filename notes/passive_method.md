# Recovering the scalar field from adjacent measurements

14 December 2026 UTC. The [passive bound](passive_rate.md) is existential. Here is an implementable estimator with a stronger prior than the 36 neural models in the [interval study](exposure_replication.md). Use only uniform-duration command inputs and measured mean deviations from those training records. Assume a scalar, smooth, monotone field in the residual, a constant unknown gain and a known initial rest state. No privileged field, sensor calibration, latent-state labels or changed training durations are needed.

Let $F(r)$ be the mean residual and $\phi(r)$ the terminal residual at the single training duration $h$, starting from residual $r=u-z$. Let $y_i$ denote one interval's observed $c\overline z_i$. Transform the data for a candidate gain $c$ by writing
$$
 x_i=u_i-y_i/c,\quad H=F^{-1},\quad T=\phi\circ H.
$$
For the correct gain, $x_i=F(r_i)$. The adjacent relation is
$$
 H(x_1)=u_1,\qquad H(x_{i+1})-T(x_i)=u_{i+1}-u_i .
$$
Thus the first observations identify $H$ on a central interval. **Every** pair with a central second observation gives a supervised example of $T$ at the first. For wrong gains these targets can disagree even for a linear field. Estimate the gain by minimizing the scatter about a fitted one-variable curve, including pairs after the first. This is a profile least-squares estimate. The [three-measurement argument](passive_rate.md#removing-knowledge-of-the-gain-with-a-third-command) motivates the choice of data but gives no finite-sample guarantee for this objective.

The same relation gives examples of $H$ outside its initial support whenever a preceding $T$ is available. This is key for full-amplitude commands after sign changes. Fit $F$ in that extension using input $r_i=T(x_{i-1})+u_i-u_{i-1}$ and label $x_i$. The identity $h g F'=r-\phi$ gives
$$
 g(r)=\frac{r-T(F(r))}{hF'(r)} .
$$
Represent the field by increasing piecewise linear interpolation through zero. At test time perform [exact propagation and mean integration](two_pulse.md) for this learned field using just the new command sequence and durations. No test measurements appear in the recurrence. Report the extrapolation outside visited amplitudes separately as a limitation. This procedure does not require recovering or differentiating a conditional density.

## Implementation and comparison

The [estimator](../passive/__init__.py) uses cubic splines fitted by least squares, with a double central knot to allow different curvatures on each side. For $n$ data pairs start with $\min(384,\lfloor\sqrt n\rfloor)$ equal intervals spanning the observed arguments. Omit interior knots within 0.6 cell of zero or with fewer than 13 observations between them and an edge. Require both positive and negative support. Use the first-response fit at 32,769 evenly spaced residuals in $[-1,1]$ to invert $F$ by linear interpolation.

For gain profiling take up to 4,096 records and the first four commands. Search nine equally spaced gains from the larger of .2 and the maximum first-response secant slope divided by .97 through .9. This restricts the smallest empirical slope of $F$. For each gain fit the curve $T$ on pairs with the second observation in the inferred central range. Use the mean squared residual around that curve, skipping infeasible gains with insufficient signed support. Refine within the two neighboring grid points by bounded scalar minimization. Record every evaluation. This is a heuristic for data with low noise. It need not give a unique optimum. Gain estimation does not use the true value or the plant equations.

Refit $T$ with all eligible measurements. Estimate $F$ by a spline of the first-command data and all examples with a previous observation on the central range supported by $T$. Extract the field at 8,193 knots spanning $[-2,2]$. Only use coordinates covered by the fits of both $F$ and $T$. Clip derivative estimates into $[.03,1]$. Outside joint support use linear continuation by the secant over the nearest 128 knot gaps, with slope clipped into $[.1,100]$. Enforce the zero anchor and a minimum slope .1 by the [existing projection](../pulses/__init__.py). Store the field, fitted gain, support limits and profile trace. Float64 propagation covers the full range by jointly scaling drive and field by one half. Test speed deviations use the inverse scaling. No measurements or seed-dependent choices appear at test time.

The first development pilot on seed 8837 reached small errors on fresh commands but had large errors on the linear plant after repeated extreme commands. The first implementation clipped the argument of $T$ where it lacked support but used the resulting field slope to extrapolate. At 12,288 records this gave .00796 persistent RMSE. Requiring joint support reduced that to $1.49\times10^{-7}$. This change and the pilot were made before scoring this method on the replication data. A test on a distinct gain of .87 found insufficient support for a wrong candidate gain. Reject such a candidate before fitting. Preserve the earlier pilot artifacts.

## Design fixed before evaluating the 16 new draws

This is a secondary development study. The [interval study](exposure_replication.md) was in progress at design time and some individual neural scores were visible. Its original 96 decisions remain unchanged. Verify all training and test banks by the harness's SHA-256 key over the actual arrays, shape and dtype, including the targets. Use the same 16 seeds, four fields, shared evaluation cases and [scoring procedure](../scripts/exposure_scores.py) for every fit. Draw no fresh labels.

Use four estimators on the entire training set of 24,576 histories. Use the proposed method with profiled gain, the same method given the true gain, a version estimating $F$ from first measurements only with profiled gain, and a linear residual field with gain and rate estimated by trajectory least squares. For the last control, orthogonal row reduction of the concatenated inputs and outputs preserves the squared objective exactly in real arithmetic for a linear plant with a common duration. Start at rate 1.5 and gain .45, bounding the rate in $[.1,100]$ and gain in $[.2,.9]$. Also evaluate the profiled method on fixed prefixes of 128, 512, 2,048 and 8,192 records. Include every attempt and report failures. Use the same rules on the one-seed pilot, replacing the full budget with 12,288.

The main quantity is fourfold RMSE. Also report the twofold and persistent shifts, order probe, conditional tracer errors, held-command drift, profile error in the fitted gain, maximum field error on $[-1,1]$ and $[-2,2]$, and computational cost. Compare profiled full data to the fitted linear model and each original direct feedback model descriptively. Compare full data versus first-only recovery of $F$ on the persistent inputs to test the role of coverage. No significance claims are planned. These are mechanism checks under much stronger structural assumptions than the learned hybrids, with different optimization and cost. The minimax rates concern a class of admissible estimators and an inner test range. These benchmarks cannot verify that this numerical solver attains those orders.

Use CPU only, one thread, up to two hours and 4 GiB of additional storage. Save every fit, prediction, test error, scoring diagnostic and original data key. Include the calibration inputs once per bank and reproduce the CPU data from a clean copy of the code.
