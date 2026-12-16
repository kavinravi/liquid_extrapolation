# Can one calibration rule handle every mixture of two sensors?

16 December 2026 UTC · [Primary combined-sensor study](blend_forecasts.md) · [Calibrated readout](../basisfit/__init__.py) · [Generator](../blends/__init__.py)

This additional question was fixed during the second cohort, before opening the model comparisons for either cohort. We know the single-device pilot results. Reuse the [32 draws](blend_forecasts.md), with no further training. The new endpoint shares the simulated devices with that earlier test.

The original test specifies two mixtures, a mean and a difference. Passing both can miss a bad case between them. Here the instrument reports a signed combination of two responses. The same unknown coefficients combine the two calibration histories, including the noise, and the future physical responses. The forecaster sees only the combined history and the commands. How much freedom can we give someone choosing the coefficients before the model loses to a bound on forecasts that ignore calibration?

## Why two stored predictions suffice for this question

Fix the past and future command paths. Each Ridge encoder computes a matrix $K$ from those commands alone. Its forecast from readings $r$ is $Kr$. Thus its forecast on $ar_A+br_B$ is $aKr_A+bKr_B$ even if the underlying dynamics are nonlinear. Use the ten learned Ridge encoders in the two cohorts and the Filters reference. Include Moments as a privileged comparison. It receives the extra scalar $a+b$, so its centering and prediction also combine linearly. A general nonlinear prompt or best-template match need not obey the identity. It would be incorrect to use its single-device predictions to make this calculation. These results cannot by themselves establish superiority over nonlinear decoders.

Use the **linear extension of the stored predictions** in double precision. This mathematically specifies how to extend the recorded values. Check the already evaluated mean, difference and gain for each of these methods against that extension with the existing defect limit of .0005. Roundoff in inference at an arbitrary new input is outside this calculation. Do not describe a near tie as a machine-precision guarantee for all possible executions.

## Sharp worst case on a fixed draw

Each of $n=256$ programs has two equally likely hidden settings. The observations differ between these settings. The commands and all other inputs to a blind predictor are identical. Let $j$ index the program, $\pm$ the setting and $t$ one of 12 future times. Write the two-vector of single-sensor targets $y_{j,\pm,t}$ and forecast errors $e_{j,\pm,t}$. Compute three symmetric two-by-two matrices per program using uncentered second moments,

$$
T_j=\operatorname{mean}_{\pm,t} yy^\top,\quad
E_j=\operatorname{mean}_{\pm,t} ee^\top,\quad
F_j=\operatorname{mean}_t dd^\top,\qquad
d_{j,t}=(y_{j,+,t}-y_{j,-,t})/2.
$$

For one coefficient vector $c_j=(a_j,b_j)$ both settings use exactly the same wiring. The model's MSE is the average of $c_j^\top E_j c_j$. A blind predictor must return one answer for both settings, so the average of $c_j^\top F_j c_j$ is a lower bound even with access to both candidate paths and the wiring. This follows by minimizing the two squared errors at their midpoint. Supplying the wiring to this oracle can only strengthen the test. Require strict improvement over this floor to show use of the calibration. Separately test $E$ against $T/4$ for RMSE below half the RMS signal.

For a reference $B$ equal to $F$, $T/4$ or another forecaster's error matrix, form $D_j=B_j-E_j$. A **positive** worst margin means the model beats that reference for the whole indicated class. Negative means a counterexample exists. Report three classes.

1. **Common** permits any one unit vector used for every program. The smallest margin is the smaller eigenvalue of the mean $D_j$.
2. **Variable** permits a separate unit vector per program, shared by the pair of settings. Write $\lambda_j$ for the smaller eigenvalue of $D_j$. The smallest average margin is $\operatorname{mean}_j\lambda_j$. Choosing each corresponding eigenvector attains it. The choice can use both settings in constructing the test, but cannot reveal which setting occurred.
3. **Double** also permits an independent gain between one and two on each program. In general the exact margin for maximal gain $G\ge1$ is
$$
\frac{\sum_j\max(\lambda_j,0)+G^2\sum_j\min(\lambda_j,0)}{n}.
$$
The expression follows by maximizing gain on negative eigenvalues and minimizing it elsewhere. When Variable passes but negative eigenvalues exist, strict improvement is lost at the sharp gain ratio $\sqrt{\sum_j\max(\lambda_j,0)/\sum_j\max(-\lambda_j,0)}$. If none are negative and at least one is positive, any finite gain ratio works. A zero eigenvalue contributes zero. Report failure at one separately.

This concerns a pooled risk even for Variable. It does not assert improvement on every single program. Report the share of individual programs for which some orientation defeats the model. The order Common, Variable, Double must yield nonincreasing margins. Check the extrema independently using explicit unit vectors and direct quadratic forms, and the reconstructed single-device, mean and difference RMSEs against the original tables.

## Evidence and scope

Divide each margin by half the trace of the mean reference matrix. This is the reference MSE averaged over uniformly random unit directions. Require a positive denominator. Keep it fixed when changing the permitted gains. Test the 12 methods against both benchmarks and against each of the other 11 models in order, since both directions can have counterexamples. There are $4\cdot3\cdot12\cdot13=1,872$ tests. Use a single Holm family of two-sided exact paired sign tests on the 32 independent draws, omitting exact zero ties. Require all 32 ordinary ID checks of each predictor, adjusted probability at most .05, strict majority, an unadjusted two-sided 95% Student interval on the normalized margins strictly on the same side of zero, and mean magnitude at least .10. Use probability one if not qualified. A negative result in the ordered comparison establishes failure of uniform dominance, never uniform dominance in the other direction. For a claim covering **all 32 evaluated panels**, additionally require strict improvement on every draw.

The primary claim concerns two stages in both feedforward positions with a Ridge head, the Variable class, and the calibration-blind floor. Require success on all three delayed families to generalize across them. To call it useful require the signal threshold and Filters as well. To credit the graft over a given comparator require its ordered comparison under exactly the same class. Check ordinary SwiGLU, ordinary and timed GRU, affine relaxation, liquid feedback, fixed-clock feedback, low-rank feedback and the standalone controls. Report Direct separately. Double is a stress test.

Use the archived single-device forecasts and targets, with exact replay and file hash verification first. Export the three distinct entries of each empirical Gram matrix. Verify the compact analysis without access to model weights. Use a single low-priority CPU thread with CUDA hidden, up to 30 minutes on each host per pass, under 1 GiB additional working storage. No new GPU work or physical measurements.
