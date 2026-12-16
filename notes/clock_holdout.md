# Can shorter training intervals beat an information bound?

15 December 2026 UTC. The [five-world development experiment](clock_experiment.md) suggested that redistributing a fixed label budget could drive even the worst mean prediction error below a lower bound for every predictor at the original spacings. At 262,144 labels the estimated bound was .00913 and the largest of the five mean errors was .00576 at the proposed locations, versus .00688 with a simple wide pair. These numbers motivated the choice of budget. Use new sensors and histories for the test below.

## Hypothesis

Take the five laws and the prior giving equal weight to the two opposite endpoints. For an arbitrary predictor trained only at the two original spacings, the larger of the two endpoint mean squared discrepancies from the true terminal posterior is at least their mean. This in turn is at least $B$, the Bayes risk **even after revealing** the underlying sensor, rate, power, possible shifts and their probabilities. This holds at any training size and for any model including attention or an arbitrarily large recurrent state. It allows the complete new observation sequence in computing the prediction. Assume one deployment record per query and no access to earlier records from the new spacing. The two endpoints and all other laws are equally unidentifiable from the original training data. Only the pair defines the bound.

Test whether all five mean errors of Design are below $B$, prospectively. Average across the sensor distribution separately for each law. A result on a fixed distribution cannot establish a uniform inequality over all sensors. This compares the **worst expected error over five laws** with an information bound. Beating it is possible only because the new training data include shorter intervals. The competing predictor may still win on the unperturbed law.

## Systems and models

Use the [same generator](surface_family.md), with 256 new equally weighted blocks, seeds 38001 through 38256. Each task uses 262,144 labelled positions in records of length 16. Test on 64 records of length 16,384. Each stream uses NumPy default_rng([38041, seed, group]) with groups 0 through 3 as in [the pilot](clock_experiment.md#checks-and-uncertainty), generating just the first 131,072 positions in each training group. Use the same random numbers between designs and laws. Reproduce the bound from the weighted conditional variance and independently via likelihood integration. Verify equality of training records at both original intervals under all alternatives.

Use the same fixed-response estimator, reference-rate fit and affine extrapolation with clipping as the pilot. Give 131,072 labels to the base measurement and rate estimate, then use the remaining 131,072 to fit the gains.

1. **Design** uses the two optimized locations and rounded allocation exactly as in the pilot.
2. **Wide** puts half the calibration labels at zero and the remainder at $T$ as in the pilot.
3. **Two spacings** uses the entire calibration budget at $T$. Impose zero log gain at zero, removing a second free calibration parameter. Extrapolate the line through zero. The base sample then supplies both an amplitude and shape reference. This is a cheaper data collection plan in terms of distinct spacings.
4. **Original joint** uses the same allocation and joint likelihood as in the pilot, including all three groups across the two original spacings.
5. **Given gain** uses the base estimates but is given the true log gain at test time.

All five strategies use the same nonlinear posterior update, in real arithmetic approximated by binary64. As an ablation on Design, Wide, Two spacings and Given gain, keep their same observation estimates and substitute a linear memory with tanh readout. Compare a discount with the same fitted switching rate and an additional linear memory refitted to sign loss. For the latter use the same base labelled records. With $z_0=0$, use
$$
 z_i=e^{-r h} z_{i-1}+\gamma S_i\sqrt{h}\,\widehat\phi(X_i)e^{\widehat u(x)},\qquad y_i=\tanh z_i.
$$
Fit $r\in[0,16]$ and $\gamma\in[0,3]$ by minimizing the mean squared sign error over the 16 positions and all the base records. Initialize at the estimated rate and unit gain. Use L-BFGS-B with exact first derivatives, gradient tolerance $10^{-9}$, relative tolerance $10^{-13}$ and up to 100 iterations. Record every evaluation. This is a training ablation in a specified model class. It does not bound all linear estimators, and the short-loss minimizer can lose accuracy at a different duration.

## Comparison and output

For each of Design, Wide and Two spacings, compare each law's mean squared error with $B$. Use all 15 paired differences within each sensor block, including common random numbers. Report the mean, marginal two-sided 95% Student intervals, and simultaneous two-sided intervals using a Bonferroni correction over all 15 comparisons. This is a Monte Carlo approximation with independent system blocks. A method clears the comparison if all five simultaneous lower endpoints for $B-$ risk are positive. Report the other comparisons with marginal intervals only, including the effect of substituting each linear memory averaged over five laws, each data design versus Original joint, and Design versus the other two shorter training designs. No other controls enter the primary comparison. Keep both the linear and exact-update results even if they reverse.

Archive the draws, all training keys and labels, model and optimizer values, target keys and signs, endpoint predictions, mixture weights, individual scores, intervals and hashes. Check the log odds recurrence and likelihood independently on an outside seed. Permit one low-priority CPU thread with all GPUs hidden for up to 60 minutes and 24 GiB of private outputs. An independent replay is allowed. This holdout tests a prediction about data supply at one budget within a generated family. It is separate from the 96 neural architecture tests.
