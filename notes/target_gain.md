# Histories with no new labels

15 December 2026 UTC. Development extension of the [256-system study](clock_holdout.md), after its results. Its simpler two-spacing rule gave average MSE .00402 over five possible laws at 262,144 labels. The one-record Bayes lower bound at the original training spacings averaged .00910. Test the no-previous-history assumption directly.

## Data

Take the first 96 of the 256 independent systems in seed order, 38001 to 38096. Use the same evaluation records, true responses, measured polarities, base polynomial fit and fitted switching rate, verified against the stored checksums. Use **only the 131,072 short labels at the base duration** for fitting this response and rate. Do not use a calibrated gain, fitted exponent, modified sensor, target label, target prior or evaluation history to fit the new rules. The three distinct endpoint laws are the unmodified power, minus .4 and plus .4 in log gain. Both members at each repeated endpoint have the same test distribution.

Supply $M=1,4,8,16,64,256$ independent additional histories of 16,384 readings under each endpoint, with common random numbers. Use nested prefixes. With NumPy default_rng([39041, seed]), draw an array of shape (4,256,16384) in order flips, first coordinate, second coordinate and polarity uniforms. Use the same unrounded simulation as the holdout. Start each trajectory afresh. Preserve latent signs to audit the generator only. At $M=8$ the number of unlabelled positions exactly equals the number of labelled calibration positions used by Two spacings. At $M=256$ it is 32 times as many.

## Estimators

Write $q=\widehat\phi$ and $r=\widehat\kappa$ for the frozen estimates from base labels, and $g_b=\sqrt n\tanh(e^b q/\sqrt n)$. There is one common unknown log gain $b$ at the new spacing. Apply each estimate with the unchanged posterior recurrence to each evaluation history separately.

1. **Two blocks.** Use the first two of three blocks from [the moment identity](target_repeats.md#unlabelled-moments). Take both functions equal to $q$. Divide the average product by the estimated $C_1(r)$ and solve for the squared inner product $\langle q,g_b\rangle^2$.
2. **All pairs.** Put $z_i=S_iq(X_i)$, $d=e^{-r/n}$. Per record use
$$
 U=\frac{n\sum_{i<j} d^{j-i}z_i z_j}{\sum_{i<j}d^{2(j-i)}}.
$$
The numerator can use a scalar discounted sum. At the correct rate its expectation after division is $\langle q,\sqrt n\tanh(F/\sqrt n)\rangle^2$ by the same conditioning argument. Use the mean of $U$ over complete records. Invert the same increasing squared inner product as above. Both methods use product Gauss-Legendre quadrature of order 64 per axis and clip at the values for $b=-1,1$.
3. **Marginal likelihood.** On the same records, evaluate the hidden sign model using the estimated sensor and switching rate. Sum the log observation densities for every $b=-1,-.875,\ldots,1$. Take the first maximum. At an interior maximum with strictly negative second difference use the vertex of the quadratic through the adjacent three grid values. Clip it within half a grid step. This gives a fixed finite approximation to the profile likelihood with no prior on the log gain.

For comparison evaluate the zero log gain and the original joint fit from the old clocks. Include Two spacings from the holdout with its extra labelled positions, and Given gain with the true endpoint log gain and the same base estimates. The unlabelled rules receive no prior of which gains are possible beyond the bound of one. The [power model calculation](target_repeats.md) does not imply an exact ranking of these algorithms. The empirical alternatives include deviations from a power law.

## Information and comparisons

Compute the equal-weight Bayes risk for the opposite endpoints, under the old duration restriction, giving the model the true sensor, power, rate and shift magnitude. At each $M$ this model uses the full joint evidence from all additional histories and the fresh query, all generated with the same log gain. The log likelihood ratio is added to the corresponding single-history log ratio in the [development calculation](clock_experiment.md#five-worlds). Average the conditional variance in each of the two possible endpoint experiments, then average the results. Also compute $M=0$ and require numerical agreement with the existing lower bound. This quantity is a lower bound for worst-case risk among predictors with this new access. At very small values it can be dominated by rare trajectories absent from this simulation. Report the observed amount with that caveat.

For each procedure and history count, report terminal posterior MSE, sign MSE, squared log-gain error and boundary frequencies. Include individual endpoints, the mean of the two opposite endpoints and the equally weighted three-endpoint mean. Use ordinary marginal 95% Student intervals over 96 independent system blocks, including paired differences of marginal likelihood against all other rules. The selection of this question used the held-out results. No new confirmatory testing on these systems. The holdout's five-world average and this three-endpoint average have different weights.

Log every input, moment, log likelihood, calibration estimate and prediction with hashes. Check pair sums against the full double sum, the likelihood against explicit hidden sign enumeration and estimates against the frozen base coefficients. Time an outside-seed check. Use a low-priority CPU thread with all GPUs hidden and up to 75 minutes and 20 GiB for raw data.

The labelled Two spacings control can differ between a quadratic and a late bend even at the same endpoint, because its labels come from a new spacing. For this control average the two **risks** at each of the minus and plus endpoints. Retain both predictions in the previous archive. Require the other shared controls to give identical predictions where the endpoint law is repeated. For each candidate an extra record for deployment is excluded from fitting the gain.
