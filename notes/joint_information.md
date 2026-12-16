# How much of the reversal error comes from the two readings?

16 December 2026 UTC · [Joint calibration](joint.md) · [Computation](../scripts/joint_information.py) · [Tests](../tests/test_joint_information.py) · [15 panels](../results/sweeps/joint_information.csv)

This is a diagnostic after the model comparison. All 34 methods failed the four requirements on the changed rates. Does the sensor lose the information there? The additive limit alone cannot tell. Here we consider *any* decision rule and average over fresh measurement noise on the same finite population. We also isolate errors introduced by extending a short slope.

## Who knows what

Choose uniformly among the 16,384 triples of rates and crossover times in the 32 original evaluation draws. Choose the response law uniformly unless conditioning on one. Choose wiring and stable or switching status by independent fair coins. For just this calculation know the complete list of triples and how the law and readings work, including which actions win. Hide the individual triple, wiring, status and in the pooled case law. Observe only one noisy common and one noisy differential reading. Do not supply the other three members of the quartet. The original model scores use realized noise. The calculations here integrate over new continuous Gaussian noise, before storage rounding. A difference of the two is descriptive. These are overlapping data, with no new model comparison.

Suppose a still more informed observer also knows the particular nuisance triple and law. Let the common means be $c_s<c_f$, the two possible differential means $\pm d$ with $d>0$, and $\sigma=.005$ the standard deviation in either channel. Shared simulation noise between quartet members does not affect one observation's marginal law. The two observations are independent given their respective bits. With equal priors the posterior factors. The most likely wiring is the sign of the differential reading. The most likely order compares the common reading with $(c_s+c_f)/2$. Their error probabilities are
$$
w=\Phi(-d/\sigma),\qquad a=\Phi(-(c_f-c_s)/(2\sigma)).
$$
The late sign is the product of the early sign and an order sign. The posterior mean of the product is the product of posterior means, so taking both optimal signs also gives the optimal late sign. The minimum error is $w+a-2wa$. The best probability of missing at least one deadline is $w+a-wa$. Average these expressions over triples. Hiding the nuisance or the law cannot lower these risks.

## The optimum with the triple hidden

Let $f(x)$ be the joint density of readings and a positive late answer minus that for a negative answer, including class probabilities. The error of choosing the more likely answer at each point is $(1-\int|f|)/2$. Each triple and law adds four Gaussian centers to $f$, with equal absolute weight and alternating signs. Approximate this integral by rounding **means** at random to adjacent mesh points with linear weights, then observing in bins around the same lattice points. The binned signed masses are a convolution. Use the exact normal mass over each bin and separability of the two measurement errors. Both axes have step $h=\sigma/r$. The risk calculated from the binned signed masses is $V$.

### Error budget

For a twice differentiable function on an interval of length $h$, the integral of the absolute linear interpolation error is bounded by $h^2/8$ times the integral of its absolute second derivative. To see this, integrate the nonnegative Green kernel for the negative second derivative with zero endpoint values. Its mass at a source position $t$ is $t(h-t)/2$. The same bound holds for the absolute midpoint integration error. The constant and linear terms integrate exactly and the absolute Taylor remainder at a source $t$ has weight at most $h^2/8$ after integration over the relevant half interval.

* Rounding a mean with linear weights changes one Gaussian density in $L^1$ by at most $h^2\|\phi_\sigma''\|_1/8$. Here one interpolates as a function of the **mean**, then integrates over the measured coordinate. The second derivative in that coordinate has the same norm at every mean. For a normalized Gaussian $\|\phi_\sigma''\|_1=4\phi_1(1)/\sigma^2<1/\sigma^2$. Apply the bound to the two axes and divide by two for total variation. The effect on any optimal error is bounded by $\delta=1/(8r^2)$. Mixtures retain the bound.
* Binning the readings can only increase optimal error. Given a bin, reconstruct a continuous value using a triangular density of radius $h$ centered on the bin center. The resulting density linearly interpolates the bin averages. Its $L^1$ error on one axis is bounded by adding the linear interpolation error using point values and the integrated error of replacing those values by bin averages. The latter is at most the sum of the absolute midpoint integration errors over the bins since each triangular weight integrates to $h$. This gives $2h^2\|\phi_\sigma''\|_1/8$ per axis. Apply the two axes successively. Total variation and hence possible excess risk are at most $2\delta$. A rule with the binned observations can implement this reconstruction.

Consequently the continuous optimum lies in $[V-3\delta,V+\delta]$, also bounded below by the informed calculation and above by half. Truncate each Gaussian kernel beyond nine standard deviations. The omitted mass is below $10^{-12}$ and the program allows $10^{-9}$ for tails and numerical error. This last tolerance is a numerical check, not a formal floating-point proof. Verify that the intervals using 8 and 16 bins per standard deviation intersect on all 15 panels. A further pass with 29 also agreed. The tests include one quartet, for which the exact risk is known, and indistinguishable populations with opposite answers.

## Why the shift failed

| Population | Told rates and law | Hidden rates and law | Perfect early levels then fixed projection, switch errors | Feedback late errors |
|---|---:|---:|---:|---:|
| Original | 7.25% | 10.96–11.17% | 14.28% | 14.94% |
| Shifted rates | 5.59% | 6.49–6.70% | 74.56% | 40.63% |
| Unfamiliar response | .65% | 1.46–1.67% | .83% | 13.83% |

Bounds rounded outward. The third column uses both signs and orders. The fourth counts only switches. With the exact early labels the projection never misses a stable case on these finite panels. It still misses **98.25%** of switches on the shifted two-stage law and **every** switch on the shifted three-stage and transport laws. These three groups account for the entire clean extrapolation failure in the shifted panel. Even the shifted three-stage law carries some useful information, though much less than the two-stage law. In the original three-stage case, with the law known and the triple hidden, the best expected error is between 25.12% and 25.33%. No rule can beat 25% there under these assumptions. It would be misleading to describe the near-chance model performance there as solely a noise problem.

Any new predictor using the exact late conditional distribution would have privileged knowledge. This is a benchmark for information content. The learned models fit only early outcomes, and their two-reading forecasts include estimation error that can sometimes offset bias from the fixed projection.
