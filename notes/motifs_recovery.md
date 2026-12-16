# Linear estimation from one fixed order

15 December 2026. [Training and probes](motifs_pilot.md) · [Estimation theorem](switch_fit.md) · [Regression](../scripts/motifs_fit.py) · [Execution](../scripts/motifs_recovery.py)

## Objective

Do the same scalar measurements support an accurate estimate of motion even when end-to-end training struggles? On the existing pilot draw 56991 fit four generator estimators with two sensor estimates each. Use both the original final labels and a version with additive Gaussian standard deviation .1. Use a single vector of independent noise across records paired across all tasks. No communication of targets between systems. Reuse the common input design for linear algebra, and reuse the computation when all 32,768 training readings coincide exactly. Keep the clean query labels and ID criterion unchanged. This is a descriptive development test.

## Two ways to estimate the moments

Use the equations in [the constructive result](switch_fit.md), with uniform prefix averaging on the full intervals. Put $z_i=(t_i-.825)/.725$. For each position $i$, form 55 columns
$$
 (1-z_i^2)\exp(\lambda^\top z_{i:m})/\sqrt{55}
$$
with independent generic slopes from the unit ball in the suffix dimension, sampled once and then reused. Add the same quadratic factor times one and each suffix coordinate separately. Use the exact negative derivative with respect to $t_i$ to form the other table. Fit one regression per position and then one per distinct command. The number of random columns uses the larger parameter count 52.

1. **Raw** uses direct Monte Carlo averages for these two tables and the mean column.
2. **Control** estimates the same expectations with a control variate. Split the data in half. On each half fit a linear function of the start times all normalized products of Legendre polynomials in $z$ of total degree at most three. This gives $4\binom{12}{3}=880$ coefficients. Add $10^{-8}$ to the diagonal of the unnormalized normal matrix and cap the coefficient norm at one. On the opposite half use just the difference between the measurement and this fitted function for the empirical tables. Add back the population values for the fitted function, averaging over both directions. Isotropy integrates out the start vector. Integrate the polynomial basis times each weight separately in each variable by 16-node Gaussian quadrature.

The fit on either half is independent of the other half. Conditional on the fitted function, each corrected half still estimates the population table without bias if the integral is evaluated exactly. Its variance is bounded by a constant times $1/N$ because the control function is uniformly bounded. Dependence between the two halves is allowed by the squared triangle inequality. This retains the upper rate in the population experiment. Finite arithmetic, quadrature and the rounded label simulator introduce errors outside the theorem.

## Two matrix classes and two sensor estimates

Use either skew or general dissipative matrices. In either case bound each Frobenius norm by 2.1, large enough for all true generators. The prefix averages are invertible since $2.1(1.55-.1)<2\pi$. Compute the integral by the top right block of the exponential of a block triangular matrix, valid also for singular matrices. For each regression $\min_B\|BX-Y\|_F$ use an alternating direction method. Project onto the cone by taking the skew part and, if allowed, adding back the negative part of the symmetric part. Scale down to the norm bound if necessary. This is Euclidean projection, by radial minimization along each unit vector in the cone.

Certify a residual gap at most .00005. For the current projected point $B$ let $N$ be the scaled projection residual, an outward normal of the feasible set at $B$. Write $XX^\top=V\Lambda V^\top$. For column $j$ put $e_j=\|((BX-Y)X^\top+N)V_j\|$, and $r_j=\min(4.2,e_j/\lambda_j)$, with radius 4.2 at zero. The gap in the **squared** residual is at most
$$
 \sum_j (2 e_j-\lambda_j r_j)r_j .
$$
Indeed expand the objective at the unknown minimizer. Adding the normal to half the gradient in the linear upper bound on improvement can only increase the bound. Each column of the feasible difference in the rotated basis has norm at most 4.2. Maximize its resulting concave quadratic on this interval. Stop at the square of the requested tolerance and archive the bound, iteration count and residual. Reject a solve without this certificate by 100,000 iterations. This is a floating-point diagnostic.

* **Peel** multiplies the mean vector by the inverse product of the estimated average matrices from the position fits.
* **Refit** runs the final three matrices on the training starts and schedules, then solves linear least squares for the sensor. In both cases shrink the sensor to norm one if needed.

Execute each token in order, evaluating the exponential at $tA/4$ by degree 28 followed by two squarings. The largest argument norm is below 2.45. Compare against independent exponentials, direct integration, gradients of the test functions and recovery of constructed moments. Require subdivision consistency below $10^{-10}$ and identical predictions for blind pairs. Report every RMSE and the half-difference and midpoint decomposition. Compare generators and sensors with their true values after fitting only. A small error on the action actually observed need not imply that a matrix is well estimated everywhere.

## Budget

288 scores and 96 pair decompositions. On timing-only input draws the polynomial and test statistics for all twelve target columns at one order took about a second, and the regression solves took a few seconds. Allow a single low-priority CPU worker up to 12 minutes including execution and replay and 1 GiB of private storage. Keep raw tables, control fits, every preliminary and final matrix, prefix products, diagnostics, fitted readings and all forecasts. No GPU or original holdout.
