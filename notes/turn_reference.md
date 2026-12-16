# What can four readings identify?

15 December 2026 UTC. The [scalar pilot](turn_pilot.md) began at 13:19:27. This reference uses no outcome from that run in its construction. Its purpose is to establish feasibility under strong equation knowledge, and to verify the part of a prediction error fixed by the data.

## Two independent kinds of missing information

Let $S\in\{-1,1\}$ be the direction of A and $K=2k-1$ the indicator in $\{-1,1\}$ of an extra turn per unit of B. Hold all other parameters fixed. For any one test query write its four targets uniquely as
$$
 Y_{S,K}=u+vS+wK+rSK.
$$
The coefficients are signed means over all four possibilities. The products of signs are orthonormal in the uniform distribution on worlds. The minimum mean squared error for a prediction common to the worlds left indistinguishable by training is the mean square of the missing terms.

| Order | Times | Signs distinguished | Irreducible MSE for this query |
| --- | --- | --- | ---: |
| Hidden | Grid | neither | $v^2+w^2+r^2$ |
| Shown | Grid | $S$ | $w^2+r^2$ |
| Hidden | Stagger | $K$ | $v^2+r^2$ |
| Shown | Stagger | both | 0 |

Indeed, $x$ stays constant through A. No B ever follows A on Hidden. Every B on Grid is unchanged by a whole extra turn per unit. At either half-integer time the extra turn reverses the sign of the first output after B. On Shown with the first A and the following B each of length one, changing $S$ changes the first reading after that B by magnitude
$$
 2|\sin b|e^{-(d+eX)^2}|\sin(a+cX)Z|,
$$
where $(X,Y,Z)$ is the state after B at the first token. It is nonzero almost surely in the pilot. For the population statement it suffices that this combination of times has positive probability, or one can use any other pair with both sine factors nonzero. Verify distinct labels on every actual bank instead of relying on this argument for a finite sample.

The missing product $rSK$ is a precise interaction of experiment designs. Under this four-way prior, the value in squared error of resolving both signs minus the sum of the two gains from resolving them separately equals $r^2$. For an arbitrary fitted predictor constant on each indistinguishable group, the total mean square equals this floor plus the mean square from the corresponding group means. A zero floor only rules out this particular obstruction. With Hidden, for example, no coefficient of A affects any label even when its sign is specified.

## Recovering the motion without optimizing a recurrent network

All records begin with B. On the subset lasting one, ordinary linear regression of the resulting observation on the known initial $x,y$ gives $\cos b,-\sin b$. Initial states span those two directions almost surely with at least two independent examples. Use the argument in $(-\pi,\pi]$ for the base frequency, resolving $k$ by the lower mean squared error over all first readings if any time is noninteger. Use a uniform mixture of windings when all times are integers. Refine $b$ by three scalar least-squares linearizations on all first outputs. This requires no knowledge of the order of the subsequent commands.

On Shown let $u$ be the length of A at token two and let $C,D$ be cosine and sine of the next B angle. The third observation is
$$
 Y_3=C X-D\exp[-\lambda(X)u]\big[Y\cos(\omega(X)u)-Z\sin(\omega(X)u)\big],
$$
where $\omega(X)=S(a+cX)$ and $\lambda(X)=(d+eX)^2$. Given $X$ in the open unit interval in absolute value and the first duration, $(Y,Z)$ fills a circle. At $u=1$ the two regression coefficients on $-DY,DZ$ are $e^{-\lambda(X)}(\cos\omega(X),\sin\omega(X))$. Their length and angle recover $\lambda,\omega$ without a phase ambiguity since $|a|+|c|<\pi$. This is a population identification argument on noiseless trajectories. Continuity gives the endpoints. Every later turn is then determined for the corresponding winding. The formulas would be ill-conditioned near $D=0$, at a vanishing radius, under strong damping, or without a known branch for the first A angle.

Estimate the two functions at $u=1$ by a single regression in Chebyshev polynomials through degree eight, keeping $D$ on the predictor side. Take radius and phase at 41 points on $[-.9,.9]$. Fit a quadratic to minus the log radius and a line to the argument. Use five joint linearized least-squares steps on the third observations at all durations, constraining the modeled rate to be nonnegative for prediction. During the iterations use the polynomial itself so that a zero rate does not have a zero derivative. The quadratic fit allows a larger family than a perfect square. For Hidden use the explicit fixed prior $a=.9,c=e=0,d=.24$ with both directions equally likely. All unresolved choices remain fixed through a trajectory. Use the same algorithm on every family and world, using neither the task identifier nor any evaluation records as a feature.

## Checks

Test recovery at ideal parameters, exact equivalence of training data under hidden choices, finite precision and parameter signs. Also compare coherent and local averaging at the **true common coefficients** and a uniform law on the unresolved signs, reported separately from feasible estimators. True coefficients never enter the training-only fit. Store all outputs, training losses, coefficient traces, residuals, time, direction possibilities and data digests. Recompute the predictions and scores a second time, ignoring elapsed time. Check all harness input and label arrays by regeneration, matches across equivalence classes, and the error decomposition on every split. Prior to analysis ensure paired models with identical training banks gave the same predictions. A randomized estimator using independent random seeds in the two worlds would call for an expectation over seeds.

Use one low-priority CPU thread per check, all GPUs disabled. Reserve 10 minutes and 1 GiB for the development seed, and up to an hour and 10 GiB for 24 fresh draws if repeated. The calibration is an informed descriptive baseline. The reference, decomposition and replicated laws all share the same random draws and cannot count as independent evidence.
