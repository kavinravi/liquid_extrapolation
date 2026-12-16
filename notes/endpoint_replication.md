# Recovering the field on the other 192 physical systems

15 December 2026 UTC. Locked after the [single endpoint pilot](endpoint_pilot.md), [grid](endpoint_resolution.md), [convergence](endpoint_convergence.md), [correction](endpoint_correction.md) and [Gauss–Newton checks](endpoint_newton.md) on 45991. Use the eight tasks on 46001 through 46024, excluding the development draw. Earlier outcomes for the 46 comparator models in the [physical replication](torus_replication.md) and the [solver intervention](torus_intervention.md) are known. These data are new to the identification methods. They are a **secondary comparison** to the earlier experiments. Preserve the original conclusions and their test family.

## Which methods work without a velocity observation?

Use only the 65,536 variable-duration training transitions per system. Retain the same times, lifted endpoints, sensor scaling and starting points. No learning rates or training epochs are selected using the new method's performance. Each initialization and update is independent across the eight systems. All estimates use the same physical coordinate conventions and are evaluated with the same binary64 adaptive settings against the same four groups of 128 independent queries as the prior intervention. Evaluate the instantaneous velocity directly as well. Report actual effort including batched setup and per-system time. Do not treat these CPU implementations as compute matched. The 46 earlier models trained on twice as many observations including a large atom of unit durations.

### Initial estimates

1. Fit a constant drift by least squares. Also retain the bare unit-horizontal error.
2. Use empirical moments after removing that fitted drift and solve the square weak equations with velocity bandwidth four and the interior weight.
3. Use the same weak system and test, replacing the empirical moments by those of the pilot bandwidth-eight, temporal degree-eleven regression. Use the fast iterative projection with the pilot 96-step cap at relative tolerance $10^{-10}$. A direct linear solve was checked against this implementation at development.
4. Regress instead on the larger bandwidth-twelve, degree-nineteen space with a cap of 512 iterations. As in the convergence check use the 64 by 64 pointwise inverse to estimate velocities with bandwidths four and eight. No drift subtraction in either regression. Record nonconvergence and the change in the field when using a 128 by 128 grid. These two field dictionaries have 162 and 578 real degrees of freedom. The regressions use many more intermediate coefficients.

### Updates

* From the smaller weak regression, repeat the four Sample, four Project and four Line steps of the [correction pilot](endpoint_correction.md), reusing the same 8,192 selected records throughout. These use the same trajectory evaluations and different corrections. Preserve every iterate.
* Perform the nonlinear [Gauss–Newton comparison](endpoint_newton.md) from the smaller weak regression and from the empirical moments for four iterations each, and from the constant drift for **eight**. The longer drift run addresses slower convergence in the pilot. Use the same rule for picking 512 of the 8,192 examples, the same 96-node derivative and backtracking, without changing the sample according to residuals.
* Clip provisional perturbations above norm one as in the pilots. Keep and report any large values. Retain rejected line searches. No solver check changes the accepted estimate. For the Project and the three nonlinear fits at their final iterations save the tighter-solver and independent reference check on all 192 systems. Also check the smaller weak, the two grid solutions and the empirical initialization this way.

This gives 33 estimates or iterates per system, or 6,336 panels in total. Several share an initialization, derivative or precomputation. They do not represent 6,336 independent experiments.

## Reading the results

Report means within the eight tasks, over the six correctly specified tasks, over the two misspecified tasks and over all eight. Keep all 24 draws and all steps. The primary descriptive outcome is Short RMSE. Secondary outcomes are velocity RMSE, unit duration, second training duration and Long. For an ID diagnostic combine the two ID groups with equal weight before taking the square root. Count estimates beating the fitted constant and half the bare unit-motion RMSE. This check uses the smaller independent panel. Keep the original qualification based on 2,048 transitions for the reference models distinct.

Compare the smaller weak solution with the empirical initialization, both grid solutions, the 46 prior models under original and (if defined) adaptive deployment. Compare each refinement to its own starting point, Project with Sample and Line at four, Gauss–Newton from the weak solution with Project after four, and the three nonlinear initializations after four and after their full budgets. Compare field bandwidth four and eight from the larger regression. Use seed-level paired differences with the usual marginal 95% Student intervals, and count wins and ties separately. Average conditions within a seed first. Treat near-tolerance rankings as numerical, not evidence of a scientific difference. These are exploratory comparisons. No new best-arm selection or unadjusted significance declarations. Inspect trajectories and conditioning for anomalous fits. The misspecified pair is a required negative control.

## Resources and verification

Use two low-priority CPU workers with every GPU hidden, up to 90 minutes each including a separate exact replay and 24 GiB private storage in total. Assign seeds by alternating parity starting at 46001. Log every regression path, training update, prediction, evaluation score, cost, identifier and file digest. Retain seed-level manifests so that an interruption on a later seed does not discard the earlier work. Check each manifest on replay with timing excluded from numerical equality. Abort on any failed solve or nonfinite fit and preserve the partial evidence.
