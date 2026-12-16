# A short transition without a shear prior

15 December 2026. Auxiliary pilot on the ten [single-reading tasks](readout_pilot.md), seed 50991, after reviewing the [restricted family](readout_identification.md). Every method receives exactly the same archived long scalar readings, starts and durations. Use the same stored degree-13 time and bandwidth-six space projection for each command. The estimator knows the coordinates are periodic. No shear directions, nonzero drift, angular velocities, observation modes or intermediate states are supplied. The sensor has a general 25-coefficient Fourier span through two per axis, which does contain the true sensor.

## Two estimators

**Map.** Set $h=1/32$. Multiply the projected late signal by eight time weights using normalized Legendre factors of degrees zero through seven multiplied by $6u(1-u)$, where $u=(T-1)/(1-h)$. Integrate over $0\le u\le1$. Compute $A(x)$ with the original signal and $A_h(x)$ with the signal shifted by $h$. Both windows use observed times. For each site of a uniform 24 by 24 grid, start at $z=x$ and perform seven Gauss–Newton updates minimizing $\|A(z)-A_h(x)\|$. Omit singular values at most .01 times the largest or at most $10^{-9}$. Clip each step and total displacement to radius $3h$. The estimator uses a numerical local version of the [shift identity](endpoint_sensor.md). Neither global injectivity of the estimated sensor surface nor convergence from every starting point is assumed. Save the residual norms, two local singular values and displacements at every iteration.

**Field.** Solve the [weak equation](readout_identification.md) with the full two-component Fourier velocity dictionary through two per coordinate. No direction selection or sparsity. Use all eight weights and test waves through four. Keep singular values above .001 times the largest. Clip the coefficient vector norm to three. Use two RK4 substeps to form the same short transition on the grid. Compare a bandwidth-one field as well.

## Common execution

Filter each recovered displacement to spatial bandwidth two. Starting at the identity, compose it on the right to all 64 clock ticks through a duration of two. Project to the retained waves after each composition. Use periodic Fourier evaluation at arbitrary starts and cubic interpolation at the four neighboring ticks, taking a one-sided stencil at a boundary. This is a serial construction at training time. Deployment advances a whole interval by one interpolated map. Fit the shared reading by least squares on estimated endpoints of the original held commands. Use the sum of each record's four training times for this regression. Evaluate forecasts with one recurrent update per supplied token, so repeated-interval consistency can be checked independently of the regression error.

Report the following seven fits per system.

1. Map with default settings.
2. Map with one weight, to probe rank loss.
3. Map keeping four spatial frequencies on each axis during composition.
4. Map with $h=1/8$ and 16 ticks.
5. Field with default settings.
6. Field with a smaller velocity dictionary through one.
7. Field with the default dictionary and through four during composition.

Save all time tables, calibration residuals and test responses. Report the primary Switch RMSE and ID gate, lifted coordinate errors, derivative or velocity diagnostics where applicable, and consistency under subdivision. Verify blind-pair estimates, exact replay and hashes. Allow one low-priority CPU thread for ten minutes plus ten for replay, 1 GiB. No GPU. This pilot tests two methods on a problem where every true short **increment** has a very short Fourier expansion. Test other systems before interpreting generality.
