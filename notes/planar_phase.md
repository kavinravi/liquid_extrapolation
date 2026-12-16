# A regression on the frozen controller

15 December 2026. Development experiment on the [original single planar draw](planar_context.md). The post-fit intervention showed that discarding the controller or retaining its training mean could break ID performance. Replacing previous commands inside the controller often did little at Switch. Inspection of the Liquid pilot on 54991 suggested that an offset of the physical sensor can cancel an error in drift. Regressing the integrated corrections for this pilot on the durations alone explained about 86–90% of their variation on Oblique, and only about 4–9% on Unit. These observations motivated the following diagnostic. No selection by the replication data.

## Fit without additional measurements

Reuse the exact controller outputs on the first 2,048 training inputs from [the controller check](planar_context.md). Let $d_i$ be the two-dimensional vector added to velocity on token $i$. Use ordinary least squares in binary64 to fit

$$
 \sum_i t_i d_i\simeq a+T_A B_A+T_B B_B,\qquad
 T_j=\sum_{i:c_i=j}t_i.
$$

Take the original frozen Field coefficients from the Context model. Discard the entire controller. Add $B_j$ to the drift of command $j$. Replace the learned sensor $g(z)$ by $g(z+a)$, a rotation of each harmonic's sine and cosine weights. This last sign matters. If the original velocities are constant and the displayed relation holds exactly, this gives the original predictions, regardless of the internal phase shift. With autonomous spatial variation in velocity it changes the path at which the field is sampled. No claim of exact recovery in that case.

Keep all seven versions.

1. Joint applies both changes.
2. Rate and Phase each use just one change from that same fit.
3. Through regresses with the intercept fixed at zero and uses both slopes.
4. Shared estimates an intercept and one common slope against total time. Apply that slope to both commands.
5. Refined uses Joint with two RK4 substeps per interval.
6. Drift uses Joint with nonconstant velocities removed.

The observation fit, transition coefficients and training correction arrays are fixed before this procedure. Use binary32 for the deployed predictors as in the original training. These are extra evaluations of the saved fits. No test input, true drift, known sensor or response is used to construct them.

## Diagnostics

Save every observation prediction, all estimated parameters, residuals, singular values of each design, the quality of the training regression, and RMS error of its prediction of the integrated correction at each split. Separately compare the fitted drifts to their known spatial means and sensor phases to the simulator, counting the three harmonics equally in turns. The scalar observation has unknown phases and all three true amplitudes are nonzero. For a zero fitted harmonic the phase error is undefined, requiring a separate flag. Retain both original and corrected parameters. No inference on this pilot. Use a single low-priority CPU worker for at most ten minutes including replay and at most 1 GiB. No GPU.
