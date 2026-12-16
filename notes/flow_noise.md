# Testing the finite risk calculations on actual labels

15 December 2026 UTC. Follow the [finite-risk calculation](flow_rates.md) with zero drift and $s=2$. First use outside seed 42991 to measure computing cost and verify the regression formulas. The theoretical comparison provides the cutoff for each design, label count and objective **before** any simulated scores. No OOD validation is needed.

## Inputs and independent systems

Use $N=768,6144,49152$ labelled transitions per design, at the ten schedules of the calculation. All durations are strictly greater than one. The zero drift is built into this comparison. The common unit-duration measurements would be pure independent noise and are omitted for all models. Retain duplicate designs where rounding leads to identical choices. Do not use them as independent replicates.

For each draw and budget use default_rng([43013, seed, N]) for the following independent arrays in order. First generate $N$ uniform starting positions on $[0,1]$ and $N$ independent standard normal noises. Draw a uniform phase at every frequency for the two adverse waves. Then draw 32 independent standard normals grouped into cosine and sine pairs. Use the same coordinates and noise in every arm and law. A single frequency-$l$ wave has orthonormal coefficient vector $(\cos\phi_l,\sin\phi_l)/l^2$. For **State stress** and **Velocity stress** use the respective maximizing frequency of that schedule at its corresponding minimizing cutoff, from the finite calculation. These can be different waves across durations. This is a check of the predicted supremum, so a paired algorithm comparison across different generating laws would be misleading.

For **Mixed** divide the Gaussian pairs by the total Euclidean norm of all 32 draws, then divide pair $l$ by $l^2$. The result is uniform on the sphere in Sobolev coordinates through frequency 16. Use the same resulting function for every model and training design. It has unit Sobolev norm, like each adverse wave. The system is known to move around the first coordinate at unit speed. All models learn the vertical displacement as a difference of potential values and implement the exact composition law.

## Estimation and scoring

Supply the truth coefficients only to the simulator and the scorer. Use the normalized errors of the finite calculation for **both** reported metrics. Evaluate the transition on a 35 by 35 uniform grid in position and query time including zero and excluding one. Evaluate velocity on that position grid. These grid averages integrate the squared differences exactly through frequency 16. Verify against the coefficient formulas. Save every grid prediction and target, every training position, error draw, duration, observed label, coefficient, risk, optimizer condition number where applicable and run time. Report unnormalized performance also via the documented conversion multipliers.

Implement three estimators with common real Fourier features $\sqrt2(\cos 2\pi jx,\sin 2\pi jx)$ evaluated at the two endpoints and differenced.

* The **moment** estimator divides each label inner product by the known squared frequency response summed over positions. Use the two analytic cutoffs from the [finite comparison](../results/sweeps/flow_rates/optimal.csv) and keep results even when the cutoffs coincide.
* **Least squares** uses the actual empirical Gram matrix instead, at the same cutoffs. Solve the normal equations in binary64. Verify against direct least squares on the excluded pilot. Record the condition number and check the normal equations. Abort on a singular solve.
* **Ridge** uses all 16 frequencies with diagonal penalty $32j^4$ per real coefficient on the summed residual squares, including exact zero estimates for invisible columns. This is the posterior mean for independent centered Gaussian coefficients with variance $1/(32j^4)$ at unit noise. It knows the second moments of the Mixed distribution. This is an informative control. There is no tuning against the worst waves.

Under every design and law, all five predictors see the same observed scalar at each position. The grid and derivative diagnostics require no additional observations. Allow a single low-priority local CPU thread with GPUs hidden. Check direct reconstruction of the three noiseless labels from cosines at their actual endpoints, including blind frequencies. Set any replication count, intervals and comparisons after checking the excluded draw.
