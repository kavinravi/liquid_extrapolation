# Replicating the weak evidence comparison

15 December 2026 UTC. [Pilot](evidence_pilot.md) outcomes known. 60 of 63 met the ID criterion, including every direct replacement. On the 256-step Drift test, the SwiGLU controller with feedback scored .00725, linear .06756, bounded .35562 and sum .71559 terminal RMSE to the posterior. Direct feedback scored .32882, bounded .34041 and linear .38246. The training-only gain and flip estimates with feedback reached .00148. Use new training and evaluation banks.

## Designs and endpoints

Retain all 21 arms and three systems. Add **Turn**, with $\kappa=.45$ and gains $(-3.2,.3,-.6,1.6)$, selected to include two weak sensors, unequal strengths and rare sign changes. Use identical data generators, sample counts and split definitions. For a stronger optimization control include four further table arms called Fast, one for each update. The only change is multiplication of learned parameters by 16 in place of four. The first pilot table estimates underfit the magnitudes of the gains. This intervention changes the effective update scale while leaving the expressible models unchanged.

Use [16 fresh seeds](../configs/evidence_replication.json), drawn by NumPy default_rng(2291347) without replacement from 22600 through 23599. Each draws an independent training and evaluation bank, with 128 independent evaluation histories per split except the sign reflection, which is paired to Weak. Use 768 updates of 32 sequences of 16 steps. Retain the posterior and sign metrics, time and cost diagnostics and [noise coupling](evidence_checks.md) for all 1,600 trials. Store the full measurement bank, realized training signs, losses and all evaluation outputs. Verify independent checkpoint replay. The primary endpoint is terminal RMSE to the exact filter on Weak with Mild as a direction guard. Include ID, Long, Coarse, Uneven, Mirror, sign accuracy and mean squared sign loss separately. A pass on Weak can accompany poor Long transfer.

Also estimate the four gains by least squares of $X$ on $\sqrt h\,\theta$ using training signs for each sensor. Estimate a common switching parameter or separate switching parameters per sensor from the transitions after the first observation. Solve $\sum(1-e^{-\hat\kappa h_i})/2=$ observed number of sign changes. Include the independent feedback estimate of the posterior with these values. Use these same parameters with bounded affine relaxation, linear relaxation and a plain sum as diagnostics. A linear relaxation that tunes its rate to the approximate architecture could do better. These seven training-only references are separate from the trained network comparisons.

## One comparison family

For each system use these 33 planned contrasts, for **132** tests in total.

* Direct feedback versus each of the other nine direct sublayers. Ordinary exponential feedback versus SwiGLU, GRU, CfC, delta and input-only exponential relaxation (14).
* SwiGLU controlling a scalar feedback filter versus the same controller with each of the other three updates, the direct feedback layer, and both feedback tables (6).
* Each feedback table versus the same table with each of the other three updates (6).
* The exponential feedback controller versus SwiGLU, GRU and CfC, all controlling the same scalar feedback filter (3).
* Each Fast table versus the original scale for the same rule (4).

For each contrast use paired control minus candidate RMSE. Report each seed, a marginal 95% Student interval on the difference, wins, and the exact two-sided paired sign-randomization probability over all $2^{16}$ sign patterns under the symmetric null. Require all 16 pairs complete with both models passing the full ID posterior gate on the first attempt. Set ineligible probabilities to one in a single Holm adjustment including all 132 tests. Require adjusted probability below .05, a positive lower interval endpoint, mean improvement at least .01 and at least 10% of the control mean, and no reversal on mean Mild. Report ID error differences alongside the results and flag whether the improvement on Weak exceeds that on ID. The latter flag is descriptive. The trained sum and bounded affine arms are deliberately useful negative controls. Neither is the general class of linear state-space models. A positive result against them alone cannot show a requirement for nonlinear sequential computation.

Use two low-priority CPU workers with CUDA disabled. One fitting pass of at most 85 minutes per worker, 60 minutes for replay and report, one hour for diagnostics, and 16 GiB of private space. The preceding 63 fits took 231 seconds plus 65 seconds for report and replay on one such worker. The extrapolated total fitting time is about 98 worker minutes.
