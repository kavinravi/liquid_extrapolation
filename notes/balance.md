# Can a reduction computed from the weights prevent inverse failures?

Development diagnosis proposed after [the scalar-response replication](latent_replication.md) on 14 December 2026 UTC. We already know the three-state model often extrapolated much worse than the two-state model. The one-, four- and eight-state models had nonfinite outputs in some blocks. The following analyses inspect the same fits. The [counterexamples](conditioning.md) motivate checking the **joint** effect of reachability, observation and inversion.

Use the two-, three-, four- and eight-dimensional fitted models on every oscillator branch and the cascade. Keep failed executions if their trained weights are available. Measure the ID, 1×, 1.125×, 1.5×, 2×, 4.5× and mixed outcomes separately. Original float32 outcomes and recomputation in float64 are distinct. A double evaluation can delay floating-point overflow. Record whether the original failed and which endpoints failed. Preserve every predicted value even if infinite or invalid. Report per-draw errors, medians and counts of unusable predictions. For this diagnostic, count a path bank as unusable if its RMSE exceeds ten times the RMS of predicting zero, or is nonfinite. This additional flag is descriptive.

## A finite-horizon projection

Write $A_a,b_a,C$ for the learned dynamics, input and output under action $a$ (a duration and mode). Starting at $P=Q=0$, take 24 iterations with uniform average over the four actions,

$$
P'=\mathbb E_a[A_a P A_a^\top+b_a b_a^\top],\qquad
Q'=C^\top C+\mathbb E_a[A_a^\top Q A_a].
$$

$P$ sums outer products of states from single impulses, averaged over random intervening commands. $Q$ does the same for rows that read out the state now or after future commands. These recursions enumerate all lengths through the given horizon without generating the exponentially many words. Verify the first three lengths against explicit enumeration. Factor $P=XX^\top$ and $Q=YY^\top$, then $Y^\top X=U\Sigma V^\top$. For retained dimension $r$, set

$$
L=\Sigma_r^{-1/2}U_r^\top Y^\top,\qquad R=XV_r\Sigma_r^{-1/2}.
$$

Check $LR=I$ and use $L A_a R,L b_a,C R$ for **all four** learned steps before signed composition. The calculation sees the weights and action probabilities only. No training observation, test command or physical parameter is needed to construct it. The candidate selects all singular values at least 1% of the largest. Also evaluate the fixed physical dimension two and show 0.1% and 5% cutoffs descriptively. Group results by the original number of coordinates. Include the control that applies no projection in double precision. Do not claim inference on unseen cases.

Balanced truncation of switched systems and rank estimation with weighted Hankel matrices have extensive precedent. See [balanced truncation for linear switched systems](https://arxiv.org/pdf/1302.0221) and [Sarkar et al. on stochastic switched systems of unknown order](https://arxiv.org/pdf/1909.04617). This finite-horizon projection prioritizes likely positive commands. It supplies no guarantee for extrapolation using inverse updates.
