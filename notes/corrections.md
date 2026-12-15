# More than one correction and a check without measurements

14 December 2026 UTC. The [timing comparison](observed_cost.md) found a speedup of about ten at length 1,024 with the measurement-based correction, but relative gradient error remained about 24% for a cubic cell at initialization. Does another correction suffice? A competing procedure starts at zero. It can also run without measurement history. This is a direct [DEER](https://openreview.net/pdf?id=E34AlVLN0v) comparison for a very small state, using automatic differentiation through every iterate. We use no customized kernels.

## Real arithmetic

Let $z_{i+1}=T_i(z_i)$ be the ordinary state sequence of the [same model](observedfit.md), with fixed center and coefficients per interval. This condition allows a causal Transformer with no dependence on previous hidden states of the plant. Given any proposed sequence $v$, $v_1=z_1=0$, take $J_i=T'_i(v_i)$ and defects $d_{i+1}=T_i(v_i)-v_{i+1}$. The correction is the affine scan
$$
 \Delta_1=0,\qquad \Delta_{i+1}=J_i\Delta_i+d_{i+1},\qquad v^+=v+\Delta.
$$
This gives a correct prefix at least one position longer at each iteration until the entire sequence is correct. For an earlier stopping check, use a second affine scan with $\rho_i=\exp(-a_i t_i)$,
$$
 B_1=0,\qquad B_{i+1}=\rho_i B_i+|d_{i+1}|.
$$
The state error at position $i$ is at most $B_i$ by induction. Hence the predicted mean error is at most $c\phi_i B_i$ with $\phi_i=(1-\rho_i)/(a_i t_i)$. This is an absolute bound on the **change from the sequential model**. It does not predict error against nature. It uses the current trajectory rather than a linearization along the unknown true one. Floating point introduces rounding errors into both the computed bound and state.

If $J_i$ is $K$-Lipschitz in the state and $\rho_i\le r<1$, the next maximum state error is bounded above by $C$ times the square of the current maximum, $C=K/[2(1-r)]$. This follows by subtracting the correction equation from that for $z-v$ and summing geometric weights. Consequently when $C\max_i B_i<1$, after another $k$ iterations the maximum state error is at most $(C\max_i B_i)^{2^k}/C$ for $C>0$. For $K=0$ a single iteration is exact. The two elementary nonlinear cells admit $K$ bounded respectively by the maxima of $2\beta_i$ and $3\sqrt{\beta_i}$, from differentiating their endpoint sensitivities. This local guarantee alone does not ensure rapid global convergence. At very small durations a uniform bound using only $r$ may be loose.

## Comparison

Use the previous timing panel with the two nonlinear laws only and 24, 128 and 1,024 steps. Use the original simulated plant, fixed initial weights, three previous seeds, batch size 32. Compare ordinary recurrence, 1, 2, 3, 4 and 6 corrections from the preceding observed mean and the same counts starting from all zeros. Probe the analytic bound after each corrected evaluation outside the timings. Repeat at 128 steps in binary64 to check rounding. Recreate the original simulated workloads and check their common outputs and gradients against saved records. Keep all timings, weights, observations, trajectories and gradients. Require repeated outputs and gradients to agree exactly. The gradient comparison is against differentiation through the original rollout. Use both angle and relative Euclidean distance. A descriptive close match requires peak mean discrepancy under $10^{-5}$ and relative gradient discrepancy under $10^{-3}$ in all three draws per condition. Record failures.

Use the same nine synchronized training calls and median definition in binary32, one call in binary64. Allow one idle ML2 card up to 12 minutes in the project budget, CPU check first on the first seed at 24 tokens and at most 2 GiB. These are diagnostics conditional on the measured problem size. They neither select a distribution shift for the running training study nor alter any earlier score.
