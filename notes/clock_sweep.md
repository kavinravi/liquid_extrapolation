# A duration test with changing commands

14 December 2026 UTC. Written after [one development seed](../configs/clock_pilot.json) and before the [multi-seed comparison](../configs/clock_sweep.json). The scientific question is whether a single predicted response to a long command competes with a strong numerical alternative that can divide that same command into shorter intervals. All comparisons are on common endpoints. No intermediate labels are revealed at inference.

## Model and boundary

Use [the same dynamics, held-command training cohorts, grids, observation model and zero-time tests](structured.md) as before. The linear state readout omits the residual contribution from the current control. The full event encoder sees each command once per contiguous run. A point encoder excludes history outside the recurrence. The native GRU and CfC have the ordinary token embedding, residuals and time access. A comparison with them changes the context and readout as well as the cell. Use the matched event ablations for causal interpretation. The event residual control has the same liquid cell as frozen but adds the input context before its normalized readout.

[The paired model](../dynamics/clock.py) splits the width into coordinate pairs $(q,v)$. For each pair a learned map of the current context predicts an equilibrium $c$ and four nonnegative parameters. Over a constant command evolve a centered pair $e=h-c$ by

$$
h'=c+F_x^{-1}(\exp(sM) F_x(e)),\quad
M=\begin{pmatrix}-d_1&a\\-b&-d_2\end{pmatrix},\quad
s=\Delta/0.24.
$$

The two decay rates are twice sigmoid of their logits minus 2 inside the sigmoid. The two couplings use a shift of 1 instead. Centers are tanh. The trace is negative and the determinant positive for real finite logits. For this fixed context the dynamics approach one equilibrium. That restricts the model on the bistable relay and implies no stability claim under arbitrary switching.

- **Paired.** $F_x$ is the identity.
- **Shear.** First replace $q$ with $q+g_x v$, then $v$ with $v+k_x q$ using the updated coordinate. This is an invertible linear change of basis.
- **Nonlinear.** Use $q+g_x\tanh(v)$ and then $v+k_x\tanh(q)$. In both variants the learned coefficients are 0.75 times tanh, and the inverse subtracts the two terms in reverse order. They have identical learned shapes. Only the operation on the other coordinate differs. The point arm uses this nonlinear map with the pointwise encoder.

For $m=(d_1+d_2)/2$, $r=(d_2-d_1)/2$, the trace-free matrix $B=M+mI$ satisfies $B^2=(r^2-ab)I$. With $z=s^2(r^2-ab)$ the exponential is $\exp(-ms)[C(z)I+s S(z)B]$, using $\cosh\sqrt{z}$ and $\sinh\sqrt{z}/\sqrt{z}$ for positive $z$ and the trigonometric continuations for negative $z$. At zero both functions equal one. The implementation predicts displacements, uses the series through the cubic term in $z$ for $|z|<0.001$ and avoids the square-root singularity. For a held context the ideal maps compose for arbitrary subdivisions by cancellation of the two coordinate maps. In floating point check the numerical discrepancy. Unchanged time alone does not preserve context if token attention or measurement jitter alters it.

The change of coordinates follows the general idea of [Neural Conjugate Flows](https://ojs.aaai.org/index.php/AAAI/article/download/33710/35865). Matrix exponentials and direct flow parameterizations appear in [Neural Flows](https://proceedings.neurips.cc/paper/2021/file/b21f9f98829dea9a48fd8aaddc1f159d-Paper.pdf). Here we test a particular restricted family under switched commands with an explicit control for linear reparameterization. We make no priority claim for the construction.

## Numerical controls

[Feedback](../dynamics/feedback.py) uses the same token-normalized time and bias-free state projection. Let $L(h,z,t)$ relax $h$ exponentially toward $\tanh v(x,z)$ at rate $\mathrm{softplus}(r(x,z))$ over $t$. Frozen uses $L(h,h,s)$. Define $p=L(h,h,s/2)$. Halves uses $L(p,p,s/2)$. Midpoint uses $L(h,p,s)$. These three use the very same initial weights for each seed but receive separate training. The unconstrained-direction field replaces relaxation with a neural derivative $2\tanh(f(x,h)/2)$ and an explicit midpoint integrator. Each component is bounded, though a large step can still be inaccurate. Report coarse and refined prediction error for every model. Halves and midpoint use two network evaluations per interval, and each uses sixteen on x8 fine. Do not label these cost matched to one matrix update.

## Evaluation

Training uses 12 seeds and 768 updates, width 64, batch size 64. The same ID cases and held-out endpoints are shared across arms and training seeds. Test independence of commands and the repeated training mixture separately. Use x8 RMSE as primary, x3 as mild, long3 for duration and zero, short and jitter for continuity checks. Include all ID failures. Report the ordinary harness comparisons against token GRU as one family. Flag any paired model whose RMS coarse-vs-fine discrepancy under exact controls exceeds 0.001.

For each of four independent-command systems, compare nonlinear one-step against the linear shear, paired, damped, refined token GRU and refined midpoint. This is one additional family of 20 hypotheses. Use two-sided exact paired sign flips, Holm correction, paired Student intervals and positive error reduction as benefit. Call a lead strong only with all 12 paired ID qualifications, at least 10% lower mean RMSE, no reversal at x3, positive lower 95% interval and adjusted p below 0.05. Report results even when several criteria fail. Repeat the contrasts descriptively on repeated-command training. A point-vs-event contrast measures a change of history access. An advantage on a linear system over an unstructured model alone would give little evidence that nonlinear coordinates are necessary.
