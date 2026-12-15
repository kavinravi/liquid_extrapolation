# What should a fitted GRU do at one and a half time steps?

Exploratory [pilot](../configs/fractional_pilot.json), 14 December 2026 UTC. The earlier [gate comparison](time_gates.md) trained each architecture on a range of durations. Their learned weights differed, including their ID performance. Here **all training examples have one duration**. We can change the extension to fractional time while keeping training fixed, including every parameter, activation and weight derivative at the training step.

Use the original [four controlled systems](structured.md). The nominal physical duration is 0.24. Every path starts from zero and the only inputs are the current drive, mode and duration. Train 384 updates of 64 trajectories, each with 24 commands. Compare Transformer event attention with a GRU, affine relaxation or full feedback, the same GRU and full feedback with a pointwise input encoder, the task-informed damped pair, and an ordinary token SwiGLU Transformer. The five recurrent variants of interest use a linear state readout and a command encoding independent of step length. The event encoder counts each contiguous command once. The GRU is the ordinary discrete gate during fitting. An affine model has an exact frozen-coefficient time rule. For the two nonlinear cells the [gate derivation](gate_interpretation.md) only holds if the gate and proposal are frozen.

The evaluation has 192 command paths. Include control durations of 0.5, 1.5 and 2 nominal steps and independent durations uniform in [0.25, 1.75], on matching controls. Also test the last distribution for 96 commands with the same first 24. Full-trajectory RMSE at 1.5 is primary. ID requires under half the error of always predicting zero. The integrator uses the original analytic solutions for cascade and oscillator, twelve RK4 substeps for relay and 32 for Duffing. The [checks](../tests/test_fractional.py) compare a doubled command to two half-length command integrations.

## Inference with a frozen cell

For each command, keep its encoded context fixed. Let $F$ be the learned one-step map on the current hidden state, $h_i=F^i(h)$ and $d_i=h_i-h_{i-1}$. In a query at duration $t$ in [0,2], predict a **single next hidden state**, then read it out and feed it to the next command. There is no future input or observation in the intermediate states. The [implementation](../fractional/__init__.py) uses the following rules.

| Rule | Cell evaluations | Operation |
| --- | ---: | --- |
| Fixed | 1 | Always use $F$. |
| Power | 1 | Raise the retention to $t$ with the proposal held fixed. |
| Odds | 1 | Scale the proposal odds by $t$. |
| Remainder | 2 | Use power on the first $\min(t,1)$ then power again on the remaining time. |
| Blend | 2 | Linearly interpolate between consecutive $h_i$ bracketing $t$. |
| Quadratic | 2 | Evaluate $h+t d_1+\frac{t(t-1)}2(d_2-d_1)$. |
| Cubic | 3 | Add $\frac{t(t-1)(t-2)}6(d_3-2d_2+d_1)$ to the quadratic. |
| Halves | 2 | Apply power twice, each for $t/2$. This can change predictions at $t=1$. |

The polynomials are ordinary Newton finite differences. The quadratic is the unique polynomial of degree at most two matching $h_0,h_1,h_2$. Under an affine change of hidden coordinates, the interpolated state transforms in the same way because its coefficients sum to one. Under a nonlinear change there is no such guarantee. For a smooth latent trajectory sampled exactly at integer times, each component's quadratic error is bounded by $\max|h'''|\,|t(t-1)(t-2)|/6$ on this interval. In physical units the bound scales with the cube of the nominal step. Actual iterates have fitting error as well. At 1.5 the weights on the three states are −1/8, 3/4, 3/8. Negative weights allow overshoot. Repeated application can be unstable.

All but halves agree at one nominal step. All but fixed preserve the state at zero. Blend, remainder, quadratic, cubic and halves give the two repeated unit updates at two nominal steps in exact arithmetic. The experiments retain all model outputs, including missing or divergent outcomes. A two-evaluation comparison counts applications to the same hidden state dimension with the same encoded input. It does not equate wall clock time across different cells. The training-grid identity for each rule is checked before comparison.

Interpolating iterates has prior mathematical precedent. [Gelfreich and Vieiro](https://arxiv.org/pdf/1711.01983) and [their subsequent work](https://arxiv.org/pdf/2411.03188) construct interpolating vector fields using polynomial interpolation. Here we use the interpolated **endpoint** directly on a learned hidden state. This assumes a smooth continuation. [Aliasing](aliasing.md) still prevents any guarantee of exact recovery without additional assumptions. No priority claim for this construction.
