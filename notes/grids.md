# Falsifying a clock mechanism with paired observation grids

Written on 13 December 2026 (Pacific) after the 200-fit replication and before any training of these models on these tasks. The switching task showed advantages for both exponential updates. The more expensive hidden-feedback version did not separate clearly from the input-only one. This follow-up creates **new development tasks**. No example comes from the original held-out generators.

## What has to survive?

A controlled system receives a constant command for a duration. If we report that command as three shorter observations, the state at the end should be the same. A recurrent cell can have this property while a Transformer containing it violates it. Time can enter the keys and values, and repeated controls can change the attention weights. We test the cell and its context separately.

**Primary outcome.** Per-seed endpoint RMSE for the coarse x8 representation below. Preselect six comparisons, each tested separately on three systems, using 8 paired seeds and 95% paired Student intervals. Treat this grid as mechanistic exploration. For the six contrasts within each system give two-sided paired sign-flip p-values and Holm adjustments. Require a mean relative error reduction of at least 10%, no x3 reversal, all seeds' ID RMSE below half the zero predictor, and a positive lower paired interval before calling a strong lead. Corrected p-values are reported separately. Claim no general law based on a single family.

1. Event affine vs token affine. Does holding context fixed help a scan-compatible recurrence?
2. Event spiral vs token spiral. Does the same context change help coupled linear dynamics?
3. Event cubic vs event affine. Does an exact, contracting state-dependent rate help?
4. Event pitchfork vs event cubic. Does permitting multiple stable states help?
5. Event spiral vs event affine. Does rotation matter even without nonlinear feedback?
6. Event affine vs point affine. Does attention earn its cost?

Also compare the event GRU and CfC, feedback relaxation, ordinary SwiGLU, delta, and attention-free models. A zero predictor can agree perfectly with itself on all grids. Agreement alone never earns a win. Report the independent fine-grid prediction error, the difference between representations at their common endpoints, ID refinement by 4, and long-horizon x3. Retain fits that fail the ID gate. No selection on the original reserved tests.

## Generator

State starts at zero. An event supplies a scalar command $u\sim U[-1,1)$ and independent equiprobable bit $m$. These and duration are the only input coordinates. Each system reports $y$ at the end of every interval, with **no observations fed back**. The command is held fixed throughout the interval. This tests open-loop prediction from known controls and differs from the pilot's teacher-forced training. Draw independent event durations $d\sim U[0.18,0.30)$. Input and label conversion to float32 follows integration in float64.

| Pair | Distinct events | Duration per event | Subintervals | Expected total time |
| --- | ---: | --- | ---: | ---: |
| Train | 24 | $d$ | 1 | 5.76 |
| ID | 24 | $d$ | 4 | 5.76 |
| x3 | 8 | $3d$ | 3 | 5.76 |
| x8 | 3 | $8d$ | 8 | 5.76 |
| long3 | 24 | $3d$ | 3 | 17.28 |

Coarse and fine views within a pair use exactly the same controls and elapsed time up to floating-point conversion. Refined outputs are scored only at the original endpoints. Across rows the number of distinct commands and the variance of total duration change, even when the expected total time is fixed. The refined x3 and x8 intervals lie inside training support but the repeated commands are unusual. Evaluate both representations, including the simple option of subdividing intervals at inference. A within-pair difference isolates a representation change, not a different physical trajectory. ID and new shifts use independent streams.

- **Cascade.** $\dot z=(0.5+3.5m)(u-z)$ and $\dot y=2(z-y)$. Use the exact [two-pole transition](benchmark_protocol.md#3-switching-system-with-a-hidden-filter) with IID modes here.
- **Relay.** $\dot z=(1+2m)(\tanh(3u)-z)$ and $\dot y=-y+\tanh(1.8y+1.4u+0.4z)$. A held command near zero permits two stable responses. This differs from the polynomial cell below. Use six RK4 steps per fine interval and test convergence on a finer mesh.
- **Oscillator.** $\ddot y=-2(0.22)\omega\dot y-\omega^2(y-u)$, $\omega=1.8+2.4m$. Use the exact damped sinusoid. This unfavorable case for purely relaxing states also gives a task-aligned rotation control.

## Mechanisms

For token models give $(u,m,\Delta/0.24)$ to the common two-block Transformer. CfC additionally sees physical $\Delta$ and the other time-aware updates use $s=\Delta/0.24$. The final readout is a normalized linear projection of the sum of the post-attention representation and the final update. All models minimize MSE over post-interval outputs. No residual is added from the observation.

**Event context.** Give $(u,m)$ to both attention blocks. Let $j_t$ count exact command changes from the beginning through $t$, including the first command. The only visible keys are the first occurrence in each contiguous run up to $t$. Use the ALiBi offset $j_k-j_t$. Queries at a repeated control then have identical embeddings, masks and attention offsets. By induction their post-attention representations are equal. This is causal because no future information is needed to mark an event start. Time still passes through the final cell at every step. GRU gets a learned vector times $s$ added to its input. CfC gets its direct gate interval. The other cells use $s$ in the update. Exact command equality is a modeling assumption. It is inappropriate for a stream in which two equal-valued events have a distinct physical effect or arbitrary measurement jitter.

**Point context.** Replace the attention and first FFN computations with a residual pointwise MLP of dimensions $d,3.5d,d,3.5d,d$ on the control embedding, with SiLU between maps. It uses the same final recurrence and readout and approximately the same number of learned weights.

For any of these contexts call the final cell's normalized input $x$. Compute its coefficients with an MLP with one SiLU hidden layer. The event and point versions of the four cells below preserve common endpoint predictions upon subdivision of a constant command in exact arithmetic. This is a conditional statement about deterministic held controls. It does not apply across a change in command.

- **Affine.** The input-only exponential relaxation from [replication](replication.md), width $2d$. Its center is constant during subdivision, so two consecutive retentions multiply.
- **Cubic.** Let $e=h-c(x)$ and evolve $\dot e=a(x)e-b(x)e^3$. Output $c=\tanh c_0$, $a=-\mathrm{softplus}(a_0)$, $b=\mathrm{softplus}(b_0)$ via width $1.5d$. Its instantaneous decay rate $-a+b e^2$ depends on state. Solving the linear equation for $e^{-2}$ where $e\ne0$ and extending continuously at zero gives

$$
e(s)=\frac{e(0)\exp(as)}{\sqrt{1+2b e(0)^2 s\,\operatorname{exprel}(2as)}},\qquad
\operatorname{exprel}(z)=\frac{\exp(z)-1}{z},\quad \operatorname{exprel}(0)=1.
$$

  The step derivative in the initial error is $\exp(as)$ divided by the denominator cubed. It is at most one when $a\le0$. The implementation uses a short series near zero. The formula is tested against numerical integration, including gradients and the $a=0$ limit.
- **Pitchfork.** Same update, with $a=1.25\tanh(a_0)-0.5$. At $a>0$ the center is locally repelling, with two attracting errors $\pm\sqrt{a/b}$. This allows a persistent branch choice under a constant input. It can amplify small differences and has no general contraction guarantee. Test on the finite duration range specified here.
- **Spiral.** Evolve each pair about a learned center $c$ by $h'=c+\exp(-rs)R(\omega s)(h-c)$ where $R$ is a planar rotation. Predict $r=\mathrm{softplus}(r_0)$, $\omega=2\tanh(\omega_0)$ per pair, plus $d$ tanh centers, via width $2d$. Rotations in a common plane compose and their scalar gains multiply. The step is affine in state, including its cross-coordinate coupling.

Only the cell family and access to duration are controlled. The token vs event contrast bundles two changes, removal of time from the context and a representation of repeated commands by one attention key. In the coarse training data commands almost surely change, so the key mask alone contributes no train-time signal. The rotation and nonlinear families impose different functional constraints in addition to parameterization. No first-use or architecture novelty claim is inferred from these tests.

## Cost and integrity

[Full grid](../configs/grids.json) uses 16 models, three systems, eight fresh seeds, 768 updates of 64 training sequences of length 24 per fit, width 64 and 512 evaluation paths per condition. This is 384 fits. Clock normalization and parameterizations are fixed in advance. The short [check](../configs/gridcheck.json) is excluded. Target a maximum of four GPU-hours for this phase. Use the same gradient, timing, file checks and per-token archives as the replication. Record all conditions. An evaluation-time error above 0.001 RMS between paired outputs of a guaranteed model triggers numerical investigation. Keep the original H1 and H2 test conditions separate.
