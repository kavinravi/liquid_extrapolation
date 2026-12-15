# A hidden-state clock with two affine scans

Added 14 December 2026 UTC after the first two-stage development fit. The two-stage pilot samples a summary at the end of an interval and then predicts a second transition. That order assumes the summary has already reached its new value for the whole interval. The [integrated cell](../cascade/integral.py) keeps track of how the first state changes *during* the interval. The mathematical construction is restricted to triangular dynamics. It does not apply to unrestricted mutual feedback.

## A held command

A width-$d$ SiLU MLP with one hidden layer of width $d$ predicts five vectors per input. Apply softplus to two rates $a,b$ and tanh to the two targets $u,v$ and coupling $g$. This uses $6d^2+6d$ trainable scalars, of the same leading order as SwiGLU. With the command fixed and duration $t$ in normalized units, write $x=at,\ y=bt$ and $\phi(x)=(1-\exp(-x))/x$ with $\phi(0)=1$. Both states start at zero. Each formula is coordinatewise. The model projects only the second state into the residual or the linear state readout.

The first state is a filter $\dot s=a(u-s)$, hence $s(t)=u+(s_0-u)e^{-x}$. The time average of $s$ is $\bar s=u+(s_0-u)\phi(x)$.

**Rate route.** Let $\dot h=b(1+gs)(v-h)$. Integrating the time-varying coefficient gives

$$
h(t)=v+(h_0-v)\exp[-y(1+g\bar s)].
$$

The joint vector field has a product $s h$ and is nonlinear even with the command fixed. The instantaneous rate stays positive under the stated parameter bounds since the first state is a convex combination of bounded targets and its initialization.

**Target route.** Instead let $\dot h=b((v+g s)/2-h)$. A variation-of-constants calculation gives

$$
h(t)=e^{-y}h_0+(1-e^{-y})(v+g s_w)/2,\qquad
s_w=u+(s_0-u)\frac{e^{-\min(x,y)}\phi(|x-y|)}{\phi(y)}.
$$

The last factor is the normalized exponentially weighted average of $e^{-a\tau}$ against $b e^{-b(t-\tau)}$ for $0\le\tau\le t$. The expression avoids cancellation when the rates coincide. This version is affine in the joint state and could itself be written as a triangular matrix recurrence. Both versions map the state cube into itself, preserve state at zero time and compose under subdivision of a held command in real arithmetic. Input-dependent equilibrium and target changes can still cause prediction error. Neither formula gives a general approximation guarantee for a new system.

## Two successive scans and controls

The first update has the form $A_i s_{i-1}+B_i$. Obtain every $s_{i-1}$ with an affine prefix operation. Compute the second update's coefficients in parallel using those initial states and the input. A second affine prefix operation suffices for every $h_i$. The map composition $(A_2 A_1,A_2 B_1+B_2)$ is associative. A parallel implementation is possible without replacing $s_{i-1}$ by a guess. Only the first state can affect both future states. The second does not affect the first. [Tests](../tests/test_integral.py) compare a doubling prefix scheme against serial evaluation including derivatives, compare the dynamics against SciPy DOP853 and check the zero-duration, equal-rate and repeated-command limits. Actual training uses serial PyTorch loops, with no acceleration claim.

Use four coupling inputs with identical parameter shapes on both routes. **Integral** uses the formula above. **End** freezes the first state at the new endpoint. **Reset** uses that endpoint with a zero initial state at every step. **Local** also fixes the first stage's duration to one. The latter two can still use history through attention and the second state. Only the integral rule is designed to compose across subdivisions as the specified differential equation. Local also composes when the first stage is absent and the second sees a constant effective coefficient. Under token attention the input to the cell itself generally changes upon subdivision.

The [residual pilot](../configs/integral_hybrid.json) pairs these eight alternatives with the three previous Transformer tasks. The [event pilot](../configs/integral_clock.json) pairs them with the four control-only systems, a bias-free linear readout and unchanged event attention. Use the same bank seeds and learning schedule as the corresponding one-seed pilots. Compare only after matching dataset digests. In particular, the cascade's true field contains a relaxation toward a filtered command. It favors the target route structurally. Oscillator, Duffing and the bistable relay are checks against falsely attributing alignment to a general advantage. The [circuit trial](silverbox.md) has fixed sampling, so it cannot isolate continuous time.
