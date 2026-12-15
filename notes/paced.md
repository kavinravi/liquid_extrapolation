# Carrying a clock into a two-coordinate state

14 December 2026 UTC. The [first scalar cascade](integral.md) failed ID for all eight oscillator variants, despite passing subdivision tests where applicable. The [paired model](clock_sweep.md) can oscillate, but its centered direction and speed are fixed during each held command. The following development test combines the two ideas. Neither a claim of priority nor a speedup depends on this exercise.

## Model

Write $t=\Delta/0.24$. From one held context a shared SiLU network sets a filter rate $a$ via softplus, a target $u$ and coupling $g$ via tanh, and a center $c$ and stable two-by-two generator $M$ with exactly the [previous parameterization](clock_sweep.md). It predicts nine scalars per coordinate pair. The hidden projection has width $\mathrm{round}(6d/5.5)$ for state width $d$. The pair dynamics are

$$
\dot s=a(u-s),\quad \dot h=(1+gs^p)M(h-c),\quad p\in\{1,2\}.
$$

The three-dimensional joint state starts at zero. The head reads only the $d$ pair coordinates linearly. The auxiliary $d/2$ clock coordinates add memory even at comparable weight count. Since $|u|,|g|<1$, $s$ remains bounded by one and speed is strictly positive in real arithmetic. The speed changes damping and oscillation frequency together. The clock receives no feedback from the pair.

Let $x=at$, $\phi(x)=(1-e^{-x})/x$ by continuous extension at zero, and $\delta=s_0-u$. Then $s_1=u+\delta e^{-x}$. The time means of the two powers are

$$
m_1=u+\delta\phi(x),\qquad m_2=m_1^2+\delta^2[\phi(2x)-\phi(x)^2].
$$

The matrix at every instant is a scalar multiple of the same matrix. The update is $h_1=c+\exp[t(1+g m_p)M](h_0-c)$. A scalar affine prefix computes the filter states. Each second-stage matrix and offset now depends only on known quantities, so another affine prefix using two-dimensional vectors suffices. The [implementation](../paced/__init__.py) uses serial PyTorch operations and a small-argument series for the variance. No across-switch stability or parallel throughput guarantee. [Independent tests](../tests/test_paced.py) check both powers against DOP853 and verify equal endpoint predictions and gradients when splitting each command unevenly.

## Comparisons

Use an integral rule, an end rule setting $m_p=s_1^p$ over the full interval, and a local rule setting $m_p=((1-e^{-a})u)^p$ with no history dependence. Only end should differ upon subdivision of an unchanged command. Compare these six equal-shape variants with the previous pilots after checking identical training and evaluation bytes. Keep all failures.

- [Four simulated control-only laws](../configs/paced_clock.json) use the same event context, state-only linear readout and one training seed as the paired pilot. Check subdivision error and primary x8 RMSE separately.
- [Measured circuit](../configs/paced_silver.json) uses pointwise encoding, constant sampling and the [development split](silverbox.md). Here the only useful role of the clock is memory. No arrow or official multisine test data. One seed serves for development only.

All comparisons use width 32 and 384 optimizer updates. These pilots cannot certify a ranking or establish a general benefit from nonlinear state dependence.
