# A changing boundary and two clocks

[MagNet development protocol](flux_pilot.md) · [Graft](../flux/cells.py) · [Calibrated control](../flux/sensor.py) · [Numerical checks](../tests/test_flux.py)

The input changes between two observations. Even when the input changes linearly, the internal target may stand still for part of the interval. Here are two ways to integrate the change. The first replaces the last feedforward sublayer of the Transformer. The second lets a Transformer or a small MLP read the history once. A physical state model handles the subsequent evolution. Both use established [play and stop operators](https://pmc.ncbi.nlm.nih.gov/articles/PMC10051722/) and first-order relaxation. [Krikelis, van Berkel and Schoukens](https://doi.org/10.1016/j.ifacol.2021.08.443) already used a neural hysteresis layer followed by linear dynamics.

## The elementary integral

Let $z$ relax toward $p$ at a constant rate $r$, so $\dot z=r(p-z)$. Write $a=r\Delta t$, $G(a)=1-e^{-a}$ and

$$
F(a)=1-\frac{1-e^{-a}}{a},\qquad F(0)=0.
$$

If $p$ moves uniformly from $p_0$ to $p_1$ over the entire interval, the exact next value is

$$
z_1=z_0+G(a)(p_0-z_0)+F(a)(p_1-p_0).
$$

This follows by integrating $a e^{-a(1-v)}(p_0+v(p_1-p_0))$ over $v$ from zero to one and adding $e^{-a}z_0$. For a short interval the implementation evaluates $F$ by its Taylor series through degree four below .01. The next term there has magnitude at most $10^{-10}/720$. The code uses expm1 elsewhere to avoid cancellation in $G$.

## A moving interval in the last feedforward position

At every observed token, two learned functions of the normalized attention residual give a center and a nonnegative radius for each channel. Write the lower and upper limits as $\ell$ and $u$. Initially project zero into the first interval and set $z=p$. Each new token projects the preceding $p$ into its interval,

$$
p_1=\min(u_1,\max(\ell_1,p_0)).
$$

Interpolate both limits linearly. If $p$ moves up, the lower limit catches it. If $p$ moves down, the upper limit catches it. In either case $p$ stands still until contact and then follows the moving limit. The **last fraction of the interval** during which it moves is

$$
\beta=
\begin{cases}
(p_1-p_0)/(\ell_1-\ell_0)&p_1>p_0,\\
(p_0-p_1)/(u_0-u_1)&p_1<p_0,\\
0& p_1=p_0.
\end{cases}
$$

The old point belongs to the previous interval. Both nonzero branches therefore have a positive denominator and $0<\beta\le1$. Linear interpolation keeps every intermediate interval ordered. Applying the integral first to the waiting time and then to the movement gives

$$
z_1=z_0+G(a)(p_0-z_0)+F(\beta a)(p_1-p_0).
$$

Add $z$ to the Transformer residual. The **ramp** version predicts the rate from the token and its SiLU transform. **Feedback** replaces that transform with the old $p$. **Hold** applies $G(a)$ to the full error from the new endpoint. **Linear** moves a point target across the full interval. **Play** uses $p$ directly without a lag. The first four have 21,761 parameters at width 32, exactly the size of the ordinary two-block SwiGLU Transformer. The bounds can retain different values under an indefinitely repeated input. The lag retains those differences as well.

### What information is missing from an endpoint update?

Take unit duration and rate, $p_0=z_0=0$ and final interval $[1,3]$. The initial interval can be $[0,2]$ or $[-1,1]$. The final play value is one in both cases. The true final $z$ is either $F(1)$ or $F(1/2)$. A method given just the two starting states, the new interval, the duration and the rate must return the same value for both. Its worst absolute error is at least

$$
\frac{F(1)-F(1/2)}{2}=\frac{(1-e^{-1/2})^2}{2}\approx0.07741.
$$

The midpoint attains the bound on these two inputs. Keeping the preceding limits removes this ambiguity. An unrestricted attention mechanism can already retrieve earlier values. The bound applies only to the indicated information restriction.

Subdivision of the **same linear limits** at fixed rate leaves the exact endpoint invariant. The Transformer may change the limits and the rate on receiving another token, even if it carries a linearly interpolated $B$. No such invariance is claimed for the full graft.

## A control with exact subdivision in input space

Read the initial nine observations once. Predict initial normalized displacements $q$, initial lags $z$, two positive rates per channel and a common correction to the linear term. Fix radii $R$ logarithmically from $0.02\times10^{-1.5}$ to $0.2$ T. Define $D=\Delta B/R$. Within a linear segment let $q$ follow $B/R$ until it hits the nearer wall in the direction of motion. It then stays at that wall. For $D=0$ let the free rate govern the whole interval, including when resting at a wall.

$$
q_1=\operatorname{clip}(q_0+D,-1,1),\qquad
\eta=\begin{cases}
\min(1,(1-q_0\operatorname{sign}D)/|D|)&D\ne0,\\
1&D=0.
\end{cases}
$$

Here movement occupies the **first fraction** $\eta$. During movement the lag follows $q$ at rate $r_f$. After contact it follows the stationary $q$ at rate $r_b$. Put $a=r_f\eta\Delta t$ and $b=r_b(1-\eta)\Delta t$. Applying the integral twice gives

$$
z_1=z_0+G(a+b)(q_0-z_0)+[G(b)+e^{-b}F(a)](q_1-q_0).
$$

Predict a linear combination of the changes in $q,z$ and $B$. All coefficients and initial states are fixed before the future path arrives. With a nonzero constant velocity the distance to contact decreases linearly until it is zero. Splitting before or after contact therefore preserves the two durations, and exact propagation of the same differential equation gives the same endpoint. For zero velocity the fixed free rate composes as well. This proves invariance to all subdivisions of a linear input segment in exact arithmetic. Actual newly measured points can change the path. The **tied** control averages the two rates before integration. **Hold** uses the same total exposure but replaces the bracket by $G(a+b)$. **Unit** uses one time unit per input. The latter two do not share the invariance in general.

### An extrapolation limit even with a correct solver

Suppose training trajectories never touch the wall. The observations then give no information about $r_b$. For example start at zero, drive $q$ to one in time $s$ and continue pushing for another $w>0$. The endpoint is

$$
z=1-[1-F(r_fs)]e^{-r_bw}.
$$

For any pair of positive candidate bound rates, the minimax absolute error conditional on the common training set is at least half the difference of these two endpoints. One noiseless response at any known $w>0$ distinguishes them for this example. This is a limitation on extrapolating into an unobserved regime, even for a calibrated conditional model with exact integration. The magnetic data do not identify the two abstract rates directly.
