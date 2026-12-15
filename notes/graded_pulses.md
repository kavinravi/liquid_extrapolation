# Three resolution regimes for a transported signal

14 December 2026 UTC. This strengthens the [fast-switching bound](pulse_limit.md) by covering **every minimum duration up to one**, with the same predictor. It also allows randomized adaptive calibration and any nondegenerate slope interval. It remains a result about the [specified two-pulse experiment](two_pulse.md).

## Statement

Fix $0<a<L$, $B>0$, $0<c<1$ and $h>0$. On $[-1,1]$ the unknown field satisfies $g(0)=0$, $a\le g'\le L$, and $g'$ is $B$-Lipschitz. Starting at zero the actuator obeys $\dot z=g(u-z)$. The speed $1+cz$ advances a tracer through one unit of volume. A measurement is the time average of outgoing tracer flux on a command interval. Calibration uses at most $N$ reset experiments, each with constant tracer one throughout the pipe and at its input. Drive at amplitude $r\in[-1,1]$ for time $h$, then zero for the same duration. Each reported mean can differ from its exact value by at most $\epsilon$. Select all calibration probes before being given the prediction inputs. Probe choices may depend on preceding calibration results and private randomness.

At prediction the pipe is empty and the actuator at rest. Supply all drive, duration and tracer commands. The drives satisfy $|u|\le 1/2$, durations are at least $\tau$, and there is no upper bound on the horizon. There is no additional state or output observation. Use either maximum absolute error over tokens and tracer signs, or the square root of expected mean squared error over tokens with independent fair tracer signs. Take expectation of the loss over the algorithm's random seed, then the worst case over plants, drive schedules, lengths and allowable measurement errors. Both losses have the same minimax order.

For $\rho=\max(1/N,\epsilon^{1/3})$ sufficiently small and $0<\tau\le 1$ the order is
$$
 \boxed{\displaystyle \min\{1,\ \rho^2/\tau,\ \rho^3/\tau^2\}.}
$$

Constants can depend on the five fixed parameters only. The bounds also hold with the root outside the expectation over random seeds, by Jensen for the lower bound and a deterministic upper construction. The dimensionless cut at one fixes units. Any fixed finite upper bound on the *minimum* duration works, with different constants.

| Minimum command duration | Worst conditional RMSE or uniform error, up to constants |
| --- | --- |
| $\tau\ge\rho$ | $\rho^3/\tau^2$ |
| $\rho^2\le\tau\le\rho$ | $\rho^2/\tau$ |
| $\tau\le\rho^2$ | Constant |

Two facts make the first line possible. The unknown field is harder to estimate than its time integral. Near zero the smoothing in the measured responses weakens, and a graded sampling grid compensates for this.

## Upper bound

Write $\phi_s(r)$ for the flow of $\dot r=-g(r)$. Recover the mean residual curve $F$ and the terminal displacement $q$ as in [the identification argument](two_pulse.md). The first measurement gives $F(r)$ up to $\epsilon/c$, and the second gives $-F(-q(r))$ with the same error. We will use
$$
 h g F'=q,\qquad g\,\phi_h'=g\circ\phi_h,\qquad q=r-\phi_h.
$$
The derivatives of $F$ and $q$ have positive lower bounds, finite upper bounds and finite Lipschitz constants depending only on the fixed parameters. Also $|g(r)|\ge a|r|$.

### Interpolate the two curves

On either side of zero use $M$ panels with boundaries $r_i=\pm (i/M)^{3/2}$ for $0\le i\le M$. Probe all boundaries and arithmetic midpoints, $4M+1$ amplitudes in total. Choose $M=\lfloor 1/(8\rho)\rfloor$, so $M\asymp1/\rho$ and the budget is respected. Set values at zero to their known value. Interpolate the three values on each panel by a quadratic, continuously across boundaries. First interpolate $F$ to obtain $\hat F$. At each node invert $\hat F$ on the negated second measurement after subtracting the baseline and dividing by gain, then negate the inverse to obtain $\hat q_i$. Clip the inverse argument to the range. Interpolate these nodal estimates by the same rule to obtain $\hat q$.

Here are the accuracy details. Let $f$ be $F$ or $\phi_h$. In both cases $g f'=P$, with $P=q/h$ or $P=g\circ\phi_h$. Both $P'$ and $f'$ are uniformly Lipschitz. On a panel a distance $r>0$ from the origin, expand around its endpoint $x$ nearest zero. In
$$
 g(x)[f'(v)-f'(x)]=P(v)-P(x)-[g(v)-g(x)]f'(v)
$$
replace each increment on the right by its linear part and $f'(v)$ by $f'(x)$. The remainder is bounded by $C|v-x|^2$. Dividing by $|g(x)|$ shows that $f'$ is within $Cd^2/r$ of a linear function on the panel of length $d$. Its integral approximates $f$ to $Cd^3/r$. This applies to $q$ as well. For $i\ge1$ a panel starting at distance $r_i$ satisfies $d^3/r_i\le C M^{-3}$. On the first panel $d=M^{-3/2}$ and bounded Lipschitz derivative alone gives error $Cd^2$ for a linear approximation.

Quadratic interpolation reproduces those approximating polynomials. Its sup norm as a map from the three samples is bounded by a numerical constant and the derivative operator by $C/d$, by scaling the three Lagrange basis functions. Thus the uniform $\hat F$ error is $O(\rho^3)$. Its derivative error on each panel is at most $C(d+\epsilon/d)$ by the linear approximation, hence $O(\rho)$ since $c_1\rho^{3/2}\le d\le C_1\rho$. For small enough $\rho$ this gives positive slope bounded away from zero, including both one-sided limits. Inversion is stable, so every recovered $q$ node has error $O(\rho^3)$, including any clipping. The same value and derivative estimates follow for $\hat q$.

The weighted derivative error is better. Off the first panel,
$$
 |v|\,|\hat F'(v)-F'(v)|
 \le C |v|\left(d^2/r_i+\rho^3/d\right)\le C\rho^2,
$$
using $|v|\le C r_i$ and $d\ge c_1\rho\,r_i^{1/3}$ with distances taken in absolute value. On the two panels touching zero the earlier derivative estimate also suffices. All estimates hold on each closed panel with the derivative from that panel.

### Evolve between commands

Define the fitted residual dynamics in the coordinate $w=\hat F(r)$ by
$$
 \dot w=-\hat q(\hat F^{-1}(w))/h .
$$
This is globally Lipschitz on its range and points toward zero. The residual remains between its initial value and zero. Across arbitrary switches both actuators stay inside $[-1/2,1/2]$, so all residuals are in the calibrated domain. At almost every time the physical fitted vector field is $\hat g=\hat q/(h\hat F')$. Crossing a finite panel boundary causes no ambiguity because the coordinate dynamics are continuous. The nodal and weighted estimates and $|g(r)|\le L|r|$ imply
$$
 \|\hat g-g\|_\infty\le C\rho^2
$$
on panel interiors with either one-sided value allowed. Scalar contraction of the true system gives state error at most $C\rho^2$ uniformly in time.

There is another estimate. From a common starting residual the initial coordinates $F(r)$ and $\hat F(r)$ differ by $O(\rho^3)$. If two evolving coordinates satisfy $\hat w\ge w$, the corresponding residuals obey
$$
 \hat r-r\ge (\hat w-w)/\sup F' - C\rho^3 .
$$
Using the positive lower and finite upper slopes of $q$ gives $\hat q(\hat r)-q(r)\ge k(\hat w-w)-C\rho^3$ for a constant $k>0$. Reverse signs for the opposite order. Therefore the absolute coordinate error has upper derivative at most $-k'|\hat w-w|+C\rho^3$, including equality by the absolute error bound. Inverting gives residual and actuator error $O(\rho^3)$ for **any length of one held command** from identical states.

At each switch, compare the fitted state first to the true flow from the same starting state, then to the true flow from the true starting state. The second error contracts by at least the factor $e^{-a\tau}$ over each complete command. Geometric summation bounds the state error at all times by $C\rho^3/(1-e^{-a\tau})\le C'\rho^3/\tau$. Combine the two estimates. The [one-volume transport inequality](two_pulse.md#why-the-accuracy-bound-does-not-grow-with-elapsed-time) multiplies the uniform speed error by at most $C/\tau$ and the flux is itself bounded. This proves the upper bound.

## Lower bound

### Calibration cannot see a narrow band

Use the [zero-moment construction](pulse_limit.md) with the baseline slope $\lambda=(a+L)/2$. In a band of width $\ell$ centered at $r_*\in[1/4,3/8]$, take
$$
 \frac1{g_1(r)}=\frac1{\lambda r}-\alpha\ell^2\psi(x),\qquad
 x=2(r-r_*)/\ell,\qquad
 \psi(x)=(1-x^2)_+^3(1-9x^2).
$$
Elsewhere use $g_0(r)=\lambda r$. For fixed sufficiently small $\alpha>0$ the perturbed field is in the class, by the derivative bounds of the original construction with $\lambda$ in place of two. Let $J(x)=x(1-x^2)_+^4$, so $J'=\psi$. Both the integral and the first moment of $\psi$ vanish. Any baseline held command whose starting and ending residuals are outside the band has exactly the same end and mean under both fields. A complete crossing changes neither primitive.

For the finite-probe case lay out $8N$ disjoint closed bands of equal width comparable to $1/N$ inside $[1/4,3/8]$, separated by gaps. Imagine the algorithm interacting with the baseline, with all its randomness fixed. The at most $4N$ marked endpoints hit at most half the bands. On every unhit band the observed answers and hence all choices are identical, by induction. For the precision case a single band of width $k\epsilon^{1/3}$ suffices. The field difference is $O(\ell^2)$, and the time spent in the band per held command is $O(\ell)$, so the two pairs of readings differ by at most $C\ell^3$ even for partial crossings. Use the exact baseline answers for both experiments. Choose whichever construction yields width comparable to $\rho$.

### A drive that detects partial as well as full crossings

The centered drive of the earlier argument can cancel the effect of the band when commands last longer. Move its starting residual to
$$
 R=r_*+\ell/16.
$$
Alternate drives $R$ and $-R e^{-\lambda s}$ for equal durations $s$. The baseline resets after each pair. For an altered positive leg starting at residual $r_i$ and ending at $r_f$ after time $t$, exact integration gives
$$
 r_f=r_i e^{-\lambda t}
 \exp\!\left\{-\lambda\alpha\ell^3[J(x_i)-J(x_f)]/2\right\}.
$$
Write $D=z_1-z_0$. The uniform field bound and contraction imply $|D|\le C\ell^2$ at all times. At each positive start $r_i=R-D$, so for small enough $\ell$ we have $1/10\le x_i\le 3/20$. As the residual decreases, $J(x_i)-J(x_f)$ is always nonnegative and is at least $k\min(1,t/\ell)$. Indeed $J'$ is uniformly positive from zero to $3/20$, and $J$ is nonpositive at all negative arguments. While $x_f\ge0$ the residual moves at speed bounded below by a fixed positive constant. Thus for $0\le t\le s$ and $s$ below a fixed small constant,
$$
 D(t_{\rm start}+t)\ge e^{-\lambda t}D(t_{\rm start})+k\ell^2\min(t,\ell).
$$
Every negative leg is outside the band and multiplies $D$ by $e^{-\lambda t}$. Starting at zero, summing the contributions of the completed positive legs in the preceding time unit gives
$$
 D(t)\ \ge\ k\ell^2\min(1,\ell/s)\qquad (t\ge1).
$$
There are at least a constant times $1/s$ such legs and none of these contributions is reduced by more than a fixed exponential factor over that unit.

Choose $s\in[\tau,2\tau]$ and an integer number of periods per unit volume exactly as in the [aligned-delay argument](pulse_limit.md#make-the-delay-visible-at-the-query-grid). The baseline advances $V(s)=s[2+cR(1-e^{-\lambda s})]$, so the integer exists for all sufficiently small $\tau$, independently of $\ell$. Use eight volumes. The last half of the output rows each consume exactly one baseline input token. The excess speed on the last volume of travel displaces the alternate entry endpoint by at least $k\ell^2\min(1,\ell/s)$. As in the original proof, the alternate input window has length comparable to $s$ and intersects a bounded number of tokens. The row difference has Euclidean norm at least
$$
 k\min(1,\ell^2/s,\ell^3/s^2).
$$
A fair-sign expectation squares this norm. Half the rows suffice for the claimed RMS separation. The uniform loss dominates it.

For the remaining minimum durations, bounded away from zero but at most one, use one command with drive $R$ and duration two. Both plants have passed the front. The same formula for a positive leg now gives $D(t)\ge k\ell^3$ for $1\le t\le2$ and $D(t)\ge0$ earlier. With a single sign, the difference of mean outgoing fluxes in absolute value is $c\int_0^2 D(t)\,dt/2$, at least $k'\ell^3$. This suffices throughout the remaining range since the constants may depend on its lower cutoff.

### Randomized strategies

Choose the band uniformly and the baseline or altered system with probability one half. Use the same test schedule for both possibilities for that band. Even revealing the band at test time leaves the two predictions indistinguishable whenever the calibration missed it. For each fixed seed this happens for at least half the bands, or all bands in the precision argument. The triangle inequality lower bounds the average of the two losses by half the separation on each such band. Average also over the random seed. Some single choice of band and system therefore has expected loss at least a constant times the stated rate. No choice of plant after seeing the random seed is needed.

The scope is specific. Continuous trajectories, pulses with variable durations, access to the test drive before calibration or a known finite-dimensional parametric family change the information available. This result concerns the information in the measurements. It does not establish that a particular Transformer trained by gradient descent attains the rate.
