# How fast can calibrated transport extrapolate?

14 December 2026 UTC. A matching lower bound for [two-pulse calibration](two_pulse.md). This is a worst-case statement over an explicitly restricted class. The argument constructs a pair of systems with matching observations and disagreeing predictions. Constants below can depend on the class, calibration duration and gain.

## Claim

Fix $0<c<1$, $h>0$, $0<a<2<L$ and $B>0$. Take scalar fields $g$ on $[-1,1]$ with $g(0)=0$, $a\le g'\le L$ and $g'$ Lipschitz with constant at most $B$. A deterministic calibration procedure may adaptively select up to $N$ pulse amplitudes in $[-1,1]$, each from reset with all-one tracer as [specified](two_pulse.md). Each of its two mean responses per probe has arbitrary error of magnitude at most $\epsilon$. At prediction it sees all commands, starting from rest and zero stored tracer, with drives bounded by $1/2$ and durations at least $\tau$. No test responses or internal states are shown.

Set $\rho=\max(N^{-1},\epsilon^{1/3})$. For sufficiently small $\rho$, in the regime $0<\tau\le c_0\rho$ for some class-dependent constant $c_0>0$, the minimax error is of order
$$
 \boxed{\displaystyle \min(1,\rho^2/\tau)} .
$$
This holds for either of two losses. The first is maximum absolute error over tokens and tracer signs. The second is the square root of the expectation over **independent fair tracer signs** of the mean squared error over tokens. In both cases take the worst physical system, calibration errors and drive schedule, including its length. The paired lower bound uses a horizon of at most eight time units. The upper bound has no horizon restriction. No matching claim is made at slower switch rates.

The upper bound follows by using a grid with spacing comparable to $\rho$ and at most $N$ knots in the [reconstruction](two_pulse.md). The rest of the note proves the lower bound. We use $C$ for finite positive upper constants and $k$ for positive lower constants, which can change across bounds.

## Hide a smooth change of field

Start from $g_0(r)=2r$. Choose a short band of length $\ell$ centered at $r_*\in[1/4,3/8]$ and contained in that interval. Define
$$
 \psi(x)=(1-x^2)_+^3(1-9x^2),\qquad
 \frac1{g_1(r)}=\frac1{2r}-\alpha\ell^2\psi\!\left(\frac{2(r-r_*)}{\ell}\right)
$$
inside the band and put $g_1=g_0$ elsewhere. The bump is $-1/10$ times the second derivative of $(1-x^2)_+^5$. Both its integral and its first moment vanish. It is uniformly positive for $|x|\le1/5$. For fixed sufficiently small $\alpha>0$, the two fields obey the stated assumptions. Indeed $g_1-g_0$ equals
$$
 \frac{4r^2\alpha\ell^2\psi}{1-2r\alpha\ell^2\psi}.
$$
The denominator stays above $1/2$. This difference and its first two derivatives are bounded by $C\alpha\ell^2$, $C\alpha\ell$ and $C\alpha$ respectively. In the central fifth of the band the difference is at least $k\ell^2$.

**Finite sampling.** Run the adaptive procedure on the noiseless linear field. Mark both endpoints of the residual path in each of the two held commands of every calibration. At most $4N$ points are marked. There is an unmarked open gap in $[1/4,3/8]$ of length at least $1/[8(4N+1)]$. Put a closed band of half that length inside it. Each baseline command either avoids the band or traverses it fully. For a positive decreasing residual, elapsed time and the residual integral are the integrals of $1/g$ and $r/g$ between the two endpoints. Both are unchanged over a full crossing. Thus the altered field ends at the same residual and produces the same mean on every such command. Negative and stationary residuals are unchanged too. By induction the adaptive choices and all responses coincide exactly. This gives $\ell$ of order $1/N$.

**Finite precision.** Alternatively center the band at $5/16$. Under either field a held trajectory spends at most $C\ell$ time in the band, since the band stays away from zero. With the same starting state, variation of constants around $g_0$ bounds the state discrepancy throughout a command by $C\ell^3$. A second command preserves the order of this bound by contraction. The measured means therefore differ by at most $C\ell^3$ uniformly in drive amplitude. Taking $\ell=k\epsilon^{1/3}$ for a sufficiently small fixed $k$, the noiseless returns of the linear system are allowed observations of both fields under the noise budget. The same construction works for every adaptive choice.

Use the larger of these two scales. The pair now has indistinguishable calibration data and $\ell$ comparable to $\rho$.

## Accumulate the hidden change with bounded drives

Use equal durations $s\in[\tau,2\tau]$, to be chosen below. Alternate drives $r_*$ and $-r_* e^{-2s}$. In the linear system each positive leg starts at $z_0=0$ and ends at $z_0=r_*(1-e^{-2s})$. The negative leg starts with residual $-r_*$ and returns to zero. Let $D(t)=z_1(t)-z_0(t)$. Exactly,
$$
 \dot D=-2D+(g_1-g_0)(u-z_1),\qquad D(0)=0.
$$
First, $|D|\le C\ell^2$ everywhere. On each positive leg the linear residual differs from $r_*$ by at most $2r_* s$. Choose $c_0$ small enough and then $\rho$ small enough that $2r_*s+C\ell^2\le\ell/10$. Thus the altered residual stays in the central fifth on every positive leg. Every negative leg is outside the band. The forcing in the difference equation is nonnegative and at least $k\ell^2$ on the positive legs. In every full unit of elapsed time the positive legs occupy at least $1/2-s$ time. Integration gives
$$
 k\ell^2\le D(t)\le C\ell^2\qquad(t\ge1).
$$
This holds as long as the alternation continues. In particular the second flow is faster at all late times.

## Make the delay visible at the query grid

Let $V(s)$ be the volume advanced by the linear system in one period of two commands. It is continuous and $V(s)=2s+O(s^2)$. The interval $[1/V(2\tau),1/V(\tau)]$ contains an integer $J$ for small enough $\tau$. By the intermediate value theorem choose $s\in[\tau,2\tau]$ with $JV(s)=1$. Use $8J$ periods. The elapsed horizon is at most eight since $z_0\ge0$ and hence $V(s)\ge2s$.

In the last $4J$ periods, an output endpoint at time $t$ has its baseline entry point at $b_0(t)=t-2Js$. This lies on the command grid. The interval $[b_0(t),t]$ has length at least $1/v_+$, and starts after time one since $v_+=1+c/2<1.5$. On that interval the alternate speed exceeds the baseline by at least $k\ell^2$. The excess volume is at least $k\ell^2$ and the speed is bounded above. Consequently
$$
 b_1(t)-b_0(t)\ge k\ell^2.
$$
For any of these late output commands the baseline reads exactly one earlier tracer token. The alternate entry interval ends at least $k\ell^2$ later than the end of that token, and has length at least $s v_-/v_+$. The part beyond the baseline token has length at least the smaller of those two bounds. Since every speed is at least $v_-=1-c/2$, the alternate observation has total weight at least $k\min(1,\ell^2/s)$ on **other** tokens. The entire alternate window intersects at most $\lceil v_+/v_-\rceil+1$ tokens. The Euclidean norm of the difference between these two rows of the tracer matrices is therefore at least a constant times $\min(1,\ell^2/s)$.

Under independent signs the expected squared output difference is the squared row norm. At least half the rows satisfy this bound. The two data-generating systems thus differ in the second loss by at least $k\min(1,\rho^2/\tau)$. The first loss dominates the second. The indistinguishable calibration data force any predictor, including one that uses nonlinear functions of the tracer, to incur at least half the distance on one system by the triangle inequality. This completes the argument.

## Interpretation

For this protocol, a growing time horizon alone need not break extrapolation. Faster independent switches can. With exact calibration and a sufficiently fast test grid, vanishing error requires $N^2\tau\to\infty$. Under bounded flux error one also needs $\epsilon=o(\tau^{3/2})$. The construction does not apply to a learner allowed arbitrary new calibration commands, variable probe durations, continuous state measurements or known finite-dimensional law parameters. In particular the eight-trajectory least-squares fit in the [pilot](volume_replication.md) has a substantially stronger prior.
