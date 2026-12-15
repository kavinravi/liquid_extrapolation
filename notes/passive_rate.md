# What random training at a single cadence can identify

14 December 2026 UTC. This analysis is motivated by the [interval experiment](exposure_pilot.md). It gives a different rate from [designed probes](graded_pulses.md). It concerns the information in ideal random training data and does not assume a network can reach that rate.

## Two observations, two rates

Let $\dot z=g(u-z)$ with $z(0)=0$, $g(0)=0$, $0<a\le g'\le L$, $a<L$ and $\operatorname{Lip}(g')\le B$ on $[-2,2]$, with $B>0$. Fix $0<c<1$ and $h>0$. The gain is known. Each of $N$ independent records starts at rest and consists of $k$ independent uniform drives on $[-1,1]$ held for duration $h$. Here $k\ge2$ is fixed, for example 24. Observe the drives and the interval means of $cz$, with arbitrary additive errors bounded by $\epsilon$. Neither the terminal state nor the field is observed.

After training, predict from rest on any fixed schedule with $|u|\le1/2$, independent of the training draws, durations at least $0<\tau\le1$ and unrestricted length. Consider either the test interval means of $cz$, or the [unit-volume tracer](volume.md) with speed $1+cz$, initially empty, fed independent fair signs on that same schedule. No test responses are available. Use the square root of expected token mean squared error over the calibration draws, randomization and any tracer signs. Take the worst plant, schedule, length and bounded training errors. The error strategy may use the observed inputs. The test schedule is fixed before seeing the realized training inputs.

For large enough $N$ and small enough $\epsilon$, define
$$
 D=N^{-2}+\min(\epsilon^{2/3},\epsilon/\tau).
$$
The minimax orders are
$$
 \boxed{\ \text{interval means}\ \asymp D,\qquad
         \text{tracer flux}\ \asymp \min(1,D/\tau).\ }
$$
Constants may depend on $a,L,B,c,h,k$. The same orders hold with an expectation over training draws and randomization outside the conditional RMS. The result is uniform over fixed schedules. A supremum taken **inside** the expectation over random training data is a different problem.

At fixed test cadence and zero measurement error, the random design gives order $N^{-2}$ for both sensors. The tracer experiment with a [designed record](single_record.md) achieves $N^{-3}$ at the same order of command budget, even when the gain is unknown. The distinction here is where information is collected. Arbitrary new switches can expose the missing information. We use the inner half of the training drive range at test to cover every residual. The empirical neural benchmark also tests the full range, which is outside this guarantee.

## Upper bound

Write $\phi_t$ for the residual flow and $F,q$ for the mean residual over $h$ and displacement by $h$ as in [the identification equations](two_pulse.md). Use subscripts 1 for the true law and 2 for any fitted law from the class agreeing with the training data to within $\epsilon+N^{-4}$. One measurable construction is to take the first such law in a fixed countable dense subset in the $C^1$ norm. Such a subset exists by separability and the finite set of observations depends continuously on the field. Set $e=2\epsilon+N^{-4}$. Factors of $1/c$ are absorbed into constants. We prove bounds uniform over this choice.

For a first drive $u$ and second drive $v$, the two exact means divided by $c$ are
$$
 u-F_j(u),\quad v-F_j(v-q_j(u)).
$$
Use the first half of the records to bound $P=F_2-F_1$ and the second half to bound $Q=q_2-q_1$. In particular $|P(u)|\le e/c$ at every first-half input. The derivatives of both response functions are uniformly Lipschitz, with $F_j'$ bounded below by a positive constant. Write $\|X\|_2$ for the RMS over the training draws. All bounds below are pointwise at each deterministic residual with constants independent of that residual.

### Local interpolation from random inputs

For $1/N\le\delta\le1/16$, use a deterministic uniform mesh on $[-1,1]$ with spacing between $\delta/2$ and $\delta$, and its continuous, piecewise linear hat functions. For each mesh point find three sampled inputs with pairwise spacing at least $\delta$ at the smallest available radius. Include the hat support in this radius $d$. The ratio $d/\delta$ has bounded moments of every fixed order, uniformly in the mesh point, up to an exponentially unlikely failure. Indeed, on a side with room at least one, use three intervals of length $R\delta$ separated by gaps of length $R\delta$, starting at the mesh point. For $R\ge1$ and $5R\delta\le1$ the probability any interval is empty is at most $3\exp(-c_0NR\delta)$. Use also the largest such real $R$. On failure at that scale take no interpolant for this hat. The failure probability is exponentially small in $N$.

Interpolate $P$ at those three points by a quadratic and combine the polynomials with the hats. Denote the continuous function by $J_\delta$. A missing polynomial is set to zero. At a point $r$ at most two hats contribute. The three Lagrange weights there are bounded by $C(d/\delta)^2$ and their derivatives by $Cd/\delta^2$. The hat derivatives are bounded by $2/\delta$. Thus
$$
 \|J_\delta(r)\|_2\le Ce,\qquad
 \|J_\delta'(r)\|_2\le Ce/\delta .
$$
Either one-sided derivative may be used at a knot.

We also have
$$
 \|(P-J_\delta)(r)\|_2+
 \|g_1(r)(P-J_\delta)'(r)\|_2\le C\delta^2. \tag{1}
$$
To see this, if $|r|\le4d$, use the linear Taylor polynomial for each $F_j$ at $r$. The value error at the three samples is $O(d^2)$ and $|g_1(r)|\le4Ld$. Otherwise use a quadratic with value error $O(d^3/|r|)$ and matching value and derivative at $r$. Such a polynomial follows by expanding $h g_j F_j'=q_j$ as in the [graded interpolation proof](graded_pulses.md#interpolate-the-two-curves), since $g_j'$ and $q_j'$ are Lipschitz and $|g_j(r)|\ge a|r|$. The relevant sample distances are at most $2d$. Both polynomials are reproduced exactly by the interpolator. Applying the weight and derivative bounds to their errors, including the derivative of the hat, gives at most $C(1+d/\delta)^5\delta^2$ in (1) for each contributing hat before taking the RMS. Missing-polynomial cases are bounded by $C/\delta$ times an exponentially small root probability. This argument is deterministic given the first-half locations. Its envelope does not depend on how the fitted law uses either half of the sample.

### Get the missing displacement

In the second half retain pairs for which $u$ and $v$ have the same sign. Each first input has retention probability $1/2$, independently across records. Both $v-q_j(u)$ are in $[-1,1]$. Since $F_2$ has a positive lower slope, the second response gives
$$
 |Q(u)|\le C\big(e+|P(v-q_1(u))|\big).
$$
Find two retained first inputs separated by $1/N$ or more near any specified $r$, using the preceding interval argument with $\delta=1/N$. Select by their locations and the retention bits only. The random evaluation points $v-q_1(u)$ depend on the second half and the fixed true law. Conditional on that half, the first-half envelope just proved gives the same RMS bound $C(e+N^{-2})$ for the right side. Linearly interpolate $Q$ at those two nodes, allowing extrapolation near an edge. A Lipschitz derivative gives error at most $C d^2$ and the weights are bounded by $C(1+Nd)$ for the local radius $d$. Its rescaled moments are bounded. Handle the exponentially unlikely failure with the uniform bound on $Q$. We get
$$
 \|Q(r)\|_2\le C(e+N^{-2}). \tag{2}
$$

### Use time integration to avoid differentiating the noise

On a fixed test drive the true residual $r(t)=u(t)-z_1(t)$ is deterministic. The exact field discrepancy is
$$
 f(r)=g_2(r)-g_1(r)
     =\frac{Q(r)/h-g_1(r)P'(r)}{F_2'(r)} .
$$
Taking $\delta=\max(N^{-1},e^{1/3})$ in (1) gives $\|f(r)\|_2\le C(N^{-2}+e^{2/3})$. The state difference $Z=z_2-z_1$ satisfies
$$
 \dot Z=-\alpha(t)Z+f(r(t)),\qquad a\le\alpha(t)\le L
$$
by the secant slope of $g_2$. The solution kernel $K(t,s)=\exp(-\int_s^t\alpha(v)\,dv)$ is at most $e^{-a(t-s)}$. Integration gives the same order for $\|Z(t)\|_2$ for all times.

For a second bound set $\delta=1/N$ and use (1)–(2) to split
$$
 f(r(s))=R(s)+\frac{1}{F_2'(r(s))}\frac{d}{ds}J_{1/N}(r(s)),
 \qquad \|R(s)\|_2\le C(N^{-2}+e)
$$
on each held interval. Here $\dot r=-g_1(r)$. At stationary zero residual the derivative contribution is zero. Between switches $K(t,s)/F_2'(r(s))$ is absolutely continuous with magnitude and a.e. derivative bounded by $C e^{-a(t-s)}$. Integrate by parts separately on each command. Interior integrals have RMS at most $Ce$ in total, by Minkowski's inequality and the pointwise bound on $J$. Sum the two endpoint contributions of each command, including the unfinished interval. Their RMS sum is at most $Ce(1+1/(1-e^{-a\tau}))\le C'e/\tau$. Both one-sided residuals at a switch are deterministic. Combining the two bounds gives $\|Z(t)\|_2\le CD$ uniformly in time, since the tolerance $N^{-4}$ contributes at most $O(N^{-8/3})$ through the first bound.

Averaging over a test command preserves this estimate. For the tracer use the [one-volume argument](two_pulse.md#why-the-accuracy-bound-does-not-grow-with-elapsed-time) in integral form. The difference on the true material input interval is bounded by the integral of $c|Z|$ there. Each endpoint adjustment is bounded by the integral of $c|Z|$ from the true entry time to the corresponding output time. The former interval has length at most a constant times the command duration and the latter lengths are uniformly bounded. These comparison intervals are deterministic. Applying Minkowski and dividing by the command duration gives $CD/\tau$ in RMS per token, even for any fixed bounded payload. Combine with bounded flux and average the squared estimates.

## Lower bound

### Unseen slow motion

Let $\lambda=(a+L)/2$ and $w=\gamma/N$ for a sufficiently small fixed $\gamma>0$. Compare $g_0(r)=\lambda r$ with
$$
 g_1(r)=\lambda r+\beta w^2 b(r/w),
$$
where $b$ is smooth, nonnegative, supported in $(1,2)$ and positive near $3/2$. A fixed small $\beta>0$ keeps both fields in the class. Conditional on any previous baseline commands, the next starting residual has density at most $1/2$. A held baseline command can encounter the perturbation only if its starting residual lies in $[w,2we^{\lambda h}]$. A union bound over the $kN$ commands gives probability at least $1/2$ of missing the band entirely. On this event induction gives identical training data. No measurement noise is needed.

Hold the test drive at $3w/2$ throughout. Initially the altered residual remains in a region with $b$ bounded below for a fixed positive time, by the uniform slope bound. The resulting actuator lead is nonnegative at every time by comparison and is at least $c_1w^2$ throughout $[1,6]$, by integrating the forcing against the baseline exponential. The single command of duration two suffices for the mean sensor. It also proves the tracer bound for $\tau$ bounded below, since both fronts have passed by time two.

For small $\tau$ use durations $s=\tau$ and $\lceil 5/s\rceil$ commands, with fresh tracer signs. Consider output endpoints $t\in[4,5]$. Write $C_j$ for cumulative volume and $b_0(t)$ for the baseline entry time of exiting material. The baseline speed increases, so the entry interval of this output has length at least $s$. Let $u=s\lfloor b_0(t)/s\rfloor$, a grid boundary. For either boundary $x=u,u+s$, the total row weight before division by duration on input tokens starting at or after $x$ is
$$
 \min\big\{C_j(t)-C_j(t-s),\ [C_j(t)-1-C_j(x)]_+\big\}.
$$
For small enough $s$, $t-x$ is bounded below by a positive constant, and $x\ge1$. Thus the second argument **before clipping** increases by at least $\eta=c_2w^2$ from baseline to altered, for both boundaries. The first argument cannot decrease and is at least $s$.

If $u+s-b_0(t)\ge\min(s,\eta)/(2v_+)$, where $v_+=1+c/2$, the baseline weight at $u$ is below the whole row mass by at least that distance times the minimum speed. Indeed $b_0(t-s)\le b_0(t)-s$. Hence the weight at $u$ increases by at least a constant times $\min(s,\eta)$. Otherwise use $u+s$, where the baseline weight is zero and the unclipped volume deficit is at most $\eta/2$. The new weight is at least $\min(s,\eta/2)$. Each row intersects a bounded number of input tokens by the speed bounds. Cauchy–Schwarz and division by $s$ give Euclidean row separation at least $c_3\min(1,w^2/s)$. A fixed fraction of the rows have this property. Independent signs give the squared row norm as expected squared separation.

### Measurement precision

Use the [reciprocal-field band and off-center drive](graded_pulses.md#lower-bound) of width proportional to $\epsilon^{1/3}$. Extend the linear background over $[-2,2]$. During training each held interval contributes $O(\epsilon)$ common-start state discrepancy, with arbitrarily small constant by reducing the width. Contraction at fixed cadence bounds it throughout each record. Exact baseline means are admissible for either law. The alternating test in that proof produces a state lead at least a constant times $\min(\epsilon^{2/3},\epsilon/\tau)$ on every late interval for small $\tau$. Its aligned material windows give the additional $1/\tau$ factor up to saturation for the tracer. For the remaining $\tau$ use the duration-two test in that proof.

In each pair fix the same test schedule for both plants and couple training draws and private randomness. On indistinguishable training data the two predicted outputs agree, and the triangle inequality forces at least half the output separation in average loss across the two plants. The indistinguishability probability is bounded below by a constant. Use the larger of the sampling and noise bounds, which is equivalent up to constants to their sum with the stated clipping. This proves the lower estimates.


## Removing knowledge of the gain with a third command

For $k\ge3$ the same rates hold if $c$ is unknown in a fixed compact interval $[c_-,c_+]\subset(0,1)$. The point is to identify the gain to $O(N^{-2}+\epsilon)$ in RMS, **without differentiating an estimated response at the origin**. The lower bound still holds by fixing one gain.

Use two feasible pairs $(g_j,c_j)$ with the same conventions as in the upper bound. Write
$$
 m_j(r)=c_j(r-F_j(r)),\quad P_m=m_2-m_1,\quad
 \Delta=c_2-c_1,\quad \gamma=\Delta/(c_2 F_2'(0)),\qquad \eta=N^{-2}+e .
$$
The observation on a drive $v$ from state $z_j$ is $c_jz_j+m_j(v-z_j)$. The first half of the records gives a location-only envelope for $|P_m(r)|$ with RMS $O(\eta)$ by the same interpolation argument. Here and below constants are uniform in the pair of feasible parameters.

Fix a small constant $t>0$ to be chosen. Reserve one quarter of the records to interpolate $Q=q_2-q_1$ near zero and the remaining quarter for one independent triple. When all drives and both preceding states have magnitude at most $C_0 t$ for a fixed numerical $C_0$, the mean value theorem on a measured command gives
$$
 \left|\Delta z_1+c_2 F_2'(\xi)(z_2-z_1)\right|\le e+|P_m(v-z_1)|,\qquad |\xi|\le 2C_0 t .
$$
In this display $\Delta z_1$ means the product of the gain difference with the true state. Divide by the uniformly positive derivative factor and use its Lipschitz bound. Therefore
$$
 |z_2-z_1+\gamma z_1|\le C|\Delta|t^2+C(e+|P_m(v-z_1)|). \tag{3}
$$
The coefficient of $|\Delta|t^2$ can be chosen independently of $t$.

In the reserved interpolation quarter retain first drives in $[-6t,6t]$ followed by a second drive in $[-t,t]$. Apply (3) to their second measurements, where $z_j=q_j(u)$. At each specified $|r|\le3t$ take one retained drive on each side of $r$ and linearly interpolate $Q+\gamma q_1$. Use the nearest on each side. Within the interval the side distances have tails bounded by $\exp(-c_t N d)$ out to distance $3t$. The probability of a missing side is exponentially small in $N$ for fixed $t$. The interpolation weights here are nonnegative and sum to one. The Lipschitz derivative error is bounded by a constant times the squared larger distance, since $|\gamma|$ is uniformly bounded. Taking the location-only envelope from the first half gives
$$
 |Q(r)+\gamma q_1(r)|\le C|\Delta|t^2+R_r,\qquad \|R_r\|_2\le C_t\eta . \tag{4}
$$
Use the uniform bound on the exceptional event. The remainder envelope may be chosen from the first three quarters and the true plant alone. Only the coefficient $C_t$ in the stochastic remainder needs to depend on $t$.

In the last quarter take the first record with first drive $u\in[t,2t]$ and next two drives $v,w\in[-t,t]$. Again, failure to find such a triple has exponentially small probability. Condition on the selected inputs. Set $z_j=q_j(u)$ and $z'_j=z_j+q_j(v-z_j)$. The two instances of (4) at $u$ and $v-z_1$ are valid conditionally. With $b$ a secant slope of $q_2$ between $v-z_1$ and $v-z_2$ (use the derivative if equal),
$$
 z'_2-z'_1=(1-b)Q(u)+Q(v-z_1).
$$
Substituting (4) gives $z'_2-z'_1+\gamma z'_1=\gamma b z_1$ up to a remainder bounded by $C|\Delta|t^2$ plus terms of RMS $C_t\eta$. But (3) at the third measurement bounds the left hand side by the same type of remainder. Here $b\ge p=1-e^{-ah}>0$, $z_1\ge pt$, and $|\gamma|\ge c_0|\Delta|$ for a positive class constant. Choosing $t$ small enough absorbs the $C|\Delta|t^2$ term and yields $\|\Delta\|_2\le C_t\eta$ after including the exceptional event.

Finally $P=F_2-F_1=[\Delta(r-F_1)-P_m]/c_2$. Thus a location-only bound on $P_m$ and the single global error $|\Delta|$ suffice for (2). For interpolation over pairs, taking bracketing neighbors gives convex weights in the interior. To avoid amplification of $|\Delta|$ at an edge, one can instead use the preceding proof of the gain estimate in $L^4$. All location envelopes and distances there have moments of every fixed order, and all steps work in $L^4$ without alteration. Cauchy–Schwarz then controls the product of $|\Delta|$ and the random endpoint interpolation weights in RMS. In (1) and the time integration argument interpolate $P_m$ instead, treating the derivative of $\Delta(r-F_1)/c_2$ as a bounded multiple of $|\Delta|$ in the remainder. The output gain difference adds at most $|\Delta|$ to speed error. These terms are absorbed in $D$, completing the extension.
