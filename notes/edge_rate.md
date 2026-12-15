# What changes at the edge of the drive range?

14 December 2026 UTC. The [inner-range theorem](passive_rate.md) allows arbitrary test schedules with drives up to half the amplitude of the random training commands. That restriction matters. At full amplitude, a long negative hold followed by a large positive jump exposes states that no short record can visit. Even with arbitrarily long records such configurations are very rare. Here is a sharp rate for this version, including the cost of finite measurement precision.

## Setup and result

Keep the scalar plant $\dot z=g(u-z)$, $z(0)=0$, with $g(0)=0$, $0<a\le g'\le L$, $a<L$, and $\operatorname{Lip}(g')\le B$ on $[-2,2]$ for $B>0$. The unknown gain $c$ lies in a fixed compact subinterval of $(0,1)$. It may also be known. Train on $N$ records from rest, each of $k$ commands of duration $h>0$. There are $M=Nk$ independent drives. The response is each interval mean of $cz$ with arbitrary additive error at most $\epsilon$. No terminal states are given. Both $k$ and $N$ may vary, including $N=1$.

Use uniform random training drives on $[-1,1]$. More generally, let the law of a drive have a density bounded above and below by positive constant multiples of $(1-|u|)^{\nu-1}$ there, for a fixed $\nu>0$. Uniform corresponds to $\nu=1$. This exponent quantifies the availability of near-extreme commands. At test time predict from rest for any fixed sequence of drives in the **entire** interval $[-1,1]$ with arbitrary durations at least $0<\tau\le1$. No test measurements are available. Use the same two prediction targets and minimax RMS criterion as [before](passive_rate.md#two-observations-two-rates), including independent fair signs for tracer prediction.

Put $\alpha=ah$ and define
$$
 s=\sqrt{2\alpha\log M/\nu},\qquad
 W=\max\{ e^{-\alpha(k-1)},\,s e^{-s}\},\qquad
 D=W^3+\min\{\epsilon^{2/3},\epsilon/\tau\}.
$$
For sufficiently large $M$ and small $\epsilon$, the minimax errors are
$$
 \boxed{\quad\text{mean speed}\ \asymp D,\qquad
       \text{tracer flux}\ \asymp \min\{1,D/\tau\}.\quad}
$$
Constants may depend on the fixed plant and design bounds, including $h$, but are uniform in $k,N,\epsilon,\tau$. The upper bounds hold simultaneously for all test trajectories on a high-probability set of training inputs. These are statistical limits in real arithmetic. They give neither an efficient optimization method nor guarantees about a trained network.

- **Short records.** Even infinitely many length-$k$ records leave a positive worst-case error at fixed $k$. The gap in accessible initial residual is at least $e^{-ah(k-1)}$ for the slowest linear background.
- **Enough history.** Once $k$ exceeds about $(s-\log s)/\alpha$ by a fixed constant, it is the total number of commands that limits the rate. With noiseless training, speed error then decays like $s^3e^{-3s}$, slower than any negative power of $M$. The $\log s$ correction in the transition is necessary for a statement up to multiplicative constants.
- **Fast switching.** The extreme band costs $W^3$ in speed even at arbitrarily small test intervals. A trajectory cannot spend much time in it. Errors in the interior can accumulate differently. The tracer can amplify both by inverse test duration.

The probability calculation below is related to small deviations of a sum with geometrically decaying weights. [Aurzada](https://arxiv.org/abs/0711.2576) studies this probability problem. We give direct finite-product estimates and then connect them to learning a hidden controlled state from averages. The upper bound is for the whole class of nonlinear contracting fields. It uses overlapping information in the observations, including observations late in a single training record.

## Lower bound

### How close can a random reversal get?

Use $g_0(r)=ar$, let $\rho=e^{-\alpha}$ and index by the number $i$ of previous commands since reset. The gap to the lower state boundary is
$$
 1+z_i=\rho^i+(1-\rho)\sum_{j=0}^{i-1}\rho^j(1+u_{i-j}).
$$
For an initial residual greater than $2-w$ one needs $1+z_i<w$. Thus $w\le\rho^{k-1}$ is impossible to probe. For any small $w=e^{-x}$, consider the last $n=\lfloor(x-C_0)/\alpha\rfloor$ summands, with fixed $C_0$ large enough that each $1+u$ must be below one. Fewer than $n$ past commands make the event impossible by the first term. Set $v_j=(1-\rho)\rho^j(1+u_{i-j})$. Integrate the joint density over the simplex $\sum v_j<w$. This gives
$$
 \Pr(1+z_i<w)
 \le \frac{C^n\Gamma(\nu)^n w^{\nu n}
        \exp(\nu\alpha n(n-1)/2)}{\Gamma(1+\nu n)}.
$$
By Stirling's estimate its log is at most
$$
 -\nu x^2/(2\alpha)-(\nu/\alpha)x\log x+O(x).
$$
At $x=s-\log s+C_1$ the union probability over all $M$ positions is below one half for sufficiently large fixed $C_1$. This follows by inserting $\log M=\nu s^2/(2\alpha)$ and choosing $C_1$ to dominate the $O(s)$ error. Consequently for $w=c_0 W$ with a sufficiently small fixed $c_0$, with probability at least one half no training command starts in the band $(2-w,2]$. A held command cannot enter that band from below, because its residual moves toward zero.

### How much does a missed band cost?

Compare $g_0$ to
$$
 g_1(r)=ar+\beta(r-2+w)_+^2 .
$$
A fixed small $\beta>0$ satisfies all class bounds, including at the join. On the event just proved, every training path of the two systems is identical, by induction. Take a fixed test command $-1$ long enough that $1+z\le w/4$ and the unit pipe is filled, and then hold $+1$. Use time zero for this reversal. For at least $c_1 w$ time the new residual exceeds $2-w/2$ on both systems, since speed of the state is bounded. Their difference $Z=z_1-z_0$ obeys
$$
 \dot Z=-a Z+\beta(1-z_1-2+w)_+^2 .
$$
It is nonnegative and at least $c_T w^3$ throughout $[1,T]$ for any fixed $T>1$. A second command of duration two proves the speed lower bound. When its tracer sign equals the first sign, the same gap appears in the mean output flux up to sign. This also proves the tracer result for $\tau$ bounded away from zero.

For small $\tau$, divide the post-reversal hold into commands of duration $\tau$ with independent signs. Use a fixed horizon larger than $6+2/(1-c)$, rounded up to the grid. During its last two time units the baseline speed is increasing, and all material entry times lie after time one. In particular the two endpoint entry times of an output row differ by at least $\tau$. At the grid boundary just below the later entry time, or at the next grid boundary, the unclipped increase of the cumulative material displacement is at least $c'_T w^3$. The relevant material travel times are bounded below by a constant. For clarity, if the later baseline entry is $b$ and $u=\tau\lfloor b/\tau\rfloor$, compare the volume contributed by tokens starting at or after $u$. When $u+\tau-b\ge\min(\tau,c'_T w^3)/(2(1+c))$, there is at least a constant times $\min(\tau,w^3)$ of headroom before this volume fills the row. Otherwise compare at $u+\tau$, where the baseline contributes zero and the initial deficit is less than half the displacement gain. The full row volume is nondecreasing between systems and is at least $(1-c)\tau$. Each row involves a bounded number of input intervals. As in the [entry-window argument](passive_rate.md#unseen-slow-motion), the Euclidean row difference after division by duration is at least a constant times $\min(1,w^3/\tau)$. The fair signs convert its square into expected squared separation. A positive fraction of rows qualify.

Finally the [measurement precision construction](passive_rate.md#measurement-precision) works here unchanged. Its two fields differ in common-start state by at most a small constant times $\epsilon$ per training command at the fixed duration $h$, even when the starting residual is outside the inner range. Contraction bounds the propagated discrepancy by a geometric sum independently of record length. Exact baseline responses are admissible for either field. The tests for this construction already use drives in $[-1/2,1/2]$. Apply the triangle inequality on indistinguishable observations for each pair and take the larger lower bound. This gives the stated orders.


## Upper bound

### Compare two feasible explanations

As in the [inner proof](passive_rate.md#upper-bound), take the first model from a fixed countable dense subset of the class fitting the observations within $\epsilon+M^{-4}$. Its trajectories exist on the cube for all admissible inputs. This rule is measurable and an admissible model exists by continuity. Use subscripts 1 and 2 for the true and fitted pairs. All arguments below hold simultaneously for all fitted models meeting this tolerance.

Write $F_j(r)$ for the mean residual under a hold of length $h$ starting at residual $r$, and $q_j(r)$ for the state displacement. A command with drive $u$ from state $z$ gives the next state $z+q_j(u-z)$, and observation
$$
 c_j[u-F_j(u-z)]=c_jz+A_j(u-z),\qquad
 A_j(r)=c_j[r-F_j(r)].
$$
Use $P=F_2-F_1$, $Q=q_2-q_1$, $f=g_2-g_1$. The derivatives of the two response curves are uniformly Lipschitz, $F'_j\ge e^{-Lh}$ and $1-e^{-ah}\le q'_j\le 1-e^{-Lh}$ by the scalar variational equation. For every $r$,
$$
 h g_j F'_j=q_j,\qquad f F'_2=Q/h-g_1P'. \tag{1}
$$
These identities follow by differentiating the integrated residual along a trajectory, or by the [change of variables](two_pulse.md). They hold at zero by continuity.

Use a width $w\asymp W$ constructed below. Write $\eta=w^6$ and $E=\epsilon+\eta$. We may assume $w$ is small, since otherwise both losses are bounded by a constant multiple of the claimed rates. Also $M^{-4}\le\eta$ for large $M$.

### Recover approximate resets inside one record

We will need events whose conditional probabilities are uniform over the starting state of a block. A drive within $\eta$ of any specified point of $[-1,1]$ has probability at least $c_0\eta^{\max(1,\nu)}$, even at an endpoint. A fixed number of near-zero drives first brings the true state within a fixed small distance of rest. Indeed, when $|u|\le b$ for $J$ commands, final magnitude is at most $b+2e^{-ahJ}$. Take $b$ small and $J$ large, both constant.

One more drive can then bring the true state exactly to zero. This follows from the intermediate value theorem applied to $u\mapsto z+q_1(u-z)$, whose derivative is bounded below by $1-e^{-ah}$. Conditional on this history, a drive within $\eta$ of that value makes the new true state $O(\eta)$. Require another drive of magnitude at most $\eta$. Its measured response is $O(E)$, so the fitted mean has that same bound. Since $F_2(0)=0$, $F_2'$ is bounded below and the gain is bounded away from zero, the incoming fitted state has magnitude $O(E)$. Both states thus have magnitude $O(E)$ after this observation. We call the fixed number of commands used here $J_0$.

This construction only bounds the probability of a useful block. The estimator does not need to recognize its location or know the true plant. Starting the **remainder** of each such block at rest in either model changes any subsequent measurement by $O(E)$ because the state maps contract. We can therefore use these suffixes as approximate records from rest with tolerance $O(E)$.

### Calibrate in the middle of the range

Use a mesh of spacing at most $\eta$ in $[-1,1]$. For each mesh point $u$, require a block with the preceding reset and a three-command suffix within $\eta$ of $(u,0,0)$. By Lipschitz dependence each prescribed triple, and by interpolation every such triple on this interval, has measurement differences $O(E)$ between the two models. Thus $\|A_2-A_1\|_\infty=O(E)$ on $[-1,1]$. These triples also imply $|c_2-c_1|=O(E)$. Here are details to make the gain argument independent of a known reset state.

Let $t>0$ be a small fixed number, $\Delta=c_2-c_1$ and $\gamma=\Delta/(c_2F'_2(0))$. For any of the zero-drive observations in a triple with $|u|\le t$, if $z_j$ is the state just before the zero command then $|z_j|\le t$. The secant formula for the second model's response at zero and the bound on $A_2-A_1$ give
$$
 |z_2-z_1+\gamma z_1|\le C(E+|\Delta|t^2).
$$
Indeed $\Delta z_1+c_2 F'_2(\xi)(z_2-z_1)=O(E)$ for $|\xi|\le t$. The constant is uniform as $t$ decreases. For the second observation this proves the bound for $Q(u)+\gamma q_1(u)$ throughout $[-t,t]$. Now take $u=t$, $z_j=q_j(t)$ and $z'_j=z_j+q_j(-z_j)$. With $b_*$ a secant slope of $q_2$ between $-z_1$ and $-z_2$,
$$
 z'_2-z'_1=(1-b_*)Q(t)+Q(-z_1),\qquad
 z'_2-z'_1+\gamma z'_1=\gamma b_* z_1+O(E+|\Delta|t^2).
$$
The third observation bounds the left side by $O(E+|\Delta|t^2)$. Since $b_*\ge1-e^{-ah}$ and $z_1\ge t(1-e^{-ah})$, choosing $t$ small enough and then fixing it gives the claimed gain bound. The first and second observations now give
$$
 \sup_{[-1,1]}(|P|+|Q|)\le CE .
$$
For $Q$, the second measurement uses $F_j(-q_j(u))$ where both arguments lie in $[-1,1]$. We will use this central estimate to control the hidden state before probing larger residuals.


### Reach the tails

Let
$$
 m=\min\left\{k-J_0-2,\left\lfloor(s-\log s-C_2)/\alpha\right\rfloor\right\},
 \qquad w=e^{-\alpha m}.
$$
$C_2$ is a sufficiently large fixed constant. For bounded $m$ the trivial bound suffices. Otherwise $w$ is small and comparable to $W$ with constants independent of $k,M$. After the approximate reset, request $m$ nonpositive commands. Number them backwards with $j=0$ for the last. Require
$$
 0\le 1+u\le w e^{\alpha j}/m.
$$
Starting artificially from rest, both trajectories stay in $[-1,0]$, using residuals in $[-1,1]$. A common input contracts by at least the factor $\rho$ in the sense of a Lipschitz upper bound. Replacing the previous state by $-1$ makes the new state no greater than the current drive. Iterating gives $0\le1+z_j^*\le 2w$ for the two final states $z_1^*,z_2^*$. The central bound on $Q$ and summation of the contraction series also give $|z_2^*-z_1^*|\le CE$ with no factor of $m$.

For each positive mesh point $r\in[1,2-3w]$ require the next drive to lie within $\eta$ of $r+z_1^*\in[0,1-w]$ and its successor within $\eta$ of zero. This uses a different block for each point if necessary. The command with large residual gives $P(r)=O(E)$ by the gain and state estimates. After this command both states lie in a fixed interior subinterval of $[-1,1]$. Indeed they moved at least $(1-\rho)/2$ away from the initial lower edge if the initial state was near it, and remain a distance at least $e^{-Lh}/2$ below one since their initial residuals were at least $1/2$. We may replace the final near-zero drive by zero at cost $O(\eta)$. The observation then has arguments in the central range. The bound on $P$ there and the lower derivative bound for $F_2$ show that the two new states agree to $O(E)$. This yields $Q(r)=O(E)$. The corresponding argument at negative residuals uses nonnegative commands. It needs no odd symmetry of the law. Filling the mesh gaps by Lipschitz continuity proves
$$
 \sup_{I}(|P|+|Q|)\le CE,\qquad I=[-2+3w,2-3w]. \tag{2}
$$

### Why all these records are available

For each of the $O(1/\eta)$ targets, try disjoint blocks of length $J_0+m+2$ within each record. There are at least $M/[2(J_0+m+2)]$ such blocks. From any previous history, the conditional probability for the reset and remaining fixed number of drives is at least a fixed power of $w$ times a positive constant. The conditional probability of the $m$ near-endpoint inputs is at least
$$
 c_3^m\prod_{j=0}^{m-1}(we^{\alpha j}/m)^\nu
 =c_3^m m^{-\nu m}\exp[-\nu\alpha m(m+1)/2].
$$
For a central triple only the constant number of constraints applies. Thus a common lower probability $p$ satisfies
$$
 -\log p\le\nu\alpha m^2/2+\nu m\log m+C_4 m.
$$
The constants here do not depend on $C_2$. At the largest permitted $m$ the right side is at most $\log M-c_4s$ for sufficiently large $C_2$. The terms in $s\log s$ cancel and the choice of $C_2$ absorbs the remaining linear terms. Smaller $m$ only helps. Iterating the conditional bounds and taking a union bound makes the probability of even one missing target smaller than any inverse power of $M$. No independence of neighboring states or of different target events was assumed. This proves (2) on a common good event.

### Pass from observations to arbitrary schedules

On $I$ put $D_0=\sup_I|f|$. Since $f'$ has uniformly bounded Lipschitz constant, $\sup_I|f'|\le C\sqrt{D_0}$ by one-sided Taylor estimates over distances comparable to $\sqrt{D_0}$, shortened by a fixed factor if needed. Unless $D_0=0$, there is an interval of length at least $c_5\sqrt{D_0}$ where $f$ has constant sign and magnitude at least $D_0/2$. Integrate (1) on it. The lower bound on $F'_2$ gives at least $c_6D_0^{3/2}$ in absolute value. Integrating the $g_1P'$ term by parts and using (2) gives at most $CE$. Hence $D_0\le CE^{2/3}$, and one-sided Taylor extension gives
$$
 \sup_{[-2,2]\setminus I}|f|\le C(E^{2/3}+w^2).
$$

Along any true schedule let $r=u-z_1$ and denote the set of times when $r\notin I$ by $J$. Its measure in **every time interval of length one** is at most $Cw$. For example, $r>2-3w$ requires $z_1+1<3w$ and $\dot z_1\ge a$. The derivative of $\min(z_1+1,3w)$ is bounded below by $-3Lw$ elsewhere and the total change of that clipped state is at most $3w$. Integrate this bound and use its counterpart at the upper edge. This time estimate prevents arbitrarily fast switches from repeatedly extracting an entire edge discrepancy.

The state difference solves the equation with forcing $f(r)$ and decay between $a$ and $L$, as in the [inner bound](passive_rate.md#use-time-integration-to-avoid-differentiating-the-noise). Its exponentially weighted contribution on $J$ is at most $Cw(E^{2/3}+w^2)\le C(E+w^3)$ by the time estimate. Off $J$ the field bound gives $CE^{2/3}$. For the finer estimate use (1) in the form
$$
 f(r(t))=\frac{Q(r(t))}{hF_2'(r(t))}+
          \frac{1}{F_2'(r(t))}\frac{d}{dt}P(r(t))
$$
on every interval of constant command lying in $I$. The residual moves toward zero during each command, so the portion in $I$ is an interval, possibly empty. Integrate by parts with the exponential propagation kernel as before. All interior terms cost $CE$ in total by the uniform derivative bounds. At most two endpoints per command cost $CE/\tau$ in total after exponential weighting. This gives the smaller of $CE^{2/3}$ and $CE/\tau$ off $J$. If $\epsilon\le w^6$ use the former, which costs $O(w^4)$. Otherwise $E\le2\epsilon$. Adding the gain discrepancy proves the stated uniform bound on speed and hence its averages.

The [unit-volume estimate](two_pulse.md#why-the-accuracy-bound-does-not-grow-with-elapsed-time) transfers this to tracer flux with at most a factor $C/\tau$, clipped by boundedness. The bad event is negligible even in RMS. This proves the upper bounds.

## A finite check

[The recorded diagnostic](edge_check.md) fixes two fields before checking every starting residual of the 16 random training banks. The [code](../scripts/edge_check.py) uses a finite simplex volume bound with rational exponential brackets. A finite sample does not establish an asymptotic rate. It gives a directly inspectable instance of ambiguity on the existing neural benchmark.
