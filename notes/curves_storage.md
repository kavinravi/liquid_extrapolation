# Total storage over the life of a forecast

16 December 2026 UTC. Proposed corollary of the [memory schedule argument](curves_schedule.md). We distinguish peak working bits from the sum of working bits across time, a proxy for occupying or moving memory on every step. Both are properties of deterministic schedules, before looking at the input stream.

## A minimum-area problem

Use the indexed read model of the schedule result. For $m$ test commands and $q$ rereads write $h=m-q$, $h/m\to T>0$. Let the normalized learning precision tend to $a$ and choose a fixed target explained power $P$ strictly between zero and $\Phi(a)$. Let $C_m(P)$ be the smallest sum $\sum_{t=1}^m B_t$ over nonnegative integer schedules whose minimax expected loss is at most $1-P$. Set
$$
 J_T(P,a)=\inf_c\left\{\int_0^T c(s)\,ds:
 \Pr(W_1<a,\ W_s<c(s)\ \forall s\in[0,T])\ge P\right\}.
$$
Take continuous functions with $c(0)>0$ and permit negative values elsewhere. Write $W$ for standard Brownian motion. Then the proposed asymptotic expansion is
$$
 \boxed{C_m(P)=\frac{\lambda}{\log2}\,h^2+
 \frac{2\nu}{\log2}\,m^{3/2} J_T(P,a)+o(m^{3/2}).}                 \tag{1}
$$
The first term uses the **actual number** of unrecoverable inputs $h$, even if $h/m$ converges very slowly. The second term uses the limiting fraction. For affine models the same formula holds at $q=0$ for the minimum sum of $\log_2 r_t$, including the initial dimension. In that version it is a statement about log dimension. Large real matrices have their own implementation costs.

For a known equation $J_T(P,+\infty)=T^{3/2} J_1(P,+\infty)$ by scaling. One cheap feasible schedule sets its normalized margin to the constant $\sqrt T\,\Phi^{-1}((1+P)/2)$ by reflection. In the absence of rereads the leading sum for a fixed number of bits at every time is $2\lambda m^2/\log 2$ by the [peak result](curves_reads.md). **Allowing memory to shrink halves this leading cost.** For general $T$ the allowed rereads further reduce the leading sum by a factor $T^2$ relative to the varying schedule without rereads. The price of storing the original inputs elsewhere is excluded.

## Continuity and upper bound

The infimum is finite from above by large positive constant curves. A necessary pointwise bound is $c(s)\ge\sqrt s\,\Phi^{-1}(P)$ at every $s>0$, giving finiteness from below. Moreover $u\mapsto J_T(e^u,a)$ is convex on $u<\log\Phi(a)$. Indeed for finitely many sample times the probability of remaining below the given boundary and ending below $a$ is log concave in the vector of boundary heights. The normal density of the independent increments multiplied by the indicator of the linear constraints is jointly log concave. Integrate out the increments by [Prékopa's theorem, as stated in Saumard and Wellner, Theorem 3.3](https://arxiv.org/pdf/1404.5886#page=13). Using distinct positive times avoids singular covariance, even if the endpoint is constrained twice. Pass to a growing dense list using path continuity and the no-contact fact from the [schedule result](curves_schedule.md#growth-along-all-suffixes). Interpolating two nearly minimizing functions and taking their costs arbitrarily close to the infima proves convexity. A finite convex function is continuous in the interior, so $J_T$ is continuous in $P$ here.

Take a continuous competitor for explained power $P'>P$ and extend it constantly beyond $T$ if needed. Use zero bits up to $q$. Round up the [prescribed schedule](curves_schedule.md#result-for-a-prescribed-schedule) for all remaining times. The storage is nonnegative for all large $m$ because $c(0)>0$. The excess coverage makes the finite design feasible eventually. Sum the linear term, a Riemann sum and $O(m)$ rounding error. Rounding dimensions to powers of two in the affine argument has the same effect. Let the cost approach its infimum and then let $P'$ decrease to $P$. This proves the upper bound including the second term.

## Why arbitrary deterministic schedules cannot save more

Take any sequence meeting the target and with cost bounded above by the leading term plus $O(m^{3/2})$, using the upper bound. For $t>q$ write
$$
 d_{m,t}=\frac{b_t-\lambda(m-t)}{\nu\sqrt m}.
$$
On $t\ge q+\lceil 5\log_2m\rceil$ these values must be bounded **below** uniformly for all large $m$. Otherwise select a subsequence and a single time with $d_{m,t}\to-\infty$. Since $b_t\ge0$, its suffix length $j=m-t$ must exceed $\sqrt m$ eventually. Apply the single-cut proof with the known sine law only. Two unread pulses in different runs are available with high probability, and smoothing on $j$ steps applies since $j\to\infty$. The power in modes of radius at most $\exp(b_t+m^{1/4})$ tends to zero by the one-time growth limit, even if $j/m\to0$. The high band has negligible correlation because the extra margin $m^{1/4}$ in log radius absorbs the polynomial losses in $m$ and $j$. Thus even the revealed sine law cannot attain the target, a contradiction. For the affine version the rank argument gives the same conclusion. Omitting the initial $O(\log m)$ times after $q$ costs at most $O(\sqrt m\log m)$ in lost **negative** contributions to the normalized sum before averaging.

Pass to a subsequence attaining the lower limit of $m^{-1}\sum_{t>q}d_{m,t}$. Call this limit $D$. Nonnegative storage earlier can be dropped to prove a lower bound. Let $K$ bound the negative parts except at the omitted times. For small $\delta>0$ partition $[\delta,T-\delta]$ into finitely many intervals of lengths at most $\delta$ and positive. In each interval, among mesh times $s=(m-t)/m$ choose an index of smallest $d_{m,t}$. Use disjoint intervals, assigning a shared endpoint once. The minimum is bounded above for fixed partition by the integral bound and the common lower bound on the rest. By another subsequence each minimizing time and its height converge to $s_i,d_i$. Then
$$
 \sum_i |I_i|d_i \le D+2K\delta,\qquad
 \Pr(W_1<a,\ W_{s_i}\le d_i\ \forall i)\ge P.
$$
The second inequality follows from [the finite cuts result](curves_schedule.md#a-lower-bound-at-several-cuts-simultaneously), including coincident limit times. This is where a collection of independent single-cut inequalities would lose information.

Choose deterministic $\eta_\delta\downarrow0$ slowly enough that the modulus of continuity over distances $\delta$ exceeds $\eta_\delta$ with probability $o(1)$. The step boundary $d_i+\eta_\delta$ therefore covers the interior together with the endpoint constraint with probability at least $P-o(1)$. Cover the omitted two end intervals with height $\delta^{-1/2}$. The added cost is $2\sqrt\delta$ and the probability loss is $o(1)$ since the Brownian supremum is finite almost surely. For each finite partition majorize this step function by a continuous one, using the larger height at each jump and arbitrarily short linear ramps on the lower side. The added area can be below $\delta$. Its initial value is positive. The no-contact property justifies the strict version of the probability. This proves $J_T(P-o(1),a)\le D+o(1)$. Continuity gives $J_T(P,a)\le D$ and summing the linear term proves (1).

## Interpretation

Minimizing area of a Brownian band is an existing statistical problem, for example [Kendall, Marin and Robert](https://www.ceremade.dauphine.fr/~xian/kmr04.rev.pdf) study two-sided bands. This version has one upper barrier and an additional endpoint restriction from calibration. The reduction concerns random terminal predictions from a stream. [Kawan, Matveev and Pogromsky](https://arxiv.org/abs/2005.02112) study a different cost, the channel rate for remote state estimation under dynamical evolution. There is no claim here that the minimum-area problem is new or that a minimizer in this chosen continuous class exists.
