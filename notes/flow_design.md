# Choosing durations for states and velocities

15 December 2026 UTC. This note uses the deterministic [transfer theorem](flow_transfer.md). The objective is to protect every prediction in an unseen interval $[0,1]$ when we train only at times in $[1,2]$. We also ask how well the underlying velocity can be recovered. All errors are squared, all trajectories have fully observed state and the regularity bound is fixed. The estimator and its finite-data noise are separate issues.

## Three sharp constraints

Take the exact flow class of [formulas (2) and (8)](flow_transfer.md#result-for-one-query), with time smoothness $s>1$ and including the torus examples. For one observed unit-time group and at most $m\ge1$ additional training times with weights summing to one, define the two worst-case errors
$$
 R=\sup_{E\le\epsilon}\sup_{0\le t\le1}d(t)^2,\qquad
 V=\sup_{E\le\epsilon}\|f-g\|_H^2,\qquad 0<\epsilon\le1 .
$$
The suprema can occur on different systems. Then every design satisfies
$$
 \boxed{\displaystyle
 R\gtrsim\epsilon^{sm/(sm+1)},\qquad
 V\gtrsim\epsilon^{(s-1)/s},\qquad
 R\,V^{1/[m(s-1)]}\gtrsim\epsilon .}\tag{1}
$$
Constants can be independent of $m$. These orders give the full trade-off. In particular, for each
$$
 \epsilon^{(s-1)/s}\ \le v\ \le \epsilon^{m(s-1)/(sm+1)}
$$
there is a design with
$$
 \boxed{\displaystyle V\asymp v,\qquad R\asymp\epsilon\, v^{-1/[m(s-1)]}.}\tag{2}
$$
The design is allowed to depend on the accuracy target. Above the indicated range the first bound in (1) already limits improvements to $R$. A velocity budget below the range is infeasible up to constants.

For instance take two derivatives and two extra durations. The smallest possible worst-case state error has order $\epsilon^{4/5}$, with velocity error of order $\epsilon^{2/5}$. The best velocity order is $\epsilon^{1/2}$. At that velocity accuracy the best simultaneous state order is $\epsilon^{3/4}$. With one extra duration the two endpoint pairs are $(\epsilon^{2/3},\epsilon^{1/3})$ and $(\epsilon^{1/2},\epsilon^{1/2})$. An increasingly precise estimate of velocity can therefore come at the cost of worse interpolation and extrapolation in time. Here every additional duration may be **longer** than the longest query.

## Proof of necessity

Write $D_j=\sum_l w_l\sin^2(\pi jz_l)$ for the additional durations $z_l$ and weights $w_l$. Set
$$
 a_j=\min(j^{-2s},\epsilon/D_j),\quad
 A=\sup_{j\ge1}a_j,\quad B=\sup_{j\ge1} j^2 a_j .
$$
Here $\epsilon/0=\infty$. By the transfer theorem, $R\asymp A$ and $V\asymp B$. Indeed choose $t=1/(2j)$ for each wave and note $a_1\ge\epsilon$. Constants are independent of the design. The use of all $t$ in an interval matters here. At a single test time the factor $\sin^2(\pi jt)$ can suppress particular waves.

For every real $K\ge1$ there exists an integer $1\le j\le K$ with $D_j\le4\pi^2 K^{-2/m}$. Divide the unit cube into $H^m$ equal cubes with $H=\lfloor K^{1/m}\rfloor$. Among the multiples $0,\ldots,H^m$ of the vector of times modulo one, two share a cube. Use their difference and $H\ge K^{1/m}/2$. This argument permits arbitrary positive weights and fewer than $m$ times by repetition.

Use $K=\epsilon^{-m/(2(sm+1))}$ to obtain the first bound in (1). For the second, take $j=\lfloor\epsilon^{-1/(2s)}\rfloor$ and use $D_j\le1$.

For the product bound set $K=(2B)^{-1/(2s-2)}$. If $K<1$, $A\ge\epsilon$ suffices. Otherwise take the simultaneous approximant with $1\le j\le K$. Since $j^{2-2s}\ge2B$, the minimum defining $a_j$ cannot be $j^{-2s}$. Consequently
$$
 A\ge a_j=\epsilon/D_j\ge\epsilon K^{2/m}/(4\pi^2).
$$
This is the third inequality. It uses the same nearly invisible mode for the two objectives.

## Proof of attainability

Put $K=v^{-1/(2s-2)}$. Its range is
$$
 \epsilon^{-m/(2(sm+1))}\le K\le\epsilon^{-1/(2s)} .
$$
It suffices to find $m$ additional durations in $[1,2]$ such that for all integers $1\le j\le K$,
$$
 D_j\gtrsim \max(K^{-2/m},j^2/K^2).\tag{3}
$$
Indeed for $j\le K$ this gives $a_j\lesssim\epsilon K^{2/m}$ and $j^2a_j\lesssim\epsilon K^2\le K^{2-2s}$. For $j>K$ use $j^{-2s}\le K^{-2s}\le\epsilon K^{2/m}$ and $j^{2-2s}\le K^{2-2s}$. The product bound then makes both orders sharp.

For $m=1$ use $z_1=1+1/(2K)$. For $m>1$ put half the weight at this same duration. It supplies the $j^2/K^2$ term by $\sin(\pi x)\ge 2x$ on $[0,1/2]$. It supplies both terms when $j\ge K^{1-1/m}$. For smaller $j$ put the remaining half in equal weights on $r=m-1$ independent uniform times in $[1,2]$. For any fixed integer $j\ge1$ the centered fractional parts of their products with $j$ are independent uniform variables $U_l$ on $[-1/2,1/2]$. If the remaining contribution to $D_j$ is below $\delta$, then $\sum U_l^2<r\delta/2$. Its probability is at most $(\sqrt{\pi e\delta})^r$. To see this integrate $\exp(-\sum U_l^2/\delta)$ over all of $\mathbb R^r$ and multiply by $e^{r/2}$. With $\delta=K^{-2/m}/(4\pi e)$, a union bound over fewer than $K^{1-1/m}$ frequencies gives failure probability at most $2^{-r}$. This proves existence with universal constants. To use the design one can draw the times once, check (3) on this finite band and retain the same schedule thereafter.

## A deterministic choice with equal group sizes

For fixed $m$ choose the integer $q=\lceil(2K)^{1/m}\rceil$ and durations
$$
 \boxed{\displaystyle 1+q^{-1},\quad1+q^{-2},\quad\ldots,\quad1+q^{-m}.}\tag{4}
$$
Give each extra duration weight $1/m$. For $1\le j<q^m$ take the highest $a$ such that $q^a$ divides $j$. At the $(a+1)$-st extra duration, $j z_{a+1}$ is at distance at least $1/q$ from an integer. Thus $D_j\ge4/(m q^2)$. For $j\le K$ the last duration also gives $D_j\ge 4j^2/(m q^{2m})$. This proves (3) with constants depending on $m$. At $j=q^m$ **all** observations are exactly blind. Smoothness bounds the resulting worst-case error. A rational schedule can be optimal in order at the target noise level while failing to identify the system in the zero-noise limit with those same durations held fixed.

The calculation also gives a testable finite formula for this construction, with constants independent of $q,\epsilon$ at fixed $m$:
$$
 R\asymp\max\{\min(1,\epsilon q^2),q^{-2ms}\},\quad
 V\asymp\max\{\sup_{1\le j<q^m}j^2 a_j,\ q^{-2m(s-1)}\}.
$$
For the first lower bound take $j=1$ and $j=q^m$. For the upper bound apply the divisibility argument. When $\epsilon q^2\le1$ the velocity expression admits the simple upper bound $C_m\max(\epsilon q^{2m},q^{-2m(s-1)})$. For $j\le q^m/2$ use the final duration. Above that threshold use smoothness alone. For large prescribed $q$ this upper bound can be loose, so the spectral expression is preferable.

## How many different durations are needed?

From the first bound in (1), $R\le C\epsilon$ for a fixed $C$ requires $m\gtrsim \log(1/\epsilon)$ at fixed $s$. Conversely $m$ of that order suffices, by (2) with its constants independent of $m$. At the same time one can attain the optimal velocity order. This is a bound on the number of distinct additional durations, separate from the sample count per duration.

The same state-design argument works for the [log-periodic filter](duration_spectrum.md) by using the fractional part of each additional duration as a log spacing. The denominator changes by factors from one to four, and the query phases are dense. Its velocity interpretation would require taking a derivative of the measurement map in the appropriate coordinate. We reserve the vector-field conclusion above for fully observed flows.
