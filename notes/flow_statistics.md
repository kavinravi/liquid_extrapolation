# How many training durations are worth paying for?

Research draft, 15 December 2026 UTC. The [general flow bound](flow_transfer.md) starts from an achieved population error. This note gives a separate statistical result starting from $N$ noisy labelled transitions. It concerns a restricted family of shears, which also gives sharp examples for the general theorem. The number of distinct training durations enters the two results differently.

## Experiment and objectives

On a cylinder, the first coordinate moves at unit speed around the circle and the second coordinate is observed without wrapping:
$$
 \dot X=1,\qquad \dot Y=v+P'(X),\qquad
 T_t(x)=Y(t)-Y(0)=vt+P(x+t)-P(x).
$$
Let $P$ be real, periodic of period one, mean zero, with complex Fourier coefficients $p_j$ satisfying $\sum_{j\ne0}|j|^{2s}|p_j|^2\le1$ for an integer $s\ge2$. Take $|v|\le1$. Both $P$ and $P'$ are uniformly bounded by Cauchy–Schwarz. The equation has the displayed explicit solution.

Observe $N$ independent triples $(h_i,X_i,Y_i)$ with
$$
 X_i\sim {\rm Unif}[0,1],\qquad Y_i=T_{h_i}(X_i)+\xi_i,\qquad
 \xi_i\sim N(0,1).
$$
The times in $[1,2]$ are **chosen and fixed in advance**, with at most $m$ distinct times other than the unit anchor. They may depend on $N$. One may also observe an equally large group at one, which sees only the drift. Throughout the rate statements $N$ counts positions available for the additional durations. A constant share allocated to the anchor leaves the orders unchanged. Allowing different realized designs to share a risk guarantee only in expectation over their selection would give a different minimax problem.

Let $R_N$ denote worst-case expected integrated squared error for predicting $T_t(x)$ over independent uniform $x,t\in[0,1]$. Let $V_N$ be the corresponding integrated squared error for $v+P'(x)$. We use minimax errors for a given fixed design, allowing all estimators. The two optimal procedures can be different. The designs attaining the joint orders below admit one fitted $P,v$ for both tasks. Replacing integrated test time by a supremum of the expected spatial error over these times gives the same orders. No unwrapping or new inference of $x$ is needed at prediction.

## Statement

Write
$$
 S_m(K)=\begin{cases}
 K^2 &m=1,\\
 K\log(eK)&m=2,\\
 K &m\ge3 .
 \end{cases}
$$
Let $K_R^{2s}S_m(K_R)=N$ with $K_R\ge1$ and put $K_V=N^{1/(2s+1)}$. Then over all permitted fixed designs
$$
 \boxed{\displaystyle
 \inf R_N\asymp K_R^{-2s}\asymp
 \begin{cases}
 N^{-s/(s+1)} &m=1,\\
 (\log(eN)/N)^{2s/(2s+1)} &m=2,\\
 N^{-2s/(2s+1)} &m\ge3,
 \end{cases}\qquad
 \inf V_N\asymp N^{-(2s-2)/(2s+1)} .}\tag{1}
$$
The two-time expression is an order equivalence. In particular three suitably chosen extra durations suffice for the state rate of a continuous uniform design in this family. For velocity, even one is sufficient, provided the schedule may change with the budget.

There is also a joint frontier. For $K_R\le K\le K_V$, at velocity budget of order $K^{2-2s}$ the smallest possible state error is of order
$$
 \boxed{\displaystyle R_N\asymp S_m(K)/N,\qquad V_N\asymp K^{2-2s}.}\tag{2}
$$
Precisely, any design with $V_N\le C K^{2-2s}$ has $R_N\ge c_C S_m(K)/N$, and there are explicit designs with both upper bounds to constants. One additional duration trades off two powers of $N$. With two durations the trade-off is logarithmic. From three onward a single design suffices for both best orders. The distinction from the [population trade-off](flow_design.md) comes from summing noise across estimated coefficients instead of concentrating the entire discrepancy on the least observable one.

## Step one. Reduce each fixed sampling design to its spectrum

Let $D_j=N^{-1}\sum_i\sin^2(\pi j h_i)$ and $a=0$ for states or $a=1$ for velocity. Up to constants the minimax risk of that design is
$$
 \boxed{\displaystyle \inf_{J\in\{0,1,\ldots\}}
 \left[(1+J)^{-2(s-a)}+\frac1N\sum_{j=1}^J\frac{j^{2a}}{D_j}\right].}\tag{3}
$$
Use $1/0=\infty$ and take the empty sum as zero.

For the upper bound, estimate $v$ by the average of $Y_i/h_i$. For $j>0$ let $b_{ij}=e^{2\pi\mathrm i jh_i}-1$. With cutoff $J$ and $D_j>0$ for $j\le J$, set
$$
 \widehat p_j=\frac{\sum_i \overline{b_{ij}}\,e^{-2\pi\mathrm i jX_i}Y_i}{4ND_j}.
$$
Use conjugates at negative frequencies and zero above the cutoff. Each retained coefficient is unbiased. Since $Y_i$ has uniformly bounded second moment conditional on $X_i$, its contribution gives variance at most $C/(ND_j)$. The drift contributes $O(1/N)$. Orthogonality in $x$, $|e^{2\pi\mathrm i jt}-1|\le2$ at every test time and the Sobolev bound yield the upper estimate. For the velocity use derivative multipliers $2\pi\mathrm i j$. Correlations between different coefficient estimates do not enter these integrated errors.

For the lower bound restrict to zero drift and coefficients $\omega_j u_j$ on orthonormal cosines $\sqrt2\cos(2\pi jx)$, $\omega_j\in\{-1,1\}$. Two vertices differing in bit $j$ have KL divergence $8N D_j u_j^2$, by averaging the conditional Gaussian divergences over the uniform training coordinates. The individual cosine effects on $T_t$ are orthogonal in $(x,t)$ with squared norms two. For velocity they are orthogonal in $x$ with squared norms $4\pi^2j^2$. Project any estimator onto the corresponding effects and use its coefficient signs to recover bits. A wrong sign costs at least a constant times $j^{2a}u_j^2$. With a uniform prior over the bits and $N D_j u_j^2\le c$ small, paired testing and the KL bound give a positive constant probability of error per bit. Thus the worst-case risk is at least $c'\sum j^{2a}u_j^2$.

To choose the cube, let $L$ be the first positive integer with
$$
 \frac1N\sum_{j\le L}j^{2a}/D_j\ge L^{-2(s-a)} .
$$
Allocate $0\le u_j^2\le c/(ND_j)$ up through $L$ until $\sum j^{2a}u_j^2=c L^{-2(s-a)}$. An infinite capacity just means no testing constraint in that direction. Then $\sum j^{2s}u_j^2\le c$ and testing gives the desired lower bound. In (3), every $J<L$ costs at least $L^{-2(s-a)}$ in bias, every $J\ge L$ costs it in variance, and $J=L-1$ attains this order by minimality (including $L=1$). This proves (3) for arbitrary fixed designs.

## Step two. Count nearly invisible frequencies

For every design on at most $m$ extra durations
$$
 \sum_{j=1}^J D_j^{-1}\gtrsim S_m(J).\tag{4}
$$
For $m\ge3$ use $D_j\le1$. For $m=1$ pigeonholing the multiples through $J$ gives a frequency within $1/J$ of an integer. For $m=2$ use the following energy argument. Let $z$ be the vector of the two times, repeating one if necessary. Consider $0,z,\ldots,Jz$ modulo one in two dimensions. For any dyadic integer $H$ with $H^2\le(J+1)/2$, split the unit square into $H^2$ squares of side $1/H$. Cauchy–Schwarz on the occupancies gives at least $c(J+1)^2/H^2$ unordered pairs in the same square. Each difference occurs at most $J+1$ times. Therefore at least $cJ/H^2$ indices $j\in[1,J]$ have $D_j\le\pi^2/H^2$. Count them with weight $H^2$ and sum over those dyadic scales. For each fixed $j$ the sum of the weights of contributing scales is at most $C/D_j$ by geometric summation. This proves (4), including the logarithm. Arbitrary unequal positive allocations cannot evade the lower bound.

The velocity variance is at least of order $J^3/N$ even without a limit on the number of durations. Apply (3) and (4) and split the infimum at $K_R$ or $K_V$ to obtain the lower sides of (1).

For the trade-off, suppose $V_N\lesssim K^{2-2s}$. The velocity version of (3) forces a cutoff of at least $cK$ and hence
$$
 \frac1N\sum_{j\le cK} j^2/D_j\lesssim K^{2-2s}.
$$
Thus $N^{-1}\sum_{j\le cK}j^{2s}/D_j\lesssim1$. A single small constant multiple of $1/(ND_j)$ for every squared cosine coefficient up to $cK$ fits in the Sobolev ball. Apply the state version of the bit comparison with these values, then (4), to get $R_N\gtrsim S_m(K)/N$. Rounding $cK$ down only matters for bounded $K$, where the first cosine alone gives the required order.

## Step three. Construct a matching design

Use $r=\min(m,3)$, $q=\lceil(2K)^{1/r}\rceil$ and equally many observations up to rounding at each of
$$
 1+q^{-1},\ \ldots,\ 1+q^{-r} .
$$
These are the [same rational durations](flow_design.md#a-deterministic-choice-with-equal-group-sizes) as in the population calculation, here with a different choice of $K$. For $J=\lfloor K\rfloor$ we have $2K\le q^r\le C K$. Distinct multiples of the time vector through $J$, including zero, are separated in torus maximum distance by at least $1/q$. Indeed some component of their difference has denominator $q$ after removing the highest power of $q$ from the index difference. At most $C_r(qd)^r$ points can therefore lie within distance $d\ge1/q$ of zero, by disjoint small cubes. Since $D_j$ is at least a constant times the squared torus maximum distance of the $j$th point from zero, grouping distances from $2^l/q$ to $2^{l+1}/q$ gives
$$
 \sum_{j\le J} D_j^{-1}
 \ \lesssim\ q^2\sum_{l=0}^{\lceil\log_2 q\rceil}2^{(r-2)l}
 \ \lesssim\ S_m(K).
$$
The last duration alone gives $D_j\gtrsim j^2/K^2$ through $J$, hence $\sum j^2/D_j\lesssim K^3$. Rounding group sizes preserves constant lower weights once $N\ge2r$ and bounded smaller budgets affect only constants.

Use the same cutoff for both estimates. Since $K\ge K_R$ the state bias is bounded by $C S_m(K)/N$. Since $K\le K_V$ the velocity variance is bounded by $C K^{2-2s}$. The frequency $q^r$ is exactly unobservable and of order $K$, which also gives a velocity lower bound of this order for these designs. This proves both attainability statements.

## Scope and precedent

The transition is an integral of the periodic velocity along an arc. The inverse problem is therefore a form of **periodic boxcar deconvolution**. This is a strong and longstanding prior model. See [the direct comparisons](flow_related.md). All arguments here concern an ideal experiment with observed start phase, additive Gaussian label noise and the stated choice of designs. Model mismatch, random timing errors, wrapping the measured displacement, cumulative observation errors and learning the phase from hidden state require separate analysis. In particular these statistical rates are not claims about an unconstrained Transformer.
