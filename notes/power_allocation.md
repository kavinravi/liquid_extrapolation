# Avoiding an unstable block boundary after calibration

15 December 2026 UTC. The [calibration test](power_test.md) has an instructive failure at total signal four. This matches a grouping threshold in the [finite-budget implementation](irregular_filter_test.md). On the full 16,384-step record at the true power $.5$, 128 measurements and the wide calibration span, a nominal $2^{36}$ examples produced $1.52\times10^{-6}$ excess MSE for equal blocks and $5.61\times10^{-6}$ for the recent allocation. With known parameters both gave $1.52\times10^{-6}$.

A new block group containing very little of the beginning can use a substantial share of the budget when the estimated squared gain crosses four. At fixed length the grid of possible cuts is discrete. Continuity of the forecast in the gain at all points is too much to ask from such a partition. Instead, use a continuously varying **ideal** cut location, then round once. We prove this keeps the uniform guarantee for equally spaced, constant sensors. This note does not change the earlier measurements.

## Rule

Suppose each observation has the same squared gain $u$ and transition parameter $\lambda$, where $0\le u\le B^2$ and $n\lambda\le K$. Use the same suffix as in the [uniform proof](irregular_filter.md#uniform-training-and-deployment-bound) when estimating a gain. With known gain use the shortest suffix containing $24\log d$ signal or the whole record when shorter. On the retained $r$ steps, let $S=r(u+\lambda)$.

Set $m=\lfloor d/2\rfloor$, and take $a>0$ fixed. For $j=0,\ldots,m$, count **backwards** from the end by
$$
 r f(j/m),\qquad f(t)=\frac{at}{a+S(1-t)}.
$$
Round to the nearest integer, keeping each distinct boundary. Equivalently the marks divide $s\mapsto s/(a+s)$ equally in transformed coordinates for backward mass $s\in[0,S]$. If fewer than $m$ blocks are produced, split any nonsingleton blocks until there are $\min(m,r)$ blocks. We use bisection of a longest remaining block. Use the original two-sum filter with the normalizer correction. A singleton needs just one measurement.

## Uniform bound

In the constant-sensor case this rule satisfies the same $O(d^{-3/2})$ fourth-norm compression bound as the [original construction](irregular_filter.md) and hence the same upper bound for the [calibration problem](signal_power.md). The proof below only uses the grid for a suffix of signal at most $C(1+\log d)$. Small $d$ is covered by bounded outputs.

If $S=0$, the answer is zero. Otherwise set $s_j=S f(j/m)$. Direct subtraction gives
$$
 s_{j+1}-s_j=\frac{S}{a+S}\frac{(a+s_j)(a+s_{j+1})}{am}.
$$
In particular, consecutive values of $a+s_j$ differ by a factor at most $1+S/(am)$. A rounded block with at least two steps arises from consecutive marks separated by at least one step before rounding. Its combined mass is at most twice their mass difference. Rounding moves the recent boundary in mass by at most $(u+\lambda)/2\le (B^2+K)/2$. Even after splitting any such block, a nonsingleton $I$ with combined mass $s$ more recent than itself therefore satisfies
$$
 |I|(u+\lambda)\le \frac{C_a\min(1,S)(1+s)^2}{m}
$$
where the constant can also depend on $K,B$ and the suffix bound.

Form analytical groups from these **whole** blocks, starting from the end. Stop a group when reaching combined mass at least one. Join a last partial group to its neighbor, unless it is the only group. For sufficiently large $d$, every nonsingleton has mass at most one by the preceding display. Singletons have mass at most $B^2+K$. Consequently all groups have bounded mass and each has mass at least $\min(1,S)$. For group $j$, numbered from zero at the end, its nonsingleton blocks have at most $C(j+1)^2/d$ of its total mass. Uniform steps give exactly the same fraction of its signal and of its transition parameter when these are positive. Its future carries at least $j$ combined mass.

These are precisely the estimates used in the [local two-copy and logarithm bounds](irregular_filter.md#local-control-relative-to-each-endpoint-pair), with $m_j$ replaced by $d/(j+1)^2$ up to constants. To see that the number of blocks is immaterial there, bound $\sum_I Q_I^2$ over nonsingletons by $Q_j\max_I Q_I$ and use $\mathbb E V_I\le C(j+1)^2/d$ for each nonsingleton. Here $Q_I$ is signal within a block and $V_I$ the conditional variance ratio defined there. The group log errors consequently have eighth norms at most $C(j+1)^3d^{-3/2}$. The determinant identity uses **combined** mass in the derivative estimate. Thus the same propagation proof applies, with $O(1+\log d)$ groups. The reset and change-of-measure estimates use the same signal cutoffs as before. This proves the uniform claim. Its constants can depend on $a$. It gives no ordering of two choices of $a$ at a fixed budget.
