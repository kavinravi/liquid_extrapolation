# The smallest possible distance gain at every duration

14 December 2026 UTC. Follow-up to the [radial calculation](roots.md), during the original [288 fits](radial_protocol.md). The first scores for regular interpolation on the cascade and oscillator were already visible. This is a separate descriptive test on frozen weights. The planned six-rule comparisons remain unchanged.

The [regular clock](roots.md) starts near the origin. The equally simple alternative starts at the other end of the same radial map, where the slope is $q$. Choose the larger of the two slopes, $a=\max(p,q)$. Keep the identical knots $r_j=f^j(R)$, the same rotation and the same unit map. For $s\in[0,1]$ set
$$
 A_a(j+s)=r_j-(r_j-r_{j+1})\frac{1-a^s}{1-a},\qquad
 V_t(r)=A_a(A_a^{-1}(r)+t).
$$
This is a continuous semigroup with $V_1=f$ because every interval uses the same phase parametrization and $f$ maps neighboring intervals affinely. At zero use continuity. When $a=p$ it is the regular clock. When $a=q>p$ it is exponential in the outer affine region until reaching a knot in a different region. It need not be differentiable at rest.

**Sharp bound.** For all $t\ge0$ the Lipschitz constant of this time map with rotation in the plane is exactly $a^t$. For a fraction $0<t<1$, a motion within the same interval has radial derivative $a^t$. A crossing has derivative $a^{t-1}(r_{j+1}-r_{j+2})/(r_j-r_{j+1})$. The ratio is $p$ or $q$ and hence at most $a$. Composing gives the upper bound at all times. Conversely, the exact integer power $F^k$ has Lipschitz constant $a^k$. One can attain slope $p^k$ arbitrarily close to zero and $q^k$ far out in the tail. In any nonexpansive semigroup $S_t$ with $S_1=F$, for every positive integer $n$,
$$
 a^{\lceil nt\rceil}=\mathrm{Lip}(S_{\lceil nt\rceil})
   \le\mathrm{Lip}(S_t)^n
$$
by taking the residual time $\lceil nt\rceil-nt$ separately. Let $n$ tend to infinity. The same argument on a direct product of independent planes gives the largest such bound among all pairs. This is optimal within nonexpansive semigroups on the given state, even ones that mix planes at noninteger times. A scalar readout, a new hidden coordinate or a general time-aware network is outside the comparison.

### Smooth convex radii

For the [smoothed convex law](smooth_roots.md) with $q>p$, write $f(r)=q r+(1-q)c$ for all sufficiently large $r$. On $(0,\infty)$ define $J(r)=q^k(f^{-k}(r)-c)$ once the inverse iterates are in this tail. It is well defined since the later inverse steps are affine. It is increasing, smooth, tends to infinity and satisfies $J(f(r))=qJ(r)$, so its boundary value at zero is zero. Use $v_t=J^{-1}q^t J$. Differentiating along enough inverse iterates gives
$$
 v_t'(r)=q^t \prod_{j=1}^{k}
 \frac{f'(f^{-j}(v_t(r)))}{f'(f^{-j}(r))}\le q^t
$$
by convexity. Thus the same optimal distance gain is possible. The derivative bound on roots at rest explains why demanding smoothness there would obstruct this choice.

### Check on learned maps

Reuse all 288 fitted weights. Compute the preceding formula in binary32, with a second implementation checked against binary64 on synthetic pairs. Require exact ID agreement, equivalence to two consecutive unit commands on the double grid with RMS disagreement below $10^{-4}$ and comparison with the regular clock for $p\ge q$. Report RMSE over all splits, all ID counts, the discrepancy between the two implementations on sampled knot cases, and every output. Compare descriptively with regular and polygon clocks. No additional hypothesis tests or fitting on the development outcomes. An optimal Lipschitz constant does not assert optimal predictive accuracy.
