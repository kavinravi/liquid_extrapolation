# The fractional rate holds for bounded speeds

15 December 2026. Research draft. [Partial reset problem](switch_partial.md) · [Slow systems and matching examples](switch_odd.md)

Let $d$ be odd, $2\le k<d$, and $N=2d-k$. In the partial reset problem with orthogonal flows assume coverage of all reduced words of length $N$. Keep a **fixed** speed limit $M>0$ independent of the horizon $H\ge1$. For training RMS discrepancy at most $\delta$ the supremum of the future RMS discrepancy through elapsed time $H$ is
$$
 \boxed{\quad \asymp \min\{1,H^N\delta,(H^{N-1}\delta)^{2/3}\}.\quad}
$$
The same formula with $\delta=s^{-1/2}$ is the minimax worst-query RMS rate from $s$ independent observations under the earlier [noise assumptions](switch_orders.md#from-observations-to-the-rate). Thus the time scale used by the slow examples is least favorable even among systems that can move much faster in some directions than others.

The lower examples, the bounded and linear upper estimates, and the statistical reduction are in the two linked notes. For the statistical upper bound use the finite table estimator on the whole bounded class and Jensen's inequality. The proof below supplies the remaining upper estimate. Constants throughout may depend on the fixed dimension, alphabet, speed bound and training law.

## 1. Only a path through consecutive directions can contribute the extra power

Use $B_a,z,D,J$ as in the [two-system formulation](switch_odd.md#a-matrix-inequality). The $B_a$ are skew on $\mathbb R^{2d}$ and commute with the symmetric orthogonal involution $J$ with two eigenspaces of dimension $d$. Also $D D^\top=I_k$, $D J D^\top=0$, and $\|z\|\le\sqrt2$. Rescale time by $\max(1,M)$, changing only fixed constants, so $\|B_a\|\le1$. The moment bound is
$$
 \max_{|w|\le N}\|D B_w z\|\lesssim\delta.
$$
Write $x=\delta H^{N-1}$. Suppose there is a sequence violating the fractional bound by unbounded factors. Necessarily $x\to0$ and we may take $x>0$.

Form the [scaled orthonormal list](switch_orders.md#propagation-without-an-inverse-condition-number) for the tuple $B_a$ starting at $z$. Write its vectors as $b_i$, scales as $s_i$, projection onto its first $i$ vectors as $P_i$, and $R_i=I-P_{i-1}$. In particular $s_1=\|z\|$. Set $c_i=s_{i+1}/s_i\le1$. For $j<i$,
$$
 \|R_i B_a b_j\|\le s_i/s_j=\prod_{r=j}^{i-1} c_r.
 \tag{1}
$$
Up to $i=N+1$ we have $s_i\|D b_i\|\lesssim\delta$. The evolving column $v(t)$ satisfies $T_i=\sup_{0\le t\le H}\|R_i v(t)\|\lesssim s_i H^{i-1}$ on every schedule. Hence the contribution of the first $N$ coordinates is $O(x)$ and the list must have length at least $N+1$. Completing it to an orthonormal basis gives $\sum_{i\le N+1}\|D b_i\|^2\ge1$, so $s_{N+1}\lesssim\delta$.

Put $F=\operatorname{span}(b_1,\ldots,b_N)$, $W=F^\perp$. Define
$$
 \ell_i=\max_a |b_{i+1}^\top B_a b_i|\quad (i<N),\qquad
 \ell_N=\max_a\|R_{N+1}B_a b_N\|,\qquad
 U=s_1\prod_{i=1}^N\min(1,H\ell_i).
$$
Then the worst output is $O(x+U)$. Indeed variation of constants on each skew tail and the bound $T_{i+1}\le T_i$ give
$$
 T_{i+1}\le \min(1,H\ell_i)T_i
       +H c_i c_{i+1}T_i
       +H\sum_{j<i} (s_{i+1}/s_j)T_j,
 \tag{2}
$$
omitting the middle term for $i=N$. That term bounds the part of the $i$th column beyond its immediate neighbor by (1). Iterate (2) by propagating just the first term and treating the other two as sources. For the sum, use $T_j\lesssim s_j H^{j-1}$, then propagate with factors $H c_r$ for $r>i$. The contribution at $N+1$ is $O(s_{N+1}H^{N-1})$. For the middle term use the bound **one** for the very next propagation factor, then $H c_r$ thereafter. This gives the same estimate. The uninterrupted first terms give $U$.

Consequently $U/x^{2/3}\to\infty$. In particular every $\ell_i$ is positive. Put $y=x/U$. Then $y\to0$ and
$$
 \prod_{i=1}^N \frac{H c_i}{\min(1,H\ell_i)}
 =\frac{H^N s_{N+1}}{U}\lesssim Hy .
 \tag{3}
$$
Every factor is at least one. This will control the effect of skipping directions, even when some $H\ell_i$ grow without bound.

## 2. Passing to one skew matrix

Choose $B=\sum_a t_a B_a$, $\sum_a |t_a|\le1$, simultaneously attaining a fixed positive fraction of each $\ell_i$. For the final vector use its scalar component along a maximizing unit direction. Such coefficients exist by avoiding finitely many hyperplanes, uniformly by compactness after dividing each coefficient vector by its maximum absolute entry. The coefficients may have either sign. This is an algebraic step that imposes no extra experiment.

Put $C=HB$. Write $l_i=|b_{i+1}^\top C b_i|$ for $i<N$ and $l_N=\|R_{N+1}C b_N\|$. Thus $l_i\asymp H\ell_i$. Set
$$
 Z_i=H c_i/l_i\ge1,\qquad
 P=\prod_{i\le N} Z_i\max(1,l_i)\lesssim Hy .
 \tag{4}
$$
By (1), all entries below the first subdiagonal in columns through $N$ are $O(P/H)$ in these coordinates, counting $W$ as one block. Indeed $H\prod_{r=j}^{i-1}c_r\le P/H^{i-j-1}$ for $i>j+1$. Skew symmetry gives the transpose estimate.

We also have $\|C\|\lesssim \max_i\max(1,l_i)$. Only the $W,W$ block needs explanation. Since $s_N\ge U/H^{N-1}$, $\|D P_N\|\lesssim y$. Thus the row space of $D$ is within $O(y)$ of $W$ in projection norm, by equal dimension and orthonormal rows. Its isotropy for $J$ implies that the compression $J_{WW}$ has norm $O(y)$. Compress $C=JCJ$ to $W$. The term involving $C_{WW}$ on the right has norm at most $O(y^2)\|C_{WW}\|$, while all others obey the asserted bound. Absorb the small term.

### The consecutive couplings survive orthogonalization

Apply the skew Lanczos recurrence to $C$ from $q_1=b_1$,
$$
 v_j=Cq_j+\lambda_{j-1}q_{j-1},\qquad
 \lambda_j=\|v_j\|,\qquad q_{j+1}=v_j/\lambda_j,
$$
with the preceding term zero initially. At each step $v_j$ is orthogonal to $q_1,\ldots,q_j$ by skew symmetry and the earlier recurrences. We claim
$$
 \lambda_j\asymp l_j\quad (1\le j\le N),\qquad
 \|R_i q_j\|\lesssim
 \left(\prod_{r<j}Z_r\right)\prod_{r=j}^{i-1}c_r
 \quad(1\le j<i\le N+1).
 \tag{5}
$$

Prove both by induction. For $q_1$ the tail is zero. Each indicated tail is $O(P/H)=o(1)$, so the first $j$ Lanczos vectors span a space approaching the first $j$ original ones. More explicitly, their squared leakage past that space has sum $o(1)$, equal to the sum in the opposite direction by the trace identity for projections. Thus $|b_j^\top q_j|=1-o(1)$, using the same statement at $j-1$. Also $\|R_{j+1}v_j\|\ge(1-o(1))\|v_j\|$.

In $R_{j+1}v_j$ the $b_j$ term alone has norm $(1-o(1))l_j$. All other terms are $O((P/H)l_j)$. For earlier components divide (1) times $H$ by $l_j$ and use $Z_j\prod_{r=h}^{j-1} c_r\le P/H$ for $h<j$. For the tail of $q_j$ divide its bound in (5) times $\|C\|$ by $l_j$, giving at most
$$
 C_0 \frac{\max_i\max(1,l_i)}{H}\prod_{r\le j}Z_r\lesssim P/H .
$$
The preceding-vector term is bounded the same way using $\lambda_{j-1}\le\|C\|$, $c_{j-1}\le1$ and $Z_{j-1}\ge1$. This proves the first estimate and prevents breakdown.

For $i>j+1$, bound $R_i v_j$ by a constant times
$$
 H\left(\prod_{r<j}Z_r\right)\prod_{r=j}^{i-1}c_r .
$$
For components through $j$ use (1). For $j<h<i$ multiply the bound on $R_h q_j$ by $H\prod_{r=h}^{i-1} c_r$. For the remainder and the preceding vector use $\|C\|\le H$ and (5). Dividing by $\lambda_j\asymp Hc_j/Z_j$ proves the next tail bounds. This completes the induction.

## 3. What the last two couplings can hide

From now on use $F=\operatorname{span}(q_1,\ldots,q_N)$, $W=F^\perp$. These are the new spaces. Write $h_i=\min(1,\lambda_i)$, $w_i=\max(1,\lambda_i)$,
$$
 u=s_1\prod_{i\le N}h_i\asymp U,\qquad
 P_0=\prod_{i\le N-2}w_i,\quad V=w_{N-1},\quad Z=w_N.
$$
By (4)–(5),
$$
 P_0 V Z \lesssim Hy,\qquad \|C\|\lesssim \max_i w_i\le P_0 V Z .
 \tag{6}
$$
The moment bound gives
$$
 \|D q_i\|\lesssim \frac{\delta H^{i-1}}{s_1\prod_{j<i}\lambda_j},\qquad i\le N.
$$
Indeed each $s_1 q_i\prod_{j<i}(\lambda_j/H)$ is a bounded linear combination of powers of $B$ applied to $z$ through degree $i-1$, by the recurrence and $\lambda_j/H\le1$. The displayed upper bounds are nondecreasing.

The row space of $D$ is again a graph over $W$. Write it as the columns of $(X,I)^\top$ in block notation, meaning vectors $(Xw,w)$ with $w\in W$. The inverse of the projection to $W$ on this space has norm $1+o(1)$ since the following estimates for the first $N$ coordinates tend to zero,
$$
 \|X_N\|\lesssim \frac{y h_N}{P_0 V},\qquad
 \|X_{1:N-1}\|\lesssim \frac{y h_N}{H P_0}.
 \tag{7}
$$
These follow first for the projections of the rows of $D$ from the previous display, then for the graph by the bounded inverse.

Let $A=C_{WW}$, $K=J_{WW}$, $v=\operatorname{proj}_W Jq_N$, $a=q_{N+1}$ and $z_*=\lambda_N$. Only $q_N$ couples to $W$ in $C$, with column $z_* a$. The compression of $CJ=JC$ to $W$ and the isotropy of the graph give
$$
 z_*\|v\|\le 2\|K\|\|A\|,\qquad
 \|K\|\lesssim\|X_{1:N-1}\|+\|X_N\|\|v\|+\|X\|^2.
$$
For the first inequality the rank-two term is $z_*(av^\top+va^\top)$ up to sign. Apply it to $a$. The second follows by expanding the zero quadratic form of $J$ on the graph. By (6)–(7), $\|X_N\|\|A\|/z_*=O(y)$ since $h_N/z_*=1/Z$. Therefore
$$
 \|K\|\lesssim \frac{y h_N}{H P_0}+
                      \frac{y^2 h_N^2}{P_0^2 V^2}.
 \tag{8}
$$

Two speed estimates prevent the large frequencies from spoiling this bound.

1. $\|A\|\lesssim P_0$. Compress $C=JCJ$ to $W$. Within the first $N-1$ directions the tridiagonal part has norm at most $2P_0$. The last two edges and the final block give
$$
 \|A\|\le 2P_0+2V\|v\|+2z_*\|v\|\|K\|+\|A\|\|K\|^2.
$$
By (8), $V\|K\|/z_*\lesssim y V/(H P_0)+y^2/(P_0^2 V)=o(1)$. Use the commutator bound on $v$ and absorb all three remaining terms.

2. $z_*\lesssim P_0 V$. Project $J C q_N=C J q_N$ to $F$. The left side has norm at least $z_*\sqrt{1-\|K\|^2}-V$ since $a\in W$. The right side has norm at most $2\max(P_0,V)+z_*\|v\|$. Use $z_*\|v\|\le 2\|K\|\|A\|$ and the first estimate.

## 4. Odd dimension forces a second null vector

Each odd skew block of $C$ has a kernel. Take a unit $p\in\ker C$ perpendicular to $q_1$. Then $p\in W$ by the Lanczos recurrence. Also $Jp\in\ker C$ with projection on $W$ of norm at most $\|K\|$. Consequently
$$
 \sigma_{\min}(C|_F)\lesssim (\|A\|+z_*)\|K\|.
$$
Here $C|_F$ has codomain the **whole** space. Its submatrix with rows $2,\ldots,N+1$ and columns $1,\ldots,N$ is triangular with determinant $\prod_{j\le N}\lambda_j$. Each cofactor is bounded by $C_1 P_0^2 V^2 Z$ since every edge occurs at most twice, and the last one only once. By the inverse formula,
$$
 \sigma_{\min}(C|_F)\gtrsim
 \frac{\prod_{j\le N}\lambda_j}{P_0^2 V^2 Z}
 =\frac{u}{s_1 P_0 V}.
$$
Combining these inequalities and (8),
$$
 u\lesssim P_0 V(\|A\|+z_*)\left(
               \frac{y}{H P_0}+\frac{y^2}{P_0^2 V^2}\right).
$$
In the first term use $\|A\|+z_*\lesssim P_0 Z$ by speed estimate 1 and the definition of $Z$. This gives $O(y^2)$ by (6). In the second term use $\|A\|+z_*\lesssim P_0 V$ from both speed estimates. Thus $U\asymp u\lesssim y^2=(x/U)^2$, contradicting $U/x^{2/3}\to\infty$.

This proves the fixed-speed upper estimate. The proof uses a common start subspace, orthogonality of the updates and two odd-dimensional real systems. The time bound concerns every piecewise constant control, even when the number of switches diverges. The dimension dependence of its constants is uncontrolled.

## A numerical example and independent checks

![Test discrepancy and change in slope in the odd three-dimensional system](../results/sweeps/switch_multiscale.png)

Take $d=3,k=2,N=4$. Each generator in one system is the same, as is each generator in the other. Use the [two-plane construction](switch_odd.md#a-family-attaining-the-fractional-range) with squared speeds 1 and 4 before horizon rescaling, divide the joint sensor by two and orthonormalize the rows. Train on ABABA, which covers all reduced length-four binary orders. Use independent uniform times on $[.1,.3]$ and evaluate at time $H/2$. For each of four horizons vary $\alpha H^2$ from $10^{-6}$ to $10^6$. The two terms predicting training error are $\alpha H^{-4}$ and $\alpha^{3/2}H^{-3}$. Multiplying by $H^6$ and plotting against $H^2$ times the test difference aligns the predicted crossover. These axes concern the exhibited pair. The supremum over pairs and test schedules appears in the theorem.

The [calculation](../scripts/switch_multiscale.py) uses 145-digit arithmetic. The true training RMS comes from the characteristic function of the sum of the five times at the pairwise sums of the signed frequencies. On the [100 rows](../results/sweeps/switch_multiscale.csv) the training difference divided by $\alpha H^{-4}+\alpha^{3/2}H^{-3}$ ranges from .0444 to .1384, rounded outwards. The test difference divided by $\alpha$ is between .00216 and .00292. The last local slope is .7541 for the shortest horizon, where $\alpha$ reaches .01. For the longest horizon it is .66674. The smallest training difference, $4.46\times10^{-50}$, illustrates how severely ordinary simulator precision can limit the usefulness of these examples.

The [tests](../tests/test_switch_multiscale.py) compare a separate case with a direct matrix exponential and a tensor quadrature using 100,000 time combinations. They recalculate selected rows at 210 digits. They also stress the recurrence (5) in 36 matrices of lengths 4, 7, 11 and 14, with scaled adjacent entries from $10^{-4}$ through $10^5$, an inflated bound on one entry and nonzero longer jumps. Each recovered coupling agreed with the corresponding adjacent magnitude to relative error below $10^{-8}$. This exercises the calculation on structured inputs. It cannot certify the general inequalities.
