# How much error is in the summaries and how much is in the decoder?

15 December 2026 UTC. The [binary filter](evidence.md) admits an order-optimal [two-sum approximation](bridges.md). We can separate the cost of recording just those two numbers in each block from the cost of decoding them with a Gaussian bridge. In the limit of many fine blocks with many observations apiece, **65% of the leading excess squared loss can be removed by changing the decoder alone**. The remaining 35% is unavoidable from these particular measurements. This is a comparison of constants within the same cubic rate.

A single extra nonlinear observation per block, measuring variation of the cumulative readings around their mean, removes the entire leading term. The resulting bound is fourth order in the inverse number of blocks. All three decoders use products of positive two-by-two matrices. The nonlinear measurement lies outside the [linear information bound](evidence.md#the-dimension-theorem).

## Setting and construction

Use $n=mB$ readings, $m$ equal blocks of $B\ge2$ steps, $h=1/m$, fixed $q,\kappa>0$, $b=\sqrt{q/n}$. Hidden signs flip independently with probability $(1-e^{-\kappa/n})/2$ and $X_i=b\theta_i+Z_i$ as before. Write $P$ for their observation law, $Q$ for independent standard Gaussian readings. Write $F$ for the exact posterior mean of the last sign.

In a block write $X$ for just its $B$ observations. Define the $B$ by $B$ matrix
$$
 K_{ij}=4(\min(i/B,j/B)-ij/B^2).
$$
This is the covariance of a sign path starting at $+1$ with exactly one flip uniformly located among the $B$ transitions in the block. Indeed $\mathbb P(\theta_i=-1)=i/B$ and the negative-sign events are nested. Let $\Pi$ be orthogonal projection onto the span of the [two bridge weights](bridges.md#use-the-two-ends-of-a-block) $L,R$. For $D\in\{0,\Pi,I\}$ define
$$
 \xi_D=B^{-1}\left(X^\top D K D X-\operatorname{tr}(D K D)\right).
$$

Use the original block transfer with $a=e^{-\kappa h}$, $z_L=bL^\top X$, $z_R=bR^\top X$, $C=b^2 L^\top R$. Multiply **only the entries for differing endpoints** by a single factor,
$$
 M^{(D)}_{lr}\ \propto\
 (1+a lr)\exp(l z_L+r z_R-lr C)
 \begin{cases}
 1 & l=r,\\
 1+qh\,\xi_D/2 & l\ne r .
 \end{cases}
$$
This rule uses a product, not exponentiation of the correction. Since $K$ is positive semidefinite and $\operatorname{tr}K/B=2(1-B^{-2})/3$, the multiplier is positive for $qh<3$. We prove the estimates for sufficiently large $m$. Use $F_D$ for the resulting terminal mean starting from a fair distribution.

* $D=0$ is the original two-sum filter.
* $D=\Pi$ uses the **same two numbers**. With $V=[L,R]$ and $c=(V^\top V)^{-1}V^\top X$, the quadratic term is $c^\top V^\top K V c$. The trace and both small matrices depend only on the design. Centered orthonormal coordinates also work.
* $D=I$ adds one scalar. With $S_t=\sum_{i=t}^B X_i$ and $\bar S=B^{-1}\sum_t S_t$, we have $X^\top K X/B=4 B^{-2}\sum_{t=1}^B(S_t-\bar S)^2$ by expanding the right side. A cumulative sum and two reductions suffice.

Let $F_*=\mathbb E_P[F\mid\Pi X\text{ on every block}]$. It minimizes mean squared error over **all** decoders of these two sums, even allowing randomization. Define $\mathcal R(Y)=\mathbb E_P(Y-F)^2$. This is the excess squared loss for sign prediction. At step $j$ let $R_j$ be the full filter half log odds and $G_j$ the derivative of the terminal mean in $R_j$ with future observations held fixed. Define
$$
 A_{n,m}=\frac1m\sum_{i=1}^m
 \mathbb E_P\left[G_{iB}^2\sinh^2(2R_{iB})\right],
 \quad \sigma^2(U)=2\|U\|_F^2/B^2,\quad c=\kappa q/4 ,
$$
where the norm is Frobenius. The coefficient $A_{n,m}$ is bounded above and away from zero uniformly for sufficiently large $m$.

## Conclusions

Uniformly in $B\ge2$ as $m$ grows,
$$
\begin{aligned}
 \mathcal R(F_0)&=c^2 h^3 A_{n,m}\,\sigma^2(K)+O(h^{7/2}),\\
 \mathcal R(F_*)&=c^2 h^3 A_{n,m}\,\sigma^2(K-\Pi K\Pi)+O(h^{7/2}),\\
 \mathcal R(F_\Pi)-\mathcal R(F_*)&=\mathbb E_P(F_\Pi-F_*)^2=O(h^4),\\
 \mathcal R(F_I)&=O(h^4).
\end{aligned}
$$
All constants may depend on the two fixed parameters. In particular the projected correction is optimal to leading order among decoders of this measurement design. For $B=2$ the two sums contain all readings and the second risk vanishes exactly. No claim of optimality of this subspace among **all** linear measurements is needed.

### Where 65% comes from

In the joint limit $h\to0$, $B\to\infty$, the discrete operator $K/B$ approaches the integral kernel $k(s,t)=4(\min(s,t)-st)$ by Riemann sums. The two weight vectors differ uniformly by $O(h^2)$ from $1-i/B,i/B$ by expanding the hyperbolic sines. Their limiting Gram matrix in the average inner product is invertible. Therefore the projected kernel norm is obtained using the orthonormal pair $1,\sqrt{12}(t-1/2)$ on $[0,1]$. Direct integration gives
$$
 \iint k^2=8/45,\qquad
 \left(\langle e_i,k e_j\rangle\right)_{i,j=1}^2
 =\begin{pmatrix}1/3&0\\0&1/15\end{pmatrix}.
$$
For instance the operator with kernel $k$ solves $-u''=4f$ with zero boundary values, and the mixed term vanishes by reflection. Since $U\mapsto\Pi U\Pi$ is an orthogonal projection of matrices, the removable fraction of the leading risk is
$$
 \frac{(1/3)^2+(1/15)^2}{8/45}=\frac{13}{20}.
$$
The irreducible fraction is $7/20$. The limiting coefficient in the first expression for the risk, after dividing by $h^3 A_{n,m}$, is $\kappa^2q^2/45$.

## Proof

### One interval

Keep all likelihood normalizers in the proof. The exact transfer $M$ has entries
$$
 M_{lr}=P_{lr}\mathbb E[K_{b\theta}(X)\mid l,r],
 \quad P_{lr}=(1+a lr)/2,\qquad
 K_v(X)=\exp(v^\top X-\|v\|^2/2).
$$
Here the function $K_v$ denotes a likelihood and the unsubscripted matrix $K$ above denotes a covariance. Let $B_0$ denote the original approximate transfer with entries $P_{lr}K_{bU}$, $U=\mathbb E[\theta\mid l,r]$. Use $J$ for the matrix interchanging the two signs. In every fixed finite Gaussian $L^p$ norm, entrywise,
$$
 M-B_0=c h^2 \xi_I J + T,\qquad
 \|T\|_p\le C_p h^{5/2},\qquad \mathbb E_Q T=0 . \tag{1}
$$
Indeed, uniformly in dimension and $\|v\|\le\sqrt{qh}$, Gaussian expansion gives
$$
 K_v=1+v^\top X+\tfrac12((v^\top X)^2-\|v\|^2)+O_{L^p}(\|v\|^3).
$$
This follows by writing $v^\top X=\|v\|Z$ for a standard normal and using Taylor's formula and its exponential moments. On different endpoints exactly one change has conditional probability $1-O(h^2)$ and its location is uniform. The bound follows from binomial factorial moments for three or more flips divided by the probability of an odd count, of order $h$. Thus the conditional covariance has entries $K_{ij}+O(h^2)$, uniformly. The constant and linear terms cancel between the mixture and its conditional mean. The quadratic difference is $b^2/2$ times the centered quadratic form for this covariance. Replacing the covariance by $K$ costs $O_{L^p}(h^3)$ before multiplying by $P_{lr}$. For example the norm of a centered quadratic form is at most $C_p$ times its Frobenius norm, by diagonalization and expansion of any even moment, where each surviving index occurs at least twice. Finally $P_{lr}=\kappa h/2+O(h^2)$ on these entries.

On equal endpoints a nonconstant path has conditional probability $O(h^2)$. The likelihood difference in norm is $O(h^{5/2})$ already by comparison with the constant path, since the mean shifts have norm at most $\sqrt{qh}$ and the map $v\mapsto K_v$ is Lipschitz on bounded balls in every fixed finite Gaussian $L^p$. This last fact follows by differentiating on the line segment. Both likelihoods integrate to one conditional on the endpoints and the centered quadratic integrates to zero. This proves (1).

Two other transfers admit the same expansion about $B_0$.

* Under $Q$, conditional expectation of $M$ given $\Pi X$ leaves $B_0$ unchanged and replaces $\xi_I$ by $\xi_\Pi$, by Gaussian conditioning. The remainder keeps its order and centering. Denote this conditional transfer by $M_*$. Products of such transfers give the unnormalized moments for the statistic, since the independent Gaussian reference blocks remain independent conditional on their separate projections. Dividing the two moments gives exactly $F_*$ under $P$.
* For $D=\Pi,I$, the proposed transfer $B_D$ has leading correction $c h^2 \xi_D J$. The remainder has norm $O(h^{5/2})$ and mean $O(h^3)$. Use $\|K_{bU}-1\|_{2p}=O(\sqrt h)$, $\|\xi_D\|_{2p}\le C_p$ and the endpoint probability expansion. To check its mean, under the shift by $bU$ the centered quadratic has expectation $b^2 U^\top D K D U/B=O(h)$ by $\|K\|_{\rm op}\le C B$. Multiplication by $P_{lr}qh/2$ gives $O(h^3)$.

Every transfer has entry norms bounded by $P_{lr}(1+C_p h)$ for fixed $p\ge1$. For the original and exact ones this follows from Gaussian likelihood moments, and for the new ones use Hölder with the extra multiplier of norm at most $1+C_p h$. Each transfer differs from $B_0$ by $O(h^2)$ in norm.

### From a local expansion to a product

Write $\pi$ for the fair starting row, $e$ for either the column of signs or the column of ones, and $B_{<i},B_{>i}$ for the original approximate products before and after block $i$. For each of the four alternatives just described, denote its unnormalized terminal moment by $A_e^D$, where $D$ indicates the leading quadratic. Denote the original moment by $C_e$. Then
$$
 A_e^D-C_e=c h^2\sum_{i=1}^m \xi_{D,i}\,\pi B_{<i}J B_{>i}e
 +O_{L^2(Q)}(h^2). \tag{2}
$$
These differences have $L^p$ norm $O(h)$ by direct telescoping for any fixed finite $p$.

To justify (2), expand the product in differences from $B_0$. For a fixed set of $s$ insertions the norm is at most $C_p(C'_p h^2)^s$. Expand in paths, use independence between blocks, and take maximum absolute row sums of the entry norms. The original factors have row sums at most $1+C_p h$. Summing all terms with $s\ge2$ therefore costs $O(h^2)$. For a single insertion of a local remainder $T_i$, its second moment is at most $C h^5$. With two different summands in the squared sum, one factor at each of the two special blocks is a remainder and the other is an original transfer. Each expectation of a pair of entries there is $O(h^3)$ by the mean bound, Cauchy–Schwarz and $\|B_0-P_{\rm transition}\|_2\le C\sqrt h$. At ordinary blocks the paired absolute row sums are bounded by $1+C h$. Consequently the squared norm of the remainder sum is bounded by $C(m h^5 + m^2 h^6)=O(h^4)$.

For the exact moment use $A_e$ without superscript. The exact density $A_1$ is bounded below by $e^{-q/2}$ by sign symmetry, as are its conditional expectation under projection and $C_1$. Each corresponding posterior has magnitude at most one. If two moments give the same leading term in (2), the difference in their unnormalized moments is $O_{L^2(Q)}(h^2)$. Subtracting ratios as in the [likelihood bound](bridges.md#likelihood-comparison) therefore yields mean squared error $O(h^4)$ between the corresponding forecasts under the first moment's data law. Apply this to the exact and full-quadratic transfers and to the conditioned and projected-quadratic transfers. The latter forecasts are functions of the measured statistics, so their squared difference has the same expectation under $P$ and its restriction to the measurements. Orthogonal projection of $F$ onto these statistics then proves the last two conclusions. This step uses positivity of the implemented corrections, which ensures a bounded answer.

### Leading squared error

Compare the exact law to the original or to the exact projected transfer. Let $D_*$ be zero or $\Pi$ respectively, put $U=K-D_* K D_*$ and write
$$
 \zeta_i=(X_i^\top U X_i-\operatorname{tr}U)/B,\qquad
 W_i=\pi B_{<i} J B_{>i}(e_\theta-F_0 e_1).
$$
Here $X_i$ denotes the whole block. For the comparator with moments $\widetilde A_e$ and answer $\widetilde F$ the exact risk is
$$
 \mathbb E_Q\frac{[(A_\theta-\widetilde A_\theta)-
      \widetilde F(A_1-\widetilde A_1)]^2}{A_1}.
$$
By (2) the bracket equals $c h^2\sum_i\zeta_i W_i+O_{L^2(Q)}(h^2)$. Replacing $\widetilde F$ by $F_0$ costs $O_{L^2}(h^2)$ by the two $L^4$ telescoping bounds of order $h$ and the density lower bound. The bracket has second norm $O(h^{3/2})$ by the [two-copy estimate](bridges.md#block-variances) for $A_e-C_e$, and conditional Jensen for its projection. Thus squaring costs $O(h^{7/2})$ in the risk. Replacing $1/A_1$ by $1/C_1$ also costs $O(h^{7/2})$ by the same second-norm estimate for the density difference. The fourth norm of the leading expression is at most $C h$ by the triangle inequality and the fixed higher moment bounds. It remains to evaluate
$$
 c^2 h^4\sum_{i,j}\mathbb E_Q[\zeta_i\zeta_j W_iW_j/C_1].
$$

For $i\ne j$ the expectation is $O(h^2)$. Integrate by parts twice in each block with respect to the Gaussian reference. Each centered quadratic applies the operator $B^{-1}\sum_{kl} U_{kl}\partial_k\partial_l$ in its own block. The sum of absolute coefficients is at most $C B$ by Cauchy–Schwarz and $\|U\|_F\le C B$. Any fourth mixed derivative of $W_iW_j/C_1$ has first norm at most $C b^4$. Indeed each derivative of a likelihood inserts a factor of at most $b$ in magnitude, remaining path sums have bounded moments, and $C_1$ has a deterministic positive lower bound. The product and quotient rules give this bound, including when indices coincide. The Gaussian tails justify the integrations by parts. Thus each expectation costs $O(B^2 b^4)=O(h^2)$ and the total contribution from different blocks is $O(h^4)$.

On the diagonal $\mathbb E_Q\zeta_i^2=\sigma^2(U)$. Replacing $\zeta_i^2$ by this mean in the expectation costs $O(\sqrt h)$. For example replace block $i$ inside $W_i^2/C_1$ by an independent Gaussian copy. The change in its second norm is $O(\sqrt h)$ since the original transfer differs from its mean by this order in every fixed finite norm, the other block products have bounded moments, and the density lower bounds hold for both records. Now use independence, Cauchy–Schwarz and the bounded fourth moment of $\zeta_i$.

Finally,
$$
 \mathbb E_Q[W_i^2/C_1]
 =\mathbb E_P[G_{iB}^2\sinh^2(2R_{iB})]+O(\sqrt h).
$$
To see this replace the original transfers by exact ones, with $O(h)$ change in fixed finite norms by telescoping. Insert the missing exact block immediately before $J$. This costs $O(\sqrt h)$ since its difference from the identity matrix has this order, including the small transition probability. For the resulting expression divide the corresponding $W_i$ by $A_1$. This ratio is the derivative of the terminal mean when inserting $(1-t)I+tJ$ at that boundary and differentiating at zero. The inserted operation multiplies the incoming mean by $1-2t$, hence changes its half log odds at derivative $-\sinh(2R_{iB})$. The future contributes $G_{iB}$. Changing measure from $Q$ to $P$ gives the equality.

The coefficient $A_{n,m}$ has bounded expectation terms by the [exponential path bounds](evidence.md#bounds-on-the-recursion), which apply under each latent path since total drift is bounded by $q$. It is bounded away from zero by considering the final half of the boundaries and a uniform tube around the cumulative input $b\sum_{l\le j}X_l=j/n$. On this path the states in the final half have a positive lower bound, stay below one in half log odds, and products of transition derivatives have a positive lower bound. These facts persist in a sufficiently small tube as in the [gain separation argument](signal_power.md#separation-in-gain), of uniformly positive probability. Combining the diagonal and cross estimates proves the first two conclusions.
