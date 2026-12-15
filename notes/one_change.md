# Averaging over one change within a block

15 December 2026 UTC. In the [finite measurement test](adaptive_test.md), a coarse quadratic approximation sometimes cost much more than the error from choosing the measurements themselves. The approximation used the first nontrivial covariance of a hidden sign change. We can keep the entire mixture over the location of one change. This gives two constructions.

**Later result.** The [sharper rate argument](one_change_rate.md) after the numerical test improves the fifth-order upper bound below to matching sixth-order bounds for the two unrestricted approximations with at least four observations per equal block.

* If nonlinear measurements are allowed, one weighted sum and two sums of exponentials of cumulative readings per block give fifth-order excess loss in the inverse number of blocks. There is no optimality claim with arbitrary nonlinear processing. In particular a full product of two-by-two matrices is already exact.
* With the same **linear** measurement policy as the [adaptive bound](adaptive.md), one can average over these paths analytically given the first and second measurements. An improved last direction is still a single linear measurement. This changes the finite approximation while retaining the sharp leading constant.

## Block transfers

Use the [same setting and notation](bridge_constant.md#setting-and-construction), $n=mB$, $h=1/m$, $b=\sqrt{q/n}$ with fixed positive $\kappa,q$. Use $P_{lr}$ for the exact probability of block end sign $r$ given initial sign $l$, $K_v(X)=\exp(v^\top X-\|v\|^2/2)$ for a Gaussian likelihood, and $U_{lr}$ for the exact conditional mean of the block sign path given its endpoints. The exact transfer $M$ has entry $P_{lr}\mathbb E[K_{b\theta}(X)\mid l,r]$. Define a transfer $D$ by
$$
 D_{ll}=P_{ll}K_{bU_{ll}}(X),\qquad
 D_{l,-l}=\frac{P_{l,-l}}{B}\sum_{t=1}^B K_{b l s_t}(X),
 \quad (s_t)_j=1-2\mathbf 1_{j\ge t}.
$$
Use all endpoint transition probabilities exactly. The two diagonal entries use opposite shifts, so require only one weighted sum. The other two entries require averages of the exponentials of $\pm b(\sum_j X_j-2\sum_{j\ge t}X_j)$ multiplied by $e^{-qh/2}$. A scan then a sum in each block suffices.

Let $F_D$ be the posterior from multiplying these transfers and normalizing. Under the true law
$$
 \mathbb E(F-F_D)^2=O(h^5).
$$
The same claim holds with unequal block sizes differing by at most one, using the corresponding $B_i,h_i$. The estimates below are uniform in the number of grid points within a block.

### Local error

All local norms in the proof are under independent Gaussian input $Q$, and estimates hold in every fixed finite moment norm. Conditional on like endpoints, the probability of a nonconstant path is $O(h^2)$ by the second factorial moment of the binomial change count. Replace the random shift $v=b\theta$ by its mean. The linear Taylor term cancels and the second differential of $K_v$ is bounded in norm on a bounded shift ball by a constant times the product of its direction lengths. This follows by differentiation and Gaussian moments. The expected squared distance to the mean is at most the distance in mean square to the constant path shift, hence $O(h^3)$. For opposite endpoints, the probability of three or more changes **including** the endpoint mass is $O(h^3)$. Given exactly one, its time is uniform. The Lipschitz estimate on likelihoods costs a further $O(\sqrt h)$ when replacing the paths with three or more changes. Thus
$$
 \|M-D\|_p=O(h^3),\qquad \mathbb E_Q(M-D)=0.
$$
Here and throughout, fixed-size matrix norm estimates may be taken entrywise.

### Product error

For a terminal column of signs or ones write $A_e$ and $A_e^D$ for the corresponding unnormalized moments. Then $\|A_e-A_e^D\|_2=O(h^{5/2})$. Expand the product in insertions of $M-D$. Multiple insertions cost $O(m^2h^6)=O(h^4)$ in norm by the [absolute row-sum product estimate](bridge_constant.md#from-a-local-expansion-to-a-product). This estimate applies to $D$ since every normalized entry is a mixture of shifts of norm at most $\sqrt{qh}$. A single insertion has squared norm $O(h^6)$. In a cross product of single-insertion terms from two different locations the other factor at each special block is $D$, whose difference from its mean is $O(\sqrt h)$ in second norm. Centering therefore costs $O(h^{7/2})$ per special block. Ordinary paired blocks contribute at most $1+C h$ in absolute row sums. The total squared cost is $O(m h^6+m^2 h^7)=O(h^5)$.

The same norm estimate holds in every fixed finite moment, by the [Gaussian moment comparison](irregular_filter.md#moment-comparison-without-dimension-dependence) applied to the signed difference of the shift mixing measures for the whole sequence. For each fixed dilation of $b$, the second-moment proof still applies with changed constants. Both data densities are at least $e^{-q/2}$ by sign symmetry, so subtracting posterior ratios and using Hölder proves the assertion about $F_D$.

## A conditional approximation on the unmeasured directions

Measure $y_i=V_i^\top X_i$ for an orthonormal basis $V_i$ of the two bridge directions in each block. Let $Z_i$ be the other orthonormal coordinates. Given $y=(y_i)$ under $Q$, the concatenation $Z$ is standard Gaussian. Define $T_i=\mathbb E_Q[D_i\mid y_i]$. For a candidate shift $v$ write $a=V_i^\top v$ and $r$ for the remaining coordinates, embedded in the full remaining space by zeros outside this block. The transfer uses $K_a(y_i)$ in place of $K_v(X_i)$ since $K_v=K_a K_r$. Diagonal shifts have $r=0$. Let $F_T$ denote the posterior using $T$, and $C$ its data density. With $\pi_0$ the fair row, let
$$
 w_{ilr'}(y)=
 \frac{(\pi_0 T_{<i})_l\left[T_{>i}(e_\theta-F_T e_1)\right]_{r'}}{C}.
$$
Here $r'$ indexes an endpoint, distinct from the shift coordinates $r$. For each opposite-endpoint candidate $f=(i,l,t)$ let $a_f,r_f$ correspond to $v=b l s_t$ and put
$$
 c_f=w_{il,-l}(y)\frac{P_{l,-l}}{B}K_{a_f}(y_i),\qquad
 J=F_T+\sum_f c_f(K_{r_f}(Z)-1).
$$
This is the first derivative approximation to the posterior **in the transfer perturbations**. It retains all powers of the unobserved Gaussian data within each linearized term. In all fixed finite Gaussian moment norms,
$$
 \|F-J\|_p=O_p(h^{5/2}). \tag{1}
$$

Indeed $D_i-T_i$ is conditionally centered, with norm $O_p(h^2)$ since $D_i$ differs from the original two-sum transfer by this amount by the [local expansion](bridge_constant.md#one-interval) and the bound on $M-D$. In an expansion of the product about $T$, terms with distinct insertion sets are orthogonal under $Q$ conditional on all $y$. This follows by integrating the residual coordinates at a block belonging to only one of the two sets. The squared norm contribution of sets of size $s$ is at most $\binom{m}{s} C(C'h^4)^s$ by the same row-sum argument. Thus a terminal moment difference has norm $O(h^{3/2})$, and after subtracting the single-insertion sum the norm is $O(h^3)$. These second-norm bounds again hold for any fixed dilation of the shifts. Each expanded product is an integral over a finite signed mixture of shifts on a bounded ball, including the projected shifts. The same Gaussian moment comparison gives all fixed finite norms.

On taking the ratio with $C$ bounded below, the omitted terms have norm $O_p(h^3)$, since the product of two moment differences does by Hölder. This gives $\|F_D-J\|_p=O_p(h^3)$. The preceding estimate for $F-F_D$ implies (1). Here the subscript $p$ on an order bound allows the constant to depend on the moment.

## Using the last linear measurement

After the first pass let $P=P(y)$ be the projection onto a second batch of orthonormal residual directions. Write $z=PZ$, $w=(I-P)Z$. Under $Q$, conditional on $y,z$, the best mean squared approximation of $J$ affine in $w$ is
$$
 \boxed{
 F_T+\sum_f c_f(K_{P r_f}(z)-1)+
 \left(\sum_f c_f K_{P r_f}(z) r_f\right)^\top w .
 }
$$
In fact $\mathbb E K_u(w)=1$ and $\mathbb E[w K_u(w)]=u$ for shifts in the unmeasured subspace. Thus the last term is exactly **one** linear measurement with known direction. This calculation refers to the Gaussian reference. It does not posit a Gaussian conditional distribution under the true model.

In the [signed pairing scheme](adaptive.md#arbitrarily-adaptive-directions), each block has coefficients of only one sign since $D_i$ there is positive semidefinite before scalar weighting. Every pair therefore uses modes from different blocks. Each $r_f$ is supported in one block, so its squared projected norm is just the sum of the squared mode amplitudes times the squared direction weights for that block. The candidate shifts consist of partial sums of the residual basis vectors. They need to be computed only once per design.

For $m=\lfloor d^{9/10}\rfloor$ with nearly equal blocks and the **same first and second batches** as in the adaptive result, the boxed rule retains the sharp adaptive constant. To see this, the previous [quadratic target](adaptive.md#first-reduce-to-a-gaussian-quadratic-problem) differs from $F$ by $O(h^2)$ in $L^2(C_0\,dQ)$ by that proof, with $C_0$ the original two-sum density. By (1) so does $J$. Projection onto functions affine in $w$ given $y,z$ contracts this norm, since $C_0$ depends only on $y$. The projection of the previous quadratic target is precisely the previous signed rule. The new answer differs from it by $O(h^2)=o(d^{-3/2})$ in this norm. To transfer the result, the new answer minus the original two-sum posterior has fourth norm $O(h)$ under $Q$. This follows from (1) and the analogous bound for $F$, since the conditional affine projection is bounded in fourth norm. For any conditional target, the length of its linear coefficient is bounded by its conditional second norm by Cauchy–Schwarz in a unit direction, and a linear Gaussian variable has fourth norm proportional to that length. Now apply the [same change of measure](adaptive.md#why-the-substitution-preserves-optimal-error). No optimality is asserted at finite budgets.
