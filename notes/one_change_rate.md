# Why the one-change posterior gains a power

15 December 2026 UTC. **Post-experiment derivation.** The [first proof](one_change.md) gave an upper bound of order $m^{-5}$ for excess squared loss. The [experiment](one_change_test.md) suggested $m^{-6}$ in both grids. The largest local error scales the two state masses together. Normalizing a posterior removes that contribution. A cubic statistic detects an error that survives normalization.

## Result

Use the [same notation](one_change.md#block-transfers) and fix $q,\kappa>0$. Write $h=1/m$ and take $n=mB$ with any $B\ge4$. Under the true law, uniformly in $B$ as $m\to\infty$,
$$
 \boxed{\quad
 \mathbb E(F-F_D)^2\asymp m^{-6},\qquad
 \mathbb E(F-J)^2\asymp m^{-6}.
 \quad}
$$
Here $F_D$ uses the unrestricted one-change product and $J$ is its single-insertion expansion on the unobserved coordinates. Both use the full observations. These rates do **not** describe the error after compression to $d$ linear observations. The latter has its own [lower bound](adaptive.md). The argument for the upper bound allows nearly equal block lengths with maximum duration $O(h)$.

Write $A_e$ and $A_e^D$ for the unnormalized true and approximate moments of the terminal column $e$, respectively. Use $e=1,\theta$ for the all-ones and sign columns. Unless stated otherwise, norms in the proof are under independent standard Gaussian data $Q$. Constants can depend on any fixed moment order. Each normalized transfer entry is a mixture of the Gaussian likelihoods $K_v$ with $\|v\|\le\sqrt{qh}$. Its norm is at most $1+C h$ by the Gaussian exponential formula. Thus the product moments are bounded in every fixed finite norm. Also $A_1,A_1^D\ge e^{-q/2}$ by sign symmetry.

## Subtract the common factor

In a block let $\Delta=M-D$ and put
$$
 \delta=\tfrac12(\Delta_{++}+\Delta_{--}),\qquad L=\Delta-\delta D.
$$
The [local estimates](one_change.md#local-error) give $\|\Delta\|_p=O(h^3)$, $\mathbb E_Q\Delta=0$ and off-diagonal entries $O(h^{7/2})$. The two diagonal entries are reflections of one another in $X$. Their difference has norm $O(h^{7/2})$. To see this, within a like-endpoint entry let $u$ be the conditional mean shift. Taylor expand $K_v$ about $u$ and average. The first-order term vanishes. Replacing the second differential along the segment by its value at zero costs at most
$$
 C_p\sqrt h\,\mathbb E\|v-u\|^2=O(h^{7/2})
$$
by the third derivative bound and the probability $O(h^2)$ of at least two changes. The resulting centered quadratic term in $X$ is the same for both signs. Since $D-\mathrm{Id}=O_{L^p}(\sqrt h)$, we obtain
$$
 \|L\|_p=O(h^{7/2}),\qquad \mathbb E_Q L=O(h^4).
$$
For the second estimate use $\mathbb E_Q\delta=0$ and evenness of $\delta$. The even part of $D-\mathrm{Id}$ has norm $O(h)$ by Taylor expansion. The derivative bounds used here follow from Gaussian moments of at most three scalar projections times a likelihood, independently of the block dimension.

Expand the true product about $D$. Insertions of $\Delta$ at two or more positions contribute $O(m^2 h^6)=O(h^4)$ in any fixed moment norm by independence and the product estimate. The single insertions give
$$
 A_e=(1+\textstyle\sum_i\delta_i) A_e^D + S_e+O_{L^p}(h^4),\qquad
 S_e=\sum_i \pi_0 D_{<i} L_i D_{>i}e .
$$
We claim $\|S_e\|_p=O(h^3)$. Take an even integer $p$ and expand the power as a tensor product of $p$ paths. At an ordinary block the expected absolute row sum bound for the **expected tensor** is $1+C_p h$ by Hölder and the transition probabilities. At a block with $r\ge2$ insertions the bound is $C_p h^{7r/2}$. At one with a single insertion it is $C_p h^4$, by replacing all other factors there by identities and using the expectation estimate. The additional factor $\sqrt h$ in the replacement error comes from $D-\mathrm{Id}$. Choosing the position of each occupied block costs at most $m$. Thus a singleton contributes $O(h^3)$ and a group of size $r\ge2$ contributes $O(h^{7r/2-1})=O(h^{3r})$. There are only finitely many partitions for fixed $p$. This proves the claim.

The scalar sum cancels from
$$
 W=A_\theta A_1^D-A_1 A_\theta^D
  =S_\theta A_1^D-S_1 A_\theta^D+O_{L^p}(h^4). \tag{1}
$$
Hence $\|F-F_D\|_p=O(h^3)$. The [conditional expansion](one_change.md#a-conditional-approximation-on-the-unmeasured-directions) already gives $\|F_D-J\|_p=O(h^3)$. Hölder with the bounded second norm of $A_1$ transfers both upper bounds to the true law.

## A cubic direction invisible to the first two readings

We need a unit vector $w$ orthogonal to the two bridge directions in each block. If a path starts at $+1$ and changes exactly at $i<j$ before those observations, its shift differs from the constant path by $-2b$ on $i,\ldots,j-1$, with $b=\sqrt{qh/B}$. The signed third moment of its projection must survive the average over all locations.

First take $S_t=x(1-x)(1-2x)$ with $x=t/(B-1)$ for integer $0\le t\le B-1$. Let $d_j=S_j-S_{j-1}$ for $1\le j<B$ and $d_B=0$. This is orthogonal to the constant and linear vectors by summation by parts and $\sum_t S_t=0$. Its norm is comparable to $B^{-1/2}$ by Riemann sums, with nonzero norm at each $B\ge4$. The average of $(S_t-S_s)^3$ over $s<t$ is negative and bounded away from zero. In fact the sum is
$$
 \sum_t(2t-B+1)S_t^3
 -3\sum_t S_t^2\left(\sum_{s<t}S_s-\sum_{s>t}S_s\right).
$$
The first sum is strictly negative. The bracket is nonnegative by antisymmetry and the single sign change. Dividing the first sum by the pair count gives a strictly negative limiting integral. Since the two-flip projection uses $-2b(S_{j-1}-S_{i-1})/\|d\|$, its average cube relative to the constant path is at least $c h^{3/2}$.

Project $d/\|d\|$ off the exact bridge space and renormalize to obtain $w$. Each scaled hyperbolic bridge column differs from its linear limit by $O(h^2)$ in root mean square, by the Taylor series of $\sinh$. The normalized linear Gram matrix is uniformly nonsingular for $B\ge4$. Hence the change in the unit vector has norm $O(h^2)$ and the preceding lower bound persists. For the constant positive path, $w$ has shift projection $O(h^{5/2})$ because $w$ annihilates the linear approximation up to $O(h^2)$.

Define $Z_i=H_3(w^\top X_i)$ for block vector $X_i$, where $H_3(t)=t^3-3t$. Gaussian translation gives $\mathbb E_Q[Z_i K_v]=(w^\top v)^3$. In $\Delta_{++}$ the subtracted mean shift has zero projection. The two-change mass is comparable to $h^2$ uniformly in $B$ by the binomial formula and all pairs are equally probable. The constant path contributes $O(h^{15/2})$ and four or more changes contribute $O(h^{11/2})$. For the off-diagonals only the mass $O(h^3)$ from three or more changes, including its redistribution to single changes, can contribute an error. It costs $O(h^{9/2})$. The even scalar $\delta$ times the identity has zero cubic coefficient, and $\delta(D-\mathrm{Id})$ has a potentially larger odd part. On the diagonal the whole $D_{ll}$ depends only on the bridge coordinates. More precisely its **odd part** is $O(\sqrt h)$ and $\delta$ contains a quadratic part with at most two residual factors. Their product integrates to zero against $Z_i$ conditional on the observed coordinates. The rest of $\delta$ is $O(h^{7/2})$ in every fixed norm by the previous Taylor bound. On the off-diagonals $D_{l,-l}=O(h)$. We conclude, in sign order $-,+$,
$$
 \mathbb E_Q[Z_i L_i]=\operatorname{diag}(-c_B,c_B)h^{7/2}+O(h^4),\qquad
 0<c_*\le c_B\le C_* . \tag{2}
$$
The notation $c_B$ allows dependence on $h$. The main coefficient comes from the two changes.

## The local effect cannot average away

Put $Z=m^{-1/2}\sum_i Z_i$, with bounded norms of every fixed finite order by independence. We show $\mathbb E_Q[ZW]\ge c h^3$. In (1) at insertion $i$ write $\alpha=\pi_0 D_{<i}$ and $B'=D_{>i}$. The contribution to $W$ is twice the determinant with rows $\alpha D_i B'$ and $\alpha L_i B'$. Testing against $Z_i$, we may replace the first row's $D_i$ by the identity at cost $O(h^4)$ per block. By (2) the leading expectation is
$$
 4 c_B h^{7/2}\,\mathbb E_Q[\alpha_-\alpha_+]\,\mathbb E_Q[\det B'] .
$$
The first expectation is bounded below by $e^{-q}/4$ by the sign-symmetric likelihood argument for the two endpoint masses. The second is a product of expectations each at least $1-C h$. Indeed the diagonal product is deterministic and equals $1-O(h)$, and the expected off-diagonal product is $O(h^2)$. Both factors are therefore uniformly positive for small $h$.

For the cross terms with $Z_j$ at $j\ne i$, the expected tensor at $i$ has size $O(h^4)$ as above. At $j$ the tensor is $\mathbb E_Q[Z_j(D_j\otimes D_j)]$ of order $O(h^{3/2})$ by cubic translation on the sum of two shifts. Ordinary blocks contribute bounded products. The total cross contribution is $O(m^{3/2}h^{11/2})=O(h^4)$. The matched terms have order $\sqrt m\,h^{7/2}=h^3$ with positive leading sign. This proves the claim. Cauchy–Schwarz under the true law applied to $\mathbb E_Q Z A_1 A_1^D (F-F_D)$ gives the first lower bound since $\mathbb E_Q[A_1(A_1^D Z)^2]$ is bounded.

### The same test for the expansion

Write $C$ for the density formed with $T_i=\mathbb E_Q[D_i\mid y_i]$ as in the [conditional expansion](one_change.md#a-conditional-approximation-on-the-unmeasured-directions). We have $\|A_1^D-C\|_p=O(h^{3/2})$. In $\mathbb E_Q[Z A_1 A_1^D(F_D-J)]$ we can therefore replace $A_1 A_1^D$ by $C A_1^D$ at cost $o(h^3)$ using the upper bound on $F_D-J$ and $\|A_1-A_1^D\|_p=O(h^{5/2})$. Expand
$$
 A_\theta^D-J A_1^D=
 [A_\theta^D-F_T A_1^D-C(J-F_T)]-(J-F_T)(A_1^D-C).
$$
Terms in the brackets have at least two insertions of $D_i-T_i$, centered independently conditional on all bridge measurements. Each $Z_j$ depends on a single residual block, so the bracket integrates to zero against $C Z$. The last product has one insertion from $J-F_T$ and at least one from $A_1^D-C$. For a nonzero contribution either both insertions are in the block of $Z_j$, or the second factor has two insertions, one shared with the first and the other at $j$. These are all possibilities by conditional independence and centering. The respective total bounds are $O(\sqrt m\,h^4)$ and $O(m^{3/2} h^6)$ by Hölder, the $O(h^2)$ insertion norms and $C\ge e^{-q/2}$. Both are $o(h^3)$. Thus the cubic test has the same leading effect for $F-J$, giving the other lower bound.
