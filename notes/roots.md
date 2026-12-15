# A contracting recurrent step can force expansion at half time

14 December 2026. Working note. The unit map can be known perfectly. We ask whether it admits an exact subdivision that both keeps a distance bound and has a derivative at the equilibrium. The assumptions on the derivative and subdivision matter. Dropping either one permits a stable alternative.

## A sharp bound, including roots outside the proposed family

Use one real plane, let $U$ be rotation through $\theta$, and let $0<p,q<1$ and $R>0$. For radius $r=\|x\|$ set
$$
 f(r)=p\min(r,R)+q(r-R)_+,\qquad F(x)=U\frac{f(r)}r x,\qquad F(0)=0 .
$$
The Lipschitz constant of $F$ in Euclidean distance is $\max(p,q)<1$. Indeed a nonnegative scalar radial law starting at zero with Lipschitz constant $L$ induces a map of constant at most $L$. Compare the squared distances of two vectors of radii $r,s$ at angle $\psi$ using $(r-s)^2+2rs(1-\cos\psi)$. Collinear examples attain the bound.

**Result.** Among **all** maps $G$ with $G^n=F$ that are differentiable at zero, for $n\ge2$, the smallest possible Lipschitz constant is
$$
 L_n = p^{1/n}\max(1,q/p).
$$
The root itself need not respect rotational symmetry. In particular a differentiable nonexpansive square root exists exactly for $q\le\sqrt p$. A continuous semigroup of nonexpansive maps differentiable at the equilibrium exists exactly for $q\le p$. For every $p,q$ there is a continuous nonexpansive semigroup if we drop the derivative requirement.

### Proof

$F$ is invertible and has the unique fixed point zero. Its root $G$ commutes with $F$, so $G(0)=0$. Let $D=G'(0)$. Then $D^n=pU$ and $D$ commutes with $U$. Define a radial homeomorphism
$$
 H(x)=(pU)^{-k} F^k(x)
$$
for any $k$ large enough to put the iterates inside radius $R$. This is independent of any further iterations, is the identity in the inner disk, and conjugates $F$ to $pU$. Its radial function is continuous and strictly increasing to infinity because the successive inverse iterates of $R$ are mapped to $p^{-k}R$.

In these coordinates $B=HGH^{-1}$ commutes with $pU$ and has derivative $D$ at zero. Then
$$
 B(y)=(pU)^{-k}B((pU)^k y)=Dy+o(1)
$$
as $k\to\infty$, since the shrinking and expanding norms exactly cancel on the linear term. Thus $B=D$ everywhere. There is a unit vector $e$ with $\|De\|=p^{1/n}$. The product of the two singular values is $|\det D|=p^{2/n}$ and the unit circle is connected. Along this ray the slope in norm near zero equals $p^{1/n}$. Just outside $R$, $H$ has radial slope $q/p$, and $DH$ on the ray still lands strictly inside radius $R$. There the inverse of $H$ is the identity, so the slope is $p^{1/n} q/p$. This gives the two lower bounds.

To attain them, set $T_t=H^{-1} p^t U_t H$ where $U_t$ rotates through $t\theta$. This is a continuous semigroup with $T_1=F$. On the annulus between the $(k-1)$st and $k$th inverse iterates of $R$, $H$ has radial slope $(q/p)^k$. For $0<t<1$, the new radius either stays in the same annulus or moves into the next inner one. Thus the two possible radial slopes of $T_t$ are $p^t$ and $p^t q/p$. In the central disk the slope is $p^t$. Apply the distance argument above. With $t=1/n$ this proves sharpness. Requiring all $n$ forces $q\le p$, which also suffices by composing full and fractional steps. No assertion of differentiability at the radius break is needed.

For example $p=1/4,q=7/8,R=1,\theta=0$ yields a uniform contraction of factor $7/8$. Every differentiable-at-rest square root expands somewhere by at least $7/4$. Even a root acting in a different set of angular coordinates faces this same bound.

### A stable semigroup with no smoothness requirement

Let $r_j=f^j(R)$ for all integers, using the inverse for negative indices. Interpolate these knots by straight lines, obtaining a strictly decreasing continuous bijection $A:\mathbb R\to(0,\infty)$. Set
$$
 g_t(r)=A(A^{-1}(r)+t),\quad g_t(0)=0.
$$
Since $f$ is affine between consecutive knots, $g_1=f$. The time maps compose exactly. The positive spacings $d_j=r_j-r_{j+1}$ satisfy $d_{j+1}/d_j=p$ inside and $q$ outside. They decrease with $j$. All radial slopes of $g_t$ for $t\ge0$ are ratios of a later spacing to an earlier one, hence at most one. Rotate by $t\theta$ as before. This proof includes arbitrarily small radii by continuity. At a fractional time the ratio $g_t(r)/r$ oscillates with phase even arbitrarily close to zero, so there need not be a derivative there. At $p=q$ the usual exponential extension is simpler.

One can compute the knots directly. For $j\ge0$, $r_j=Rp^j$. For $k\ge0$, $r_{-k}=R+B(q^{-k}-1)$ with $B=(1-p)R/(1-q)$. These formulas avoid iterating inward when a radius is far from the threshold. The regular extension $T_t$ can also be evaluated from the same knots. In the interval $[r_{j+1},r_j]$ replace straight interpolation at phase $s$ by $r_j-d_j(1-p^s)/(1-p)$. This parametrizes $H^{-1}(Rp^{j+s})$.

## Dropping exact subdivision instead

For a fractional interval $0\le t\le1$, [one-stage Gaussian collocation](implicit.md) solves $y+a F(y)=(1+a)x$ and returns $ax+(1-a)F(y)$, with $a=(1-t)/(1+t)$. At $t=0$ use the identity. For $t>0$ the solve is a contraction and the output is nonexpansive. In this model there is a direct solution, including the nonlinear branch.

Identify the plane with the complex numbers. Let $u=e^{i\theta}$, $w_s=|1+a s u|^2$, $D=((1+a)^2\|x\|^2-R^2 w_p)_+$ and $b=R(1+a(p+q)\cos\theta+a^2pq)>0$. The excess radius $d=(\|y\|-R)_+$ is
$$
 d=\frac{D}{b+\sqrt{b^2+w_q D}}.
$$
For the outer branch this follows from $|(1+apu)R+(1+aqu)d|^2=(1+a)^2\|x\|^2$. The inner branch has $D=d=0$. The effective scale is $v=(pR+qd)/(R+d)$ on either branch. Return
$$
 \frac{a+vu}{1+avu}\,x.
$$
This removes the repeated black-box calls. It does not give an exact semigroup. For longer times repeat the full learned step and apply the fractional formula to the remainder. Use exact repetition at integers.

## Meaning for a Transformer

Translate to a learned center, change orthogonal basis, process independent pairs and undo the change. Each stability guarantee applies to differences in the recurrent state under common fixed commands and context. An input-dependent center or basis may change between commands. A different attention history is outside this comparison. The root lower bound applies to a single plane. It does not exclude using extra hidden dimensions, changing coordinates and norms, or estimating an augmented physical state.

The argument uses standard linearization and conjugacy ideas. [Krassowska and Zdun](https://publi.math.unideb.hu/paper/1395/download/10_5486_PMD_2009_4418.pdf) study embeddings for commuting interval injections. [Stability for iterative roots of piecewise monotonic functions](https://link.springer.com/article/10.1186/s13660-015-0925-8) is related in subject. Perturbation of the root as its defining map changes is a different question from amplification of initial state at fixed parameters. The specific claim here is the sharp Lipschitz bound for the displayed radial map under differentiability at the fixed point. Priority remains open.
