# Smooth contractions can require arbitrarily large gains at half time

14 December 2026. These examples address two limitations of the [piecewise linear radial result](roots.md). Its corners could be responsible for the obstruction. Its lower bound also assumed differentiability of the root. Here we remove those limitations. All claims refer to a fixed map with no unknown parameter.

## An unbounded cost for exact subdivision

There exists a smooth increasing bijection $F:\mathbb R\to\mathbb R$ with
$$
 1/16 < F'(x) < 4/5
$$
everywhere, with smooth iterative square roots, and with **no globally Lipschitz square root**. On a compact interval the same construction gives a family of smooth contractions with the same derivative bounds whose best possible half-step Lipschitz constant diverges. The latter assertion even allows nondifferentiable roots.

### Construction

Fix $b=3/2$. For $\beta>0$ let $T_\beta$ be the unique increasing real lift of
$$
 \tan(\pi T_\beta(u))=\beta\tan(\pi u)
$$
that fixes all integers and half-integers, with the equality at poles interpreted by continuity. Equivalently take the continuous argument of $\cos(\pi u)+i\beta\sin(\pi u)$ divided by $\pi$, starting with zero. The lift satisfies
$$
 T_\beta(u+1)=T_\beta(u)+1,\quad
 T_\beta T_\eta=T_{\beta\eta},\quad
 \partial_u T_\beta=\frac{\beta}{\cos^2(\pi u)+\beta^2\sin^2(\pi u)},\quad
 \partial_{\log\beta}T_\beta=\frac{\sin(2\pi T_\beta(u))}{2\pi}.
$$
These identities follow by differentiating or composing the tangent relation.

Let $w$ be a smooth cutoff equal to one on $[0,\infty)$ and zero on $(-\infty,-3]$, increasing weakly with $0\le w'\le1$. For instance convolve the piecewise linear ramp from $-2$ to $-1$ with a nonnegative smooth unit-mass kernel supported in $[-1,1]$. Set
$$
 F(x)=4^{T_{b^{w(u)}}(u)-1}\quad(x>0,\ u=\log_4 x),\qquad
 F(x)=x/4\quad(x\le0).
$$
The positive branch equals $x/4$ near zero. Everywhere on that branch $|T_\beta(u)-u|\le1/2$, so $1/8\le F(x)/x\le1/2$. In the derivative this ratio is multiplied by a factor between $b^{-1}-(\log b)/(2\pi)$ and $b+(\log b)/(2\pi)$. This gives the claimed bounds. An increasing smooth conjugacy with $x\mapsto x/4$ is $H(x)=4^k F^k(x)$ for any sufficiently large $k$. Locally a single $k$ suffices, and the defining expressions agree wherever both apply. The derivative is positive and the map is onto since the inverse iterates of any nonzero point tend to infinity in magnitude. Thus $H^{-1}(H(x)/2)$ is a smooth square root.

### Lower bound without differentiating the root

Put $x=4^K$, $K\ge1$. Write $a=1/16$. If a root $G$ is globally $L$-Lipschitz, take $L\ge1$ by enlarging a smaller bound. On $[0,4^K]$ the same proof applies to any Lipschitz self-map root of the restriction. We have
$$
 (a/L)|v-z|\le |G(v)-G(z)|\le L|v-z|
$$
by applying the upper bound a second time. Consequently $G$ is strictly monotone. It fixes zero by commutation with $F$ and uniqueness of the fixed point.

Write $y=G(x)$. In the increasing case $x>y>x/4$ by $G^2(x)=x/4$. The two gaps $x-y$ and $y-x/4$ sum to $3x/4$, and the ratio of the second to the first belongs to $[a/L,L]$. Thus each is at least $3ax/(8L)$. Write $y=4^{K-1+s}$ with $0<s<1$. Since the derivative of $4^{s-1}$ on $[0,1]$ is at most $\log 4$,
$$
 \sin(\pi s)\ge 2\min(s,1-s)\ge c/L,\qquad c=\frac{3a}{4\log 4}.
$$
Every input to the first $K$ applications of $F$ from $x$ or $y$ has nonnegative log coordinate. Hence the lifted formula composes exactly. Its derivatives give
$$
 (F^K)'(x)=(b/4)^K,\qquad
 \frac{(F^K)'(y)}{(F^K)'(x)}
 =\frac{4^{T_{b^K}(s)-s}}{1+(b^{2K}-1)\sin^2(\pi s)}
 \le \frac{2}{1+(b^{2K}-1)c^2/L^2}.
$$
For $v$ approaching $x$ from below, use commutation and both Lipschitz estimates to get
$$
 (a/L)|F^K(x)-F^K(v)|
 \le |F^K(G(x))-F^K(G(v))|.
$$
Divide by $x-v$ and pass to the limit using the upper Lipschitz bound for $G$. This proves $(a/L)(F^K)'(x)\le L(F^K)'(y)$ without any derivative of $G$. Combining the two estimates gives
$$
 L^4\ge (a c^2/2)(b^{2K}-1).
$$
This diverges. For a decreasing root on the real line, $y<0$ and $(F^K)'(y)=4^{-K}$. The same estimate yields $L^2\ge a b^K$. Thus neither orientation permits a finite global bound.

For a compact example use $x\mapsto 4^{-K}F(4^K x)$ on $[0,1]$. Rescaling preserves both the derivative bounds and any Lipschitz constant for the root. The examples depend on $K$. Their higher derivatives are not uniformly bounded. There is no claim that a single smooth contraction on a compact interval with derivative bounded strictly between zero and one has no Lipschitz root. The dynamic range required by this construction is large.

## The radial obstruction persists after smoothing

Let $0<p<q<1$ and replace the corner of $f$ in [the radial example](roots.md) by an increasing smooth transition of its derivative from $p$ to $q$ over $[R,R+\eta]$. Keep $f(0)=0$. Then $f$ is convex, $f(r)=pr$ up to $R$, and it is affine with slope $q$ above $R+\eta$. For a specified $n\ge2$ choose $\eta$ so $pR+q\eta<p^{1-1/n}R$. The regular root has sharp Lipschitz constant $q p^{1/n-1}$ even in this smooth class.

For the lower bound use the same conjugacy $H$ and direction $e$ as in the earlier proof. Just beyond $R+\eta$, $f(r)<p^{1-1/n}R$ and $H$ has radial slope $q/p$. Multiplication by $p^{1/n}$ lands in the inner disk. For the matching upper bound write the regular radial time map as $g_t$, $0<t<1$. For $k$ large enough that both iterates are inside the disk,
$$
 g_t'(r)=p^t\prod_{j=0}^{k-1}\frac{f'(f^j(r))}{f'(f^j(g_t(r)))}.
$$
Since $g_t(r)\ge f(r)$, the product is bounded by $f'(r)/p$ by convexity and telescoping. This gives the matching upper bound at $t=1/n$.

## Scope

All results concern unchanged state spaces and exact subdivision. [The separate finite witness](root_floor.md) controls approximation with a fixed Lipschitz budget. [The literature on iterative roots](https://arxiv.org/abs/2105.02171) covers many existence and nonexistence questions without this quantitative requirement. No priority claim is made.
