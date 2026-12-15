# Accurate fractional steps that preserve a distance bound

14 December 2026. Working mathematical note. [Empirical design](offgrid_protocol.md) · [Rational coefficients](../offgrid/tableau.py) · [Floating-point implementation](../offgrid/__init__.py) · [Independent checks](../scripts/check_tableau.py)

## Question and result

A recurrent network has learned a map $F$ at one command duration. We may call it more than once under the same encoded command. How accurately can we predict its action at a new duration, subject to preserving a basic stability property? Call a map **nonexpansive** if the distance between any two outputs never exceeds the Euclidean distance between the inputs.

The problem has two separate requirements.

* For every nonexpansive $F$, the constructed map must be nonexpansive. The input command and context are the same for both states.
* When $F$ is the exact one-step flow $\phi_\epsilon$ of any sufficiently smooth autonomous differential equation, the error compared with $\phi_{t\epsilon}$ must be $O(\epsilon^{p+1})$ for fixed multiplier $t$. This defines local order $p$. Accuracy here concerns the interpolation error for an exact short map. A trained network can introduce additional error.

Use a fixed, finite explicit Runge–Kutta formula applied to the one-step residual $D=F-I$. Coefficients can depend on $t$. They are independent of $F$, state, dimension and $\epsilon$.

**Theorem.** For $m-1<t<m$, $m$ a positive integer, the greatest possible order in this class is $2m$. That order is attained using $2m$ calls and requires at least that many calls. The same construction gives order at least $2m$ and preserves nonexpansivity throughout $[m-1,m+1]$. At positive integer multipliers, exact repetition is simpler.

| Requested duration | Best local order in the class | Minimum calls at that order |
| --- | ---: | ---: |
| 0.5 | 2 | 2 |
| 1.5 | 4 | 4 |
| 2.5 | 6 | 6 |
| 3.5 | 8 | 8 |

The first two cases have short [closed formulas](offgrid_protocol.md). The construction can use negative internal coefficients. The guarantee is for the final output. No subdivision identity, exact fractional iterate, accuracy for arbitrary nonexpansive functions or stability of an unconstrained GRU follows. A physical time model can also have a continuous symmetry or [an alias](aliasing.md) that the samples cannot resolve.

## The two-call idea

Set $z=x+(t-1)D(x)$ and $S_t(x)=x+\frac{t}{2}[D(x)+D(z)]$. Let $d,e$ denote the two differences of residuals when starting at $x,y$, and let $w=y+(t-1)D(y)$. Direct expansion gives
$$
\begin{aligned}
\|S_t(x)-S_t(y)\|^2-\|x-y\|^2
&=\tfrac t2\big(\|F(x)-F(y)\|^2-\|x-y\|^2\\
&\quad +\|F(z)-F(w)\|^2-\|z-w\|^2\big)
-\tfrac{t(2-t)}4\|d-e\|^2 .
\end{aligned}
$$
For $0\le t\le 2$ and nonexpansive $F$, every contribution is nonpositive. At $t=0,1,2$ the rule gives $x,F(x),F(F(x))$ exactly. For affine $F$ it is exactly the [ordinary quadratic interpolation](fractional.md). It uses a different second evaluation on nonlinear cells.

**Why evaluating only consecutive iterates is limiting.** For fixed real weights, $\sum_{i=0}^s w_i F^i$ is nonexpansive for every nonexpansive map precisely when $\sum_i |w_i|\le 1$. Sufficiency follows from the triangle inequality. For necessity take a scalar orbit $x_i=2^{-i}$, with $F(x_i)=x_{i+1}$. The distances between this finite set of images are strictly smaller than between their preimages. Assign slopes $+1$ or $-1$ independently in sufficiently small disjoint intervals around $x_i$ and join their ends linearly, extending constantly outside. This is globally 1-Lipschitz. The signs of the successive products of slopes at $x_0$ are arbitrary after the initial $+1$. Choose them to align all terms in the derivative of the weighted sum, giving magnitude $\sum_i|w_i|$.

Order two applied to the scalar decay flow requires $\sum w_i=1$, $\sum iw_i=t$, $\sum i^2w_i=t^2$. Nonexpansivity forces nonnegative weights, so the last two equalities would give zero variance on an integer support with noninteger mean. The internal query at $z$ escapes this restriction.

## The general construction

Let $n=2m$. Use the convention
$$
X_i=x+\sum_{j<i} A_{ij} D(X_j),\quad
P_t(x)=x+\sum_{i=0}^{n-1} b_i D(X_i),\qquad c=A\mathbf1 .
$$
For a polynomial $f$, write $S_u f$ for the polynomial in $u$ agreeing with $\sum_{j=0}^{u-1} f(j)$ at nonnegative integers. It exists since $S_u\binom{\cdot}{k}=\binom{u}{k+1}$, with binomials interpreted as falling factorial polynomials. Use nodes
$$
c=(0,1,\ldots,m-1,\ t-m,t-m+1,\ldots,t-1).
$$

Set
$$
p_j=\frac{\binom{t}{j}\binom{2m-t}{m-j}}{\binom{2m}{m}},
\quad j=0,\ldots,m,\qquad
b_i=\sum_{j=i+1}^m p_j \quad (0\le i<m),\qquad b_{n-1-i}=b_i .
$$
The $p_j$ sum to one by Vandermonde convolution. They are nonnegative on the specified interval since both $t$ and $2m-t$ are at least $m-1$. Thus the first half of $b$ decreases weakly from at most one to at least zero.

For the first $m$ rows, put ones below the diagonal. For $m\le j<i<n$ put $A_{ij}=b_j/b_i$. If $t=m-1$ the first of the right weights is zero, but its row has no earlier right coefficients. No division by zero occurs. Complete the remaining lower-left block to give
$$
(A f(c))_i=S_{c_i} f \quad\text{for every polynomial of degree below }m .
\tag{1}
$$
This is a nonsingular interpolation problem on the $m$ distinct left nodes. The code uses their cardinal polynomials. Relation (1) for the constant function verifies $A\mathbf1=c$.

### Quadrature

For $f$ of degree below $2m$,
$$
\sum_i b_i f(c_i)=S_t f .
\tag{2}
$$
Here is one reason the weights have this form. Let $J$ have probabilities $p_j$. The left side is $\mathbb E[S_J f+S_t f-S_{t-J} f]$. When $t$ is an integer from 0 to $2m$, $J$ counts marked elements in half of a uniformly split set of $2m$ objects of which $t$ are marked. The other half gives $t-J$ with the same law. This suffices also at noninteger $t$. For each $k\le 2m$,
$$
\mathbb E\binom Jk=\binom tk\binom{2m-k}{m-k}/\binom{2m}m
$$
for $k\le m$ by counting subsets, with zero on the left for $k>m$. The polynomial identity follows directly by Vandermonde, or by interpolation at the integers. Consequently the moments of $J$ and $t-J$ through degree $2m$ are polynomials in $t$ of degree at most the moment order. Equality at $2m+1$ integers proves equality everywhere. Apply this to $S_J f$.

### Stability

Put $B=\operatorname{diag}(b)$ and $M=B+BA+A^\top B-bb^\top$. For two trajectories let $v_i$ be the difference of stage states and $d_i$ the difference of their residuals. Expanding the squared distance gives
$$
\|\Delta P_t\|^2-\|\Delta x\|^2
=\sum_i b_i\big(\|v_i+d_i\|^2-\|v_i\|^2\big)
-\sum_{ij} M_{ij}\langle d_i,d_j\rangle .
\tag{3}
$$
It remains to prove $M\succeq0$.

For any polynomial $f$ of degree below $m$, define $Tf(s)=S_t f-S_{s+1} f$. On the right half of the nodes $(A^\top B f(c))_i=b_i Tf(c_i)$ by summing the consecutive nodes to its right. Using (1) gives zero on the right half of $M f(c)$. Further, for any two polynomials $f,g$ of degree below $m$,
$$
f(c)^\top M g(c)=
S_t[f g + f S_\cdot g + g S_\cdot f] - (S_t f)(S_t g)=0 .
$$
Equation (2) applies to degree at most $2m-1$. The last equality is the telescoping product rule for finite sums. Since $f$ can interpolate arbitrary values on the left half, this proves $M g(c)=0$ everywhere. It also proves the adjoint identity
$$
A^\top B g(c)= B (Tg)(c),\qquad \deg g <m .
\tag{4}
$$

To evaluate any quadratic form of $M$, subtract a polynomial vector of degree below $m$ that interpolates the right half of its argument. Only the upper-left $m\times m$ block matters. Its entries are $b_{\max(i,j)}-b_i b_j$. This is the covariance matrix of the indicators $\mathbf 1\{J>i\}$. It is positive semidefinite. Equation (3) proves nonexpansivity.

### Order

Fix a smooth flow and put $U(s)=\phi_{s\epsilon}(x)$, $D=\phi_\epsilon-I$. Work to finite Taylor order as $\epsilon$ tends to zero with $t$ fixed. In $U(s)$ the coefficient at degree $k$ in $\epsilon$ is a polynomial in $s$ of degree at most $k$. In $D(U(s))=U(s+1)-U(s)$ it has degree at most $k-1$. The same degree bound holds for the coefficient in $D'(U(s))$ since $D'$ starts at order one. The smooth flow needs to exist locally on both sides of the initial point for the negative internal node.

Write $R_i=x+(A D(U(c)))_i-U(c_i)$. From (1), $R=O(\epsilon^{m+1})$. For any polynomial $g$ of degree $d<m$ one has the stronger weighted cancellation
$$
g(c)^\top B R=O(\epsilon^{2m-d}).
\tag{5}
$$
Indeed, at degree $k$ in $U$ write its polynomial as $u(s)$. Use (4) to move $A$ onto $g$. Equation (2) integrates both products exactly for $k+d\le2m-1$. The identity
$$
S_t[(Tg)(s)\{u(s+1)-u(s)\}]=S_t[g(s)\{u(s)-u(0)\}]
$$
follows by exchanging finite sums at integer $t$ and extending polynomially. This proves (5) componentwise.

With $E_i=X_i-U(c_i)$ and $L$ the block diagonal of $D'(U(c_i))$, explicitness gives $E=O(\epsilon^{m+1})$ and Taylor expansion gives $E=R+A L E+O(\epsilon^{2m+3})$. The result computed using the exact stage values already has error $O(\epsilon^{2m+1})$ by (2). The remaining terms through order $2m$ come from the finite series $b^\top L\sum_{j\ge0}(A L)^j R$. In a term of total degree $q$ from the $L$ factors, $q\ge m+1$ already suffices by the size of $R$. For $q\le m$, move the $A$ factors from left to right using (4), starting from $b^\top=\mathbf1^\top B$. Each $L$ coefficient of degree $k$ adds at most $k-1$ to the degree in $c$. Each adjoint summation adds at most one. Thus the resulting polynomial multiplying $B R$ has degree at most $q-1$. Equation (5) gives a total order of at least $q+2m-(q-1)=2m+1$. This proves the accuracy claim.

## Why additional calls cannot increase order below the next integer

Consider any finite explicit formula of the same residual form. There are three steps.

1. **Universal nonexpansivity forces nonnegative total weight at each distinct node.** In one dimension apply the formula from zero to $F_\rho(y)=1+(1-\rho)y$ with $\rho$ positive and small. The stage states approach $c_i$. Stages from distinct node groups are therefore separated. At the finitely many actual stage states preserve the map values, assigning derivatives $1-\delta$ in one chosen group and 1 elsewhere. This is possible for $0<\delta<1$ since the original finite data have strict distance slack. Use small affine neighborhoods and linear joins, treating coincident states once. Stage values stay fixed. Stage derivatives with respect to the initial state are $1+O(\delta)$ by explicitness. The derivative of the output is $1-\delta\sum_{i\text{ in group}} b_i+O(\delta^2)$. A negative group weight would violate nonexpansivity.

2. **Order $p$ requires (2) through degree $p-1$ for these nodes and weights.** Apply the formula at zero to the exact flow of $\dot x=1$, $\dot y=(k+1)x^k$. Its stages in the first coordinate are $\epsilon c_i$. Matching the second coordinate through order $k+1\le p$ requires $\sum b_i[(c_i+1)^{k+1}-c_i^{k+1}]=t^{k+1}$. These forward differences span the required polynomial space.

3. **A square has a negative polynomial sum.** Put $Q(x)=\Delta^m[\binom{x}{m}\binom{x-t}{m}]$, where $\Delta f(x)=f(x+1)-f(x)$. It is a degree $m$ polynomial and
$$
S_t[Q^2]=\binom{2m}{m}\binom{t+m}{2m+1}.
$$
To see this, take integer $t\ge m$. The expression inside the brackets defining $Q$ vanishes at the first $m$ integers and at $t$ through $t+m-1$. Move the $m$ forward differences by summation by parts onto the other copy of $Q$. Its $m$th backward difference is the constant $\binom{2m}{m}$ by its leading coefficient. The sign cancels that of $\binom{x-t}{m}$. The remaining sum is $\sum_{x=0}^{t-1}\binom{x}{m}\binom{t+m-1-x}{m}=\binom{t+m}{2m+1}$ by convolution. Extend polynomially to real $t$.

For $m-1<t<m$ the last displayed quantity is negative, since precisely one factor in the last falling factorial is negative. A nonnegative combination of values of $Q^2$ cannot give this sum. Thus $p\le2m$, irrespective of the number of stages. Finally, on a scalar linear flow the update from $s$ calls is a polynomial of degree at most $s$ in $z=e^{-\epsilon}-1$. The target $(1+z)^t$ has nonzero coefficient at every degree for noninteger positive $t$. Hence $p\le s$. This proves both bounds.

## Prior work and checks

[Calvo, Jay, Montijano and Rández (2004)](https://link.springer.com/article/10.1007/s00211-004-0518-9) developed multi-revolution Runge–Kutta formulas for approximating powers of near-identity maps, including order conditions, simplifying assumptions and orthogonal polynomial constructions. That is the immediate mathematical precedent. [Sanz-Serna and Zygalakis, §2](https://arxiv.org/pdf/1909.09971) give a related matrix condition and squared-distance identity for contractivity, with credit to Dahlquist and Jeltsch. [Gelfreich and Vieiro](https://arxiv.org/abs/1711.01983) use interpolating vector fields for near-identity maps. Neither the use of residual stages nor the matrix test alone is a novelty claim. The question to compare with prior work is the sharp order at a **noninteger** multiplier under universal nonexpansivity and the explicit attaining family. Priority remains unverified.

The [exact checker](../scripts/check_tableau.py) verifies the quadrature, stage identities, stability kernel, signed square and all rooted-tree conditions at two rational multipliers per order through 12. The target coefficients come from repeated integer application, then interpolation of the tree weights. [Counts by degree](../results/sweeps/tableau/orders.csv) cover 18,530 comparisons. The [PyTorch tests](../tests/test_offgrid.py) also compare outputs and gradients, direct nonlinear evaluation, affine agreement and errors against a closed-form smooth flow. Finite checks complement the proof.
