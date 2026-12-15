# A sharp obstruction even for implicit changes of step size

14 December 2026. Working note. Start with one map $F$ and a fixed multiplier $m-1<t<m$, $m$ a positive integer. Hold the command and encoded context fixed. The [explicit construction](staged.md) attains local order $2m$ with $2m$ calls while preserving distances in the weak sense of nonexpansion. Could internal feedback, an exact implicit solve or more stages give higher order?

There is a scalar obstruction that only needs stability on linear tests. It also bounds the leading error **at** order $2m$. A discrete Gaussian collocation formula attains both bounds and gives a convergent fixed point for arbitrary nonlinear nonexpansive maps. Its convergence cost can be large. This note derives the results and places them alongside earlier methods. No priority claim.

## Polynomial sums

Use the polynomial sum $S_u f$ from the [explicit note](staged.md). Let $P_j$ be the monic version of its signed-square witness of degree $j$ at length $t$,
$$
 P_j(x)=\frac{j!}{\binom{2j}{j}}
 \Delta^j\left[\binom{x}{j}\binom{x-t}{j}\right],
 \qquad
 N_j(t)=S_t P_j^2=\frac{(j!)^2}{\binom{2j}{j}}\binom{t+j}{2j+1}.
$$
The same summation by parts gives $S_t[P_j f]=0$ for $\deg f<j$. In particular $N_0,\ldots,N_{m-1}$ are positive and $N_m$ is negative. The leading $m$ moments define a positive inner product on polynomials of degree less than $m$ by $S_t[fg]$.

## Scalar lower bound

Suppose that on $F(x)=z x$ the algorithm returns $H(z)x$. Require $H$ holomorphic on the open unit disk with $|H|\le1$, real on the real axis, and analytic near 1. This includes real explicit residual stages, and rational methods stable and without poles on the closed disk. Complex scalar tests are two-dimensional real rotations with damping. This condition excludes procedures that inspect a parametrization of the dynamics, separate conjugates, or choose different logarithm branches on different inputs.

Assume $H(z)=z^t+C(z-1)^{2m+1}+O((z-1)^{2m+2})$ near 1 using the local real branch. Then
$$
 \boxed{(-1)^m C\ \ge\ -\frac{\binom{t+m}{2m+1}}{\binom{2m}{m}}>0.}
\tag{1}
$$
Thus order $2m+1$ is impossible in this class. Order is tested, for instance, by $z=e^{-\epsilon}$ with $\epsilon\downarrow0$.

To see this, for real $a,b<0$ use the positive kernel
$$
 K(a,b)=\frac{H(e^a)H(e^b)-1}{e^{a+b}-1}.
$$
This is the [Schwarz–Pick kernel](https://www.math.wm.edu/~vladi/ot179.pdf) evaluated inside the disk. Take mixed differences of orders $i,j=0,\ldots,m$ on a grid of negative points $-h,-2h,\ldots,-(m+1)h$. Match derivative signs and divide by $h^{i+j}$. The resulting matrix is positive semidefinite by congruence. At these points, through total degree $2m$,
$$
 K(a,b)=\frac{e^{t(a+b)}-1}{e^{a+b}-1}
       +C\frac{a^{2m+1}+b^{2m+1}}{a+b}
       +O(h^{2m+1}).
$$
The first term has derivatives $S_t[x^{i+j}]$ at zero by the finite geometric sum identity extended polynomially. The second quotient is a homogeneous polynomial, affecting just the bottom right entry of the limit. Consequently
$$
 \left(S_t[x^{i+j}]\right)_{i,j=0}^m+
       (-1)^m C(m!)^2 e_m e_m^\top \succeq0.
$$
Apply this to the coefficient vector of the monic $P_m$. This proves (1). Equality holds if the kernel has rank at most $m$, since the upper left block is strictly positive definite and $P_m$ is orthogonal to lower degrees.

## The implicit construction

Build Gaussian quadrature of degree $2m-1$ at the $m$ zeros $c_i$ of $P_m$. For clarity, this uses a truncated positive moment problem. There is no positive measure representing the next moment. The Jacobi matrix has constant diagonal $(t-1)/2$ by reflection and off-diagonal
$$
 \sqrt{N_i(t)/N_{i-1}(t)}
 =\frac i2\sqrt{\frac{t^2-i^2}{4i^2-1}}\quad(1\le i<m).
$$
Indeed, multiplication by $x$ couples only neighboring orthogonal degrees and the degree itself. The three-term recurrence identifies the characteristic polynomials of the leading submatrices with the monic $P_i$. The off-diagonal entries are positive, so the symmetric matrix has simple real eigenvalues. Also $P_i(t)=i!\binom{t+i}i/\binom{2i}i>0$ directly from the forward difference. Hence $tI-J$ is positive definite by leading principal minors. Reflection gives $-1<c_i<t$.

Take $b_i=S_t\ell_i$ with $\ell_i$ the cardinal polynomials on the nodes. Dividing a polynomial of degree at most $2m-1$ by $P_m$ proves exactness by orthogonality. Thus $b_i=S_t\ell_i^2>0$. Equivalently $b_i$ is $t$ times the squared first component of normalized eigenvector $i$, from the spectral theorem applied to degrees below $m$.

Seek a vector polynomial $p$ of degree at most $m$ satisfying
$$
 p(0)=x,\qquad p(c_i+1)=F(p(c_i)).
\tag{2}
$$
Return $p(t)$. One iteration interpolates through the initial value and $m$ mapped values at $c_i+1$, then evaluates at the $c_i$. All $m$ calls use the same network and can be batched. At a solution, $\Delta p$ has degree at most $m-1$, so the implicit residual coefficient matrix is $A_{ij}=S_{c_i}\ell_j$.

## Existence, uniqueness and cost

Let $v$ be the difference of two interpolating polynomials for the same $x$ and let $H_0(s)=\|v(s)\|^2$. Then $v(0)=0$. Put $a=\|[s^m]v\|^2$ and $L=S_{t+1}H_0$. By orthogonality at length $t+1$, $L\ge aN_m(t+1)$ and $L>0$ for nonzero $v$. For any polynomial $g$ of degree at most $2m$, the quadrature error is its leading degree-$2m$ coefficient times $N_m(t)$ by subtracting a multiple of $P_m^2$.

Set $w_i=b_i(t-c_i)>0$. Summation by parts and that error formula give
$$
 \sum_i w_i\,\Delta H_0(c_i)= L + 2m aN_m(t),
 \qquad
 \sum_i b_i H_0(c_i+1)= L-aN_m(t).
$$
For the first identity use $S_t[(t-s)\Delta H_0]=S_{t+1}H_0$ when $H_0(0)=0$. The coefficient of degree $2m$ in the summand is $-2ma$. The second identity uses $S_t H_0(\cdot+1)=L$. Write
$$
 \alpha=\frac{-N_m(t)}{N_m(t+1)}=\frac{m-t}{t+m+1}.
$$
Since $t-c_i<t+1$, for nonzero $v$,
$$
 \frac{\sum_i w_i\Delta H_0(c_i)}{\sum_i w_i H_0(c_i+1)}
 \ge \frac{1-2m\alpha}{(t+1)(1+\alpha)}
 =\frac{t-m+1}{t+1}.
$$
Therefore interpolation from the $c_i+1$ back to the $c_i$ with fixed initial value is a contraction in the weighted product norm with factor at most $\gamma=\sqrt{m/(t+1)}<1$. The componentwise $F$ is nonexpansive in this norm. Banach's theorem now gives a unique solution of (2), even for nonsmooth nonexpansive $F$. For an iterate $X$ of the stage states the norm error is bounded by the fixed point residual divided by $1-\gamma$. This can deteriorate near the lower integer. Exact integer multipliers use ordinary repeated application.

## Stability and accuracy

For different initial states, write $v$ for the difference of the two **solutions**. Exact quadrature of the degree-$2m-1$ difference of squared norms gives
$$
 \|v(t)\|^2-\|v(0)\|^2=
 \sum_i b_i\{\|F(p(c_i))-F(\tilde p(c_i))\|^2-\|v(c_i)\|^2\}\le0.
$$
For isometries there is equality. A prematurely stopped solve has a residual and needs its own error accounting.

For smooth short flows, the stage polynomial is locally well defined near the identity by the implicit function theorem in residual form. The stage summation identity (1) and quadrature identity (2) in [the explicit note](staged.md) hold with the same degrees. The stability matrix $B+BA+A^\top B-bb^\top$ is zero by the telescoping product identity on polynomials below degree $m$ interpolating arbitrary stage data. Thus the adjoint identity and the weighted error proof there apply. Replace the finite inverse expansion by its Taylor truncation through the required order, valid since the residual derivative is $O(\epsilon)$. This proves order $2m$ for nonlinear flows.

Finally on the scalar test, the fixed point solves a linear system and the transfer is rational of type at most $(m,m)$, analytic in a neighborhood of the closed disk by contraction. Applying the same telescoping argument to the product of stage polynomials at two real multipliers $z,q$ with initial value one gives
$$
 \frac{H(z)H(q)-1}{z q-1}=\sum_i b_i p_z(c_i)p_q(c_i).
$$
This kernel has rank at most $m$, proving equality in (1). At $|z|=1$ the response has unit modulus. This rational scalar response is the unique type-$(m,m)$ Padé approximation with this order, since the cross-multiplied difference would have degree at most $2m$ and a zero of order at least $2m+1$.

## Context and limits

[Thiran's maximally flat delay filter](https://doi.org/10.1109/TCT.1971.1083363) is an established scalar allpass construction. [Smith gives the coefficients](https://www.dsprelated.com/freebooks/pasp/Thiran_Allpass_Interpolators.html) with $z^{-1}$ playing the role of our one-step multiplier. [Calvo, Jay, Montijano and Rández](https://link.springer.com/article/10.1007/s00211-004-0518-9) treat multi-revolution Runge–Kutta methods, including high-order orthogonal polynomial methods for integer map powers. The [boundary interpolation theory](https://www.math.wm.edu/~vladi/ot179.pdf) for Schur functions supplies the matrix positivity behind the obstruction. The specific issues here are noninteger powers, the quantitative leading error and the uniform fixed point argument for nonlinear maps.

The order statement does not control learned-map error, estimates on unseen systems, or numerical conditioning for unbounded $m$. The nonlinear solver can need many more calls than the explicit construction. An exact logarithm of a known rotation can outperform both when a branch is known. The disk hypothesis and nonexpansivity of the underlying transition must be checked. No such guarantee is asserted for generic gated RNNs.
