# A fractional prediction law with partial resets

15 December 2026. Research draft. [Setup and linear bound](switch_partial.md) · [Scalar case](switch_scalar.md)

Take odd real dimension $d$, $2\le k<d$ observed start directions, orthogonal evolution and $N=2d-k$. Assume the training orders contain every reduced subsequence of length $N$. Write $H\ge1$ for the test horizon. Consider the **slow-motion class** in which all rates have norm bounded by $M/H$. This is the scale used by the worst examples in the [full-reset result](switch_orders.md). The trajectories can still turn through a fixed angle in testing. Training time remains bounded as $H$ grows.

**Theorem.** On this class the worst RMS prediction difference subject to training distance at most $\delta$ is
$$
 \asymp \min\big\{1,\ H^N\delta,\ (H^{N-1}\delta)^{2/3}\big\}.             \tag{1}
$$
It has three ranges. For $\delta\le H^{-(N+2)}$ the linear power is sharp. The middle term with exponent $2/3$ in the measurement error takes over until $\delta=H^{-(N-1)}$. Above that level the worst test error is order one. For $s$ independent scalar noisy training responses replace $\delta$ by $1/\sqrt{s}$ under the [earlier noise assumptions](switch_orders.md#from-observations-to-the-rate).

The lower bound therefore holds for the larger fixed-rate class as well. A [separate argument](switch_multiscale.md) proves the matching fractional upper bound for that class. A second consequence for **arbitrary bounded rates** is that reduced coverage through $N-1$ already suffices for exact identification in these odd dimensions.

## A matrix inequality

Let $B_a$ be the direct sum of two $d$-dimensional real skew matrices with norm at most one. Let $D=[P,-P]/\sqrt2$ have $k$ orthonormal rows, $J=\operatorname{diag}(I_d,-I_d)$, and $\|z\|\le\sqrt2$. Thus $J$ commutes with every $B_a$ and $D J D^\top=0$. For the products put $m_i=\max_{|w|\le i}\|D B_w z\|$. We claim
$$
 m_N\le C\left(\sqrt{m_{N-2}}+m_{N-1}^{2/3}\right).                    \tag{2}
$$

### Why a single linear combination suffices

Suppose (2) fails. Take a sequence with $m_N>0$ and right side divided by $m_N$ tending to zero, omitting the unknown constant. In particular $m_{N-1}=o(m_N)$. Write $Q=I-D^\top D$. In every product through degree $N$ insert $Q$ immediately before every factor as read from the sensor, including before the first multiplication. Equivalently replace each positive-degree moment by
$$
 D B_{a_1} Q B_{a_2} Q\cdots B_{a_j} Qz.
$$
The error is at most $j m_{N-1}$ by telescoping, keeping the suffix after each replacement unprojected in the corresponding error term. These are now moments of a system on the $N$-dimensional kernel of $D$, with generators $Q B_a Q$, initial column $Qz$ and stacked output rows from $D B_a Q$. The output index includes the first letter. The moment length drops by one.

Divide by $m_N$. The new moments through length $N-1$ are bounded and those through $N-2$ go to zero. The [finite-length bound](switch_scalar.md#first-reduce-to-products), applied row by row, bounds them through $2N-2$. Pass to a convergent subsequence. The limiting tensor in length $N-1$ is nonzero. Its $N$ flattenings have total rank at most $N$ by the triangular Hankel minor in the [scalar argument](switch_scalar.md#a-lost-degree-from-a-rank-constraint), including the output index on the row side throughout. Thus after fixing some output coordinate in $\mathbb R^k$ the original degree-$N$ limiting tensor is a nonzero product of $N$ linear forms. It is nonzero on some common vector of letter coefficients $\lambda$ with $\sum_a|\lambda_a|\le1$. For $B=\sum_a\lambda_a B_a$ we therefore have $\|D B^N z\|\gtrsim m_N$, whereas its earlier moments are bounded by the corresponding $m_j$. It suffices to prove (2) for this single skew matrix.

### The last direction

Write $a=m_{N-2}$, $b=m_{N-1}$ and $e=\|D B^N z\|$. We may assume $e/b$ arbitrarily large, with $b=0$ permitted. Form the [scaled list](switch_orders.md#propagation-without-an-inverse-condition-number) for this single matrix, using vectors $b_i$ and scales $s_i$. Skew symmetry gives a tridiagonal matrix with positive subdiagonal entries $c_i=s_{i+1}/s_i\le1$. Indeed multiplying the latest vector has no component on vectors more than one step earlier. All previous columns are already spanned. The list must reach $N+1$ and $s_{N+1}\gtrsim e$. Otherwise the scaled-coordinate expansion of $B^N z$ gives only $O(b+s_{N+1})$, taking a missing scale to be zero. The contributions up to column $N$ are $O(b)$, and the last coefficient in unscaled units is exactly $s_{N+1}$.

Let $F$ be the first $N$ directions and $W=F^\perp$, of dimension $k$. The row space of $D$ is the graph of a map $X:W\to F$. To see this, its projection onto $F$ has norm at most $C b/s_N=o(1)$ by the scaled moment bound on each column. Its projection onto $W$ thus has a bounded inverse. The individual rows of the graph satisfy
$$
 \|X_{1:N-1}\|\le C a/s_{N-1},\qquad
 \|X_N\|\le C b/s_N .
$$
Here the first norm is on all but the final row. Write $K=J_{WW}$ for the compression of $J$ and $v$ for the projection of $J b_N$ onto $W$. The graph is totally isotropic for $J$, so expansion gives
$$
 \|K\|\le C\left(a/s_{N-1}+(b/s_N)\|v\|+(b/s_N)^2\right).                \tag{3}
$$
The only coupling between $W$ and $F$ in $B$ is from $b_N$ to $u=b_{N+1}$ with coefficient $c_N$. The $W,W$ block of $BJ=JB$ gives, up to sign,
$$
 c_N(uv^\top+vu^\top)= K B_{WW}-B_{WW} K .
$$
Applying the matrix on the left to $u$ shows $c_N\|v\|\le2\|K\|$. In (3) absorb the middle term since $b/(s_N c_N)=b/s_{N+1}=o(1)$.

Odd dimension enters in the opposite inequality. Each skew block has a kernel, so choose a unit $p$ in $\ker B$ perpendicular to $z$. Then $p\in W$ by the power construction. Also $Jp\in\ker B$, with projection on $W$ of norm at most $\|K\|$. On $F$ the least singular value of $B:F\to\mathbb R^{2d}$ is at least $s_{N+1}/s_1$. Indeed the minor with rows $2,\ldots,N+1$ is triangular with determinant $\prod_{i=1}^N c_i$ and all its singular values are at most one. If $\|K\|\le1/2$, applying $B$ to the two projections of $Jp$ gives $s_{N+1}\lesssim\|K\|$. For larger $\|K\|$ this bound is immediate. Thus
$$
 e\lesssim s_{N+1}\lesssim a/s_{N+1}+(b/s_{N+1})^2.
$$
This proves (2), including the case $a=b=0$. The commutator in this argument works for either parity of $k$.

## From the inequality to prediction

For fixed bounded rates and coverage only through $N-1$, zero training discrepancy implies zero product discrepancies through $N-1$. Normalize the tuple by $\max(1,M)$ and apply (2). The [partial-reset proof](switch_partial.md#the-linear-bound) then gives agreement at every horizon. The same proof yields the possibly loose bound $C H^N\sqrt{\delta}$ for $0<\delta\le1$.

For (1) use $B_a$ equal to the original direct-sum generator times $H/\max(1,M)$. The normalized elapsed horizon is at most $\max(1,M)$. The [derivative estimate](switch_orders.md#why-coverage-gives-quantitative-control-of-derivatives) gives $m_j\le C H^j\delta$ through $N$. Put $x=H^{N-1}\delta$. Bound the output at this fixed normalized horizon by $C m_N$ using the partial-reset proof. With (2), the linear estimate and bounded outputs, this is at most
$$
 C\min\{1,Hx,\sqrt{x/H}+x^{2/3}\}.
$$
If $x\ge H^{-3}$ the square root is at most $x^{2/3}$. Below that scale use $Hx$. For the statistical upper bound use the fixed partition estimator, restricting its model fit to the stated rate bound. The bound on training mean squared discrepancy and Jensen's inequality give all three upper estimates.

## A family attaining the fractional range

Set $m=d-1$, even. Choose $m$ distinct squared rates $\lambda_i\in(0,M^2)$ and $p(t)=\prod_i(t-\lambda_i)$. Use the abbreviation
$$
 S(f)=\sum_i f(\lambda_i)/p'(\lambda_i),\qquad s_0=S(t^{-1})=-1/p(0).
$$
Interpolation gives $S(t^j)=0$ for $0\le j\le m-2$ and $S(t^{m-1})=1$. Use one rotation plane per rate with orthonormal axes $e_i,f_i$, $B e_i=\sqrt{\lambda_i}f_i$, $B f_i=-\sqrt{\lambda_i}e_i$. Let $J$ act on the plane by $\sigma_i=\operatorname{sign}p'(\lambda_i)$. On the remaining two stationary axes $a,b$ take
$$
 J=\begin{pmatrix}-\alpha&c\\ c&\alpha\end{pmatrix},\qquad
 c=\sqrt{1-\alpha^2}
$$
for small $\alpha>0$. This symmetric involution gives two systems of dimension $d$ and commutes with $B$.

Let $\ell_i(t)$ be the Lagrange interpolation polynomials for the nodes. Choose $r_i>0$ by
$$
 \frac{\sigma_i}{\lambda_i^2 r_i^2 p'(\lambda_i)^2}
 =\frac{\lambda_i^{m-k}}{p'(\lambda_i)}-\alpha s_0^2\ell_i(0).
$$
The signs permit this for sufficiently small $\alpha$, with $r_i$ bounded above and away from zero. The moments of these signed weights for powers $0,\ldots,k-1$ are $-\alpha s_0^2$, then zeros, then one. Use sensor pair $z=b+\alpha\sum_i r_i e_i$, scaled down at the end by one fixed constant to meet the norm condition.

Construct $w_0,\ldots,w_{k-1}$ by
$$
 w_{2j}=\sum_i\frac{\lambda_i^{j-1}}{r_i p'(\lambda_i)}e_i
             -\mathbf 1_{j=0}\,\alpha s_0 b,
 \qquad
 w_{2j+1}=\sum_i\frac{\lambda_i^{j-1/2}}{r_i p'(\lambda_i)}f_i .
$$
The first nonzero moment $w_l^\top B^h z$ occurs at $h=2m-l$, with magnitude $\alpha$ before the fixed rescaling. Indeed for matching parities these sums are $\pm\alpha S(t^{(h+l)/2-1})$ except at $h=l=0$, where the stationary term cancels the sum. Opposite parities give zero. Higher fixed positive moments are $O(\alpha)$.

On the list $a,w_0,\ldots,w_{k-1}$ the Gram matrix for $J$ is zero except for the last diagonal entry one and the leading two-by-two block
$$
 -\alpha(1,c s_0)^\top(1,c s_0).
$$
This follows by using the signed weights at power $(i+j)/2$ for like-parity pairs $w_i,w_j$, with the extra stationary contribution at $(0,0)$. Consequently the following $k$ rows span a totally isotropic subspace
$$
 a+\sqrt\alpha\, w_{k-1},\quad w_0+c s_0\sqrt\alpha\, w_{k-1},\quad
 w_1,\ldots,w_{k-2}.
$$
They remain independent in the limit $\alpha\to0$ by the two Vandermonde systems. Orthonormalization has bounded condition number. By splitting into the two eigenspaces of $J$ and using the [equal-Gram argument](switch_partial.md#more-observed-directions-can-still-hide-an-even-dimensional-rotation) the resulting rows realize any common prescribed start map.

Give every command generator $B/H$. The moment through degree $N-2$ vanishes, degree $N-1$ is $O(\alpha^{3/2})$ before dividing the rates by $H$, and degree $N$ is of order $\alpha$. On the bounded training range the discrepancy is at most
$$
 C\left(\alpha^{3/2} H^{-(N-1)}+\alpha H^{-N}\right).
$$
For a fixed small fraction of the test horizon the discrepancy is at least $c'\alpha$. In fact for the row containing $w_{k-2}$ the degree-$N$ term has magnitude $\alpha/N!$ in the normalized Taylor series. Higher terms cost another factor of the small fraction, and the possible lower-degree term for $k=2$ is smaller by $\sqrt\alpha$ at that fixed fraction. First fix the fraction and then the upper bound on $\alpha$.

Taking $\alpha$ equal to a sufficiently small fixed multiple of the right side of (1) proves the lower bound. Replacing $\delta$ by a small constant times $s^{-1/2}$ gives the Gaussian two-point bound. The fractional rate results from incomplete observation with a common known start subspace and unknown sensor. No learning architecture is needed for the obstruction.

## Checks

[Tests](../tests/test_switch_scalar.py) use dimensions 3, 5, 7 and 9, every intermediate rank and $\alpha$ equal to .01, .001 and .0001. The tests check commutation with the two-system involution, isotropy after orthonormalization, vanishing of every earlier moment, and the two different orders $\alpha^{3/2}$ and $\alpha$ in the first nonzero moments. Here the squared test rates are spaced over $[1,4]$.
