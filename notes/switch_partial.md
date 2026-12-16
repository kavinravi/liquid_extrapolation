# Partial variation of the initial condition

15 December 2026. Research draft. [Full reset](switch_orders.md) · [Fixed reset](switch_scalar.md)

Suppose the experimenter can vary only $k$ coordinates of the initial state. We can determine the sharp worst-case **linear amplification** of training error for every $1\le k\le d$. This does not by itself settle every statistical rate.

Take a fixed known matrix $P$ of $k$ orthonormal rows. The start is $P^\top x$ with $\mathbb E xx^\top=I_k$. The unknown sensor column $g$ has norm at most one. Let $V_w$ denote the product of exponentials for a schedule as in the [full reset problem](switch_orders.md). The prediction is $x^\top P V_w g$. Define $\delta$ by training RMS over starts, orders and times. Let $\Delta_H$ be the worst RMS over starts at any schedule up to elapsed time $H\ge1$.

## The linear bound

Put $N=2d-k$. Sufficient coverage is all reduced subsequences of the indicated length $L$.

| Model | $L$ | Sharpness |
| --- | ---: | --- |
| Contraction | $N$ | All discrepancies |
| Rotation, $k=d$ | $N-1$ | All discrepancies |
| Rotation, $d$ odd, $k=1$ | $N-1$ | All discrepancies |
| Rotation, $d$ even, $k<d$ | $N$ | All discrepancies |
| Rotation, $d$ odd, $1<k<d$ | $N$ | Linear amplification, [fractional rate](switch_multiscale.md) at intermediate errors |

Then $\Delta_H\le\min(2,CH^L\delta)$. For **each** row the supremum of $\Delta_H/\delta$ over pairs with $\delta>0$ is $\asymp H^L$. For the first four rows the worst $\Delta_H$ at $\delta\le\epsilon$ is $\asymp\min(1,H^L\epsilon)$ uniformly and the [statistical result](switch_orders.md#from-observations-to-the-rate) applies with the given $L$. The last row's example uses weak signals. It does not establish the power at which predictions of order one become impossible. The sufficient coverage listed here can be redundant.

For the upper bound take $B_a=\operatorname{diag}(A_a,\tilde A_a)$, $z=(g,\tilde g)$ and $D=[P,-P]/\sqrt2$. Discrepancy is $\sqrt2$ times the norm of the corresponding output with $D$. The [derivative estimate](switch_orders.md#why-coverage-gives-quantitative-control-of-derivatives) gives $\|D B_w z\|\le C\delta$ through degree $L$. The two special rows with $L=N-1$ have already been proved in the linked problems. In the other rows form the scaled orthonormal list $b_i,s_i$ in dimension $2d$ for $B_a/\max(1,M)$ with initial vector $z$. Through $i=N+1$ it satisfies
$$
 s_i\|D b_i\|\le C\delta,\qquad
 T_i(u)\le C s_i(1+u)^{i-1},
$$
where $T_i$ is the evolving norm past the first $i-1$ columns. The output terms up to $N$ give $O(\delta H^{N-1})$. If a further column is present, then
$$
 \sum_{i\le N+1}\|D b_i\|^2\ge k-(2d-N-1)=1
$$
by completing the basis and using $D D^\top=I_k$. Since the scales decrease, $s_{N+1}\le C\delta$. The entire remaining contribution is bounded by $T_{N+1}(H)$ with the supremum over times up to $H$ understood. This proves the upper bound.

## Two paths along the same chain

Use coordinates in which the rows of $P$ are the first $k$ axes. Start the backward sensor at $e_1$. Put rotations on the successive edges of the chain from 1 to $d$, alternating the two commands. Compare two models which differ only in a damping on the last axis, assigned to the command opposite the last edge. Before a difference appears in any of the first $k$ coordinates the path must move out to $d$, use the damping and come back to $k$. This requires
$$
 (d-1)+1+(d-k)=N
$$
generator factors. Take ordinary rates $\lambda/H$, changed damping $\alpha\lambda/H$ against zero. Use equal times $H/N$ in precisely this sequence, reversed for a forward experiment. The coordinate $k$ difference has magnitude $\sin(\lambda/N)^{N-1}(1-e^{-\alpha\lambda/N})\gtrsim\alpha$ at fixed small $\lambda>0$. Every term with an affected path must make each move at its first opportunity on that schedule. The same path and Taylor argument as in the [main lower bound](switch_orders.md#the-missing-order-and-the-horizon-power) gives training gap $O(\alpha H^{-N})$.

Varying the last rotation speed instead gives a lower bound with power $N-1$ for every $k<d$. Indeed the path has to take the last edge out and back, which it can do in a single exponential. The schedule has $N-2$ pieces. Use the difference of cosines from the [return calculation](switch_scalar.md#return-measurements-that-attain-the-powers), with $N-3$ sine factors. The power counts the **two derivatives** spent on the last edge. This gives a lower bound even at constant test error.

## More observed directions can still hide an even-dimensional rotation

Assume $d$ even and $1\le k<d$. Work first in the combined $2d$ coordinates. Use $d$ distinct positive rates $\omega_i<M$ on independent real rotation planes, with the same generator $B$ for all commands. Put $\lambda_i=\omega_i^2$ and $p(t)=\prod_i(t-\lambda_i)$. Assign each plane sign $\sigma_i=\operatorname{sign}p'(\lambda_i)$. The signs alternate, so half of the planes go to each system. Write $J$ for the diagonal operator acting by this sign. Let $v$ have component $1/\sqrt{|p'(\lambda_i)|}$ on the first axis of each plane.

The list $v,Bv,\ldots,B^{2d-1}v$ is independent. Its even and odd powers give separate Vandermonde matrices. The first $k$ vectors span a subspace on which $\langle u,Jw\rangle$ vanishes identically. Mixed parity gives zero by orthogonality of axes. Like parity gives, up to sign, $\sum_i\lambda_i^j/p'(\lambda_i)=0$ for $0\le j\le k-1\le d-2$, by taking the coefficient of degree $d-1$ in polynomial interpolation. An orthonormal basis for the subspace, taken as rows, therefore has equal Gram matrices $I_k/2$ on both systems. By separate orthogonal coordinate changes it has the required form $D$ with any common prescribed $P$.

Choose a unit vector $z$ perpendicular to the first $2d-1$ powers, counting $v$ as the first. Its inner product with the remaining power is nonzero. Hence $D B^j z=0$ through $j=N-1$ and $D B^N z\ne0$ by moving powers of the skew matrix to the other side. Scale the sensor pair by $\alpha$ and the generators by $1/H$. This gives $O(\alpha H^{-N})$ on bounded training intervals and a discrepancy $\gtrsim\alpha$ at some fixed fraction of $H$ by analyticity. Both individual sensors satisfy their norm bound.

## Weak signals in odd dimension

Let $1<k<d$ with $d$ odd. Use the even construction with $d'=d-1$, $k'=k-1$ in two subsystems with generators $B_i$ and sensors $z_i$. Its first visible degree is $N-1$. Add one observed coordinate in front of each subsystem. Choose the new sensors both equal to the new first axis. One command acts only by $B_i/H$ on the old coordinates. A second command acts only by
$$
 \frac{\alpha\lambda}{H}
 \begin{pmatrix}0&-z_i^\top\\ z_i&0\end{pmatrix}.
$$
Other commands may be zero. Here $\lambda$ is fixed and small, $0<\alpha\le1$. With no use of the second generator there is no difference. Terms with exactly one use vanish in the difference below total degree $N$. Terms with at least two uses cost $O(\alpha^2/H^2)$ on bounded intervals. Thus $\delta\le C(\alpha/H^N+\alpha^2/H^2)$.

For testing, first apply the new rotation to the column for a fixed positive fraction of $H$, then the old generator for a suitable remaining fraction. The old coordinates equal a common nonzero constant times $\alpha z_i$ up to $O(\alpha^3)$ just before the second operation. Choose the old duration using the preceding analyticity argument. The output discrepancy is at least $c\alpha$ for all sufficiently small $\alpha$. Taking $\alpha\le c' H^{-(N-2)}$ proves sharpness of the linear power. This construction uses two commands and works with a common known sensor. Whether larger signals admit better bounds is a separate question.

## Checks

The [power calculation](../scripts/switch_scalar.py) takes $\omega_i=i/d$ and sensors proportional to $\sigma_i/(\omega_i\sqrt{|p'(\lambda_i)|})$ on the second axes of the rotation planes. Orthogonalize the first $k$ powers of $v$ for the start map. For $d=2,4,6,8$ and every $1\le k<d$, the largest norm below the predicted degree was $1.41\times10^{-15}$ and the smallest first nonvanishing norm was $7.15\times10^{-6}$ or larger. Cancellation for the unnormalized powers was also checked in integers. The [80 rows](../results/sweeps/switch_partial.csv) use one command of length one for the training example and length $H$ for the query. Both use the rates $\omega_i/H$. We sum the Taylor series starting at the first surviving power so tiny signals do not rely on floating-point subtraction. At $H=65536$, multiplying the training discrepancies by $H^N$ agrees with the leading term to relative error at most $1.5\times10^{-11}$. The small constants matter. In dimension eight with one output the particular test difference is only $5.41\times10^{-18}$.

The [tests](../tests/test_switch_scalar.py) also sum squared moment differences over all binary words at each degree for the chain examples through dimension nine. A separate block exponential propagating the difference checks the equal-time probe. We check reversal coverage on four small problems, and the first-order tilt construction for five-dimensional rotations with three observed directions.

The [odd-dimensional examples](switch_odd.md) and [bounded-speed upper bound](switch_multiscale.md) settle the remaining case. Its worst discrepancy is of order $\min\{1,H^N\delta,(H^{N-1}\delta)^{2/3}\}$ for arbitrary fixed rate bounds. Training RMS below $H^{-(N+2)}$ lies in the linear range. At $H^{-(N-1)}$ a discrepancy of constant size is possible.
