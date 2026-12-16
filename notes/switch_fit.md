# Fitting all the switches by linear regression on final readings

15 December 2026. Research draft. [Identification, amplification and minimax risk](switch_orders.md) · [Finite resets](switch_resets.md)

The sample bound in the main theorem used a global search over the system. Here is a constructive alternative. It has **no parameter search over products of matrix exponentials**, no differentiation of observed data and no rank or separation condition. Its conditioning constants can still be very large. This is a mathematical algorithm in fixed dimensions. The size of a well-conditioned practical training set is a separate question.

## Statement

Use independent uniform durations on intervals $I_j=[l_j,r_j]$ of positive width, bounded isotropic features, one scalar $Y$ at the end with conditionally centered bounded-variance noise, and the same fixed known design as in the main theorem. Consider one training order of length $m$ satisfying the coverage condition. Multiple orders work by running the first part separately on each order and using all blocks in the last fit. Let $p$ count the model parameters as in the [reset result](switch_resets.md).

There are $K=p+d-1$ fixed scalar test functions per position such that storing $2mK+1$ empirical **vectors** of size $d$ suffices. A generic choice specified below works with probability one. Conditional on that choice, a sequence of $m+q$ convex matrix regressions and one sensor estimate attains
$$
 \left(\mathbb E\,\Delta_H^2\right)^{1/2}
 \le C\min(1,H^L/\sqrt N).
$$
Every regression has $d^2$ or fewer real unknowns. The regressions take place **after** streaming through the data once. No error bound on an unobservable generator entry is needed. This count is of statistics, distinct from the number of scalar observations. It gives no uniform polynomial bound on the constant in dimension, schedule length, parameter range or realized test functions.

## Which test functions suffice?

Abbreviate $A_{a_j}$ as $A_j$ when using position indices. Define the suffix sensor
$$
 v_i(t_{i:m})=e^{t_i A_i}\cdots e^{t_m A_m}g,\qquad v_{m+1}=g.
$$
For position $i$ fix $b_i(s)=(s-l_i)(r_i-s)$. For $K$ vectors $\lambda_{ik}$ drawn from a density on the unit ball in the suffix dimension, fix
$$
 \psi_{ik}(t)= b_i(t_i)\exp(\lambda_{ik}^\top t_{i:m}),\quad
 X_i[:,k]=\mathbb E[\psi_{ik}v_i],\qquad
 Z_i[:,k]=-\mathbb E[(\partial_i\psi_{ik})v_i].
$$
By integration by parts, $Z_i=A_i X_i$. For almost every such choice,
$$
 \sup_{t\in I_i\times\cdots\times I_m}\|D v_i(t)\|
 \le C \|D X_i\|_F                                                \tag{1}
$$
uniformly over the system and any matrix $D$ acting on the sensor. This is the only property needed of these functions besides bounded values and derivatives and vanishing at the two boundaries. They can also be supplemented with more columns.

To prove (1), take a scalar row $h^\top$ of $D$. As in the [normalized jet construction](switch_resets.md#compact-parameters-for-normalized-differences), use the characteristic polynomial at each position, now of degree $d$, and normalize the finite tensor of mixed derivatives of $h^\top v_i$ at zero. If it is zero, the entire function is zero. Otherwise both $h$ and $g$ can first be scaled to unit norm. The compact semialgebraic closure of the tuples of companion matrices and normalized derivatives has dimension at most $p+d-2$. Its functions are uniformly bounded on the box. Each is nonzero and analytic, including limit functions. For each function $F$, the integral
$$
 \lambda\ \longmapsto\ \mathbb E[b_i(t_i)e^{\lambda^\top t}F(t)]
$$
is real analytic and cannot vanish on the unit ball. Otherwise its derivatives give zero against all monomials. By polynomial approximation on the box, this implies $\mathbb E[b_i F^2]=0$, a contradiction since $b_i$ is positive in the interior.

Use the implicit-function argument from [finite scalar observations](switch_resets.md#selecting-finitely-many-scalar-observations) with $K$ separate vectors. At each zero choose any nonvanishing derivative of least total order, and remove one differentiation in a coordinate it uses. That lower derivative vanishes with a nonzero derivative in the chosen coordinate. The simultaneous zero set in stratum and vector variables has countably many such charts of codimension at least $K$ because each vector uses its **own** coordinate. The stratum dimension is less than $K$. The projection onto the vector variables therefore has measure zero. Compactness gives a strictly positive lower bound on the norm of all $K$ integrals of a normalized function. Undo normalization, then sum over rows. This proves (1). Derivatives of $Dv_i$ of any fixed order on any fixed compact box are controlled as well.

## Getting the suffix moments from end labels

Choose, for each position, a bounded nonnegative weight $\rho_j$ of expectation one on $I_j$ such that
$$
 R_j(A)=\mathbb E_{I_j}\rho_j(t)e^{tA}
$$
is uniformly invertible for $\|A\|\le M$. For instance average over an interval of positive width $w$ at the left endpoint with $e^{w M}-1\le1/2$, using its indicator divided by its probability. Factoring out $e^{l_j A}$ leaves a matrix within $1/2$ of the identity. Smoother weights work too. A narrow interval can waste samples. Full uniform weighting is possible when the interval is short enough. More generally $M(r_j-l_j)<2\pi$ suffices for it, by triangularization and the nonzero values of $(e^z-1)/z$ on this disk, with value one at the origin. Compactness gives uniform inverse bounds.

Write $P_i=R_1(A_1)\cdots R_{i-1}(A_{i-1})$ in that order. Empty products are identities. For each sample store contributions
$$
 \phi(x)Y\ \prod_{j<i}\rho_j(t_j)\ \big(\psi_{ik},-\partial_i\psi_{ik}\big)
$$
to a pair of vector sums for each $i,k$. Store also $\phi(x)Y\prod_{j\le m}\rho_j(t_j)$. Their means have expectations $P_i X_i$, $P_i Z_i$ and $P_{m+1}g$, respectively. This uses only isotropy, independent durations and conditional centering. Denote the observed tables by $U_i,V_i,u$. If $\eta$ equals $N^{-1/2}$ plus the sum of the Frobenius errors of these tables, then $\mathbb E\eta^2\le C/N$. All following arguments are deterministic for this same set of tables.

## A pass through the order

Set $\widehat P_1=I$. At position $i$ compute
$$
 \widehat X_i=\widehat P_i^{-1}U_i,\quad
 \widehat Z_i=\widehat P_i^{-1}V_i .
$$
Fit $B_i$ minimizing $\|B_i\widehat X_i-\widehat Z_i\|_F$ within additive $N^{-1/2}$ over the admissible matrix set. This set is convex with a norm constraint and either skew symmetry or a negative semidefinite symmetric part. Update $\widehat P_{i+1}=\widehat P_i R_i(B_i)$. These preliminary matrices are separate for each position.

The induction invariant is
$$
 \sup_t\|(\widehat P_i^{-1}P_i-I)v_i(t)\|\le C_i\eta.          \tag{2}
$$
It holds at the first position. It gives $\|\widehat X_i-X_i\|_F+\|\widehat Z_i-Z_i\|_F\le C\eta$ by integration, using bounded inverse products. Since the true $A_i$ is feasible and all matrices are bounded, $\|(B_i-A_i)X_i\|_F\le C\eta$. By (1) this also bounds $(B_i-A_i)v_i$ uniformly. The same holds when $t_i$ runs from **zero** to $r_i$ by the derivative and continuation estimate with fixed endpoints. Duhamel's formula now gives
$$
 \|(e^{t_i B_i}-e^{t_i A_i})v_{i+1}\|
 \le \int_0^{t_i}\|(B_i-A_i)e^{s A_i}v_{i+1}\|\,ds\le C\eta.
$$
Average against $\rho_i$. Also average (2) to bound $(\widehat P_i^{-1}P_i-I)R_i(A_i)v_{i+1}$. Adding the two errors and multiplying by $R_i(B_i)^{-1}$ proves (2) at $i+1$. Hence $\widehat P_{m+1}^{-1}u$ estimates $g$ to $O(\eta)$. Project onto the unit ball.

## Sharing parameters across occurrences

Fit one final admissible matrix per command, minimizing the pooled residual of all its blocks $(\widehat X_i,\widehat Z_i)$ with the same tolerance. The true command again has residual $O(\eta)$. As before, the fitted matrix differs from the true one by $O(\eta)$ **on every corresponding suffix sensor**. Duhamel and a telescoping sum through the order bound the training error of the resulting single model by $C\eta$. Apply the [main theorem](switch_orders.md) to get the stated risk. If several orders are used, weight each observation by its training order indicator divided by the order probability. Use any one order for the sensor estimate.

The weak equations themselves have long precedents. See for example [Messenger and Bortz on weak SINDy](https://arxiv.org/pdf/2005.04339#page=3) and [Bortz, Messenger and Dukić on WENDy](https://arxiv.org/pdf/2302.13271). Here the only observation is at the end of a switched experiment. Removing the earlier unknown steps by *averaging* them, and propagating error only on the suffix columns used by the data, are important for the guarantee. The construction need not be the best-conditioned way to fit a small instance.
