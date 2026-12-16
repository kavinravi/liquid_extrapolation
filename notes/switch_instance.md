# Which part of a particular switched model is ambiguous?

15 December 2026. Research draft. [Worst-case result and notation](switch_orders.md) · [Estimation procedure](switch_fit.md)

An order can be insufficient for the class and sufficient for a particular system. Here is a criterion for arbitrary training orders, followed by a quantitative version distinguishing weak coverage from an exact failure. Throughout, use the same known isotropic start features, bounded generators and independent positive-interval training times. Every observation is a final scalar.

## Suffix subspaces

In a given training template, write $v_i=e^{t_i A_{a_i}}\cdots e^{t_m A_{a_m}}g$ and $v_{m+1}=g$. For each command $a$ let
$$
 W_a=\mathbb E_{\rm train}\left[\sum_{i:a_i=a}v_i v_i^\top\right],
 \qquad S_a=\operatorname{range}W_a,\qquad
 R=\operatorname{span}\{A_wg: |w|\le d-1\}.
$$
Here $A_w$ is an ordered product of generators. Empty words are allowed. $R$ is the entire reachable sensor space. Indeed the span grows by at least one at each length until the first equality, at which point it is invariant under every generator. This also handles $g=0$.

$S_a$ is the span of the columns $v_i$ at every occurrence of $a$ with arbitrary nonnegative durations. To see this, apply an arbitrary scalar functional to them. Its squared mean is zero exactly when it vanishes identically, by analyticity. In particular each $S_a$ is $A_a$-invariant by differentiation in its first time. It is contained in $R$.

The full analytic response on each training box determines $g$ and the restriction of every $A_a$ to $S_a$. Continue all earlier durations to zero to obtain $v_i$. Differentiate in $t_i$ to obtain $A_a v_i$. Conversely these restrictions and the sensor determine all the training responses, by backwards induction. For skew matrices the orthogonal complement of $S_a$ is also invariant. Thus **every** completion is given by independent arbitrary skew operators on the complements with norm at most $M$, retaining the determined restrictions.

**Exact criterion for skew generators.** All test responses are determined if and only if, for each $a$, either $\operatorname{codim}S_a\le 1$ or $S_a=R$. A skew matrix in one dimension is zero. If $S_a=R$ its unknown part can never be reached. Otherwise, when the two conditions fail, some reachable column has a nonzero component in $S_a^\perp$. A skew perturbation on a plane through that component changes the generator's action there. We can compare two allowed completions even when the actual rate touches the bound, for instance retaining the other generators and changing only the complementary block at $a$. If all predictions were unchanged, all derivatives would agree, so that the action on every reachable column would agree. This is impossible. The empty word and words through length $d$ already suffice to witness any difference at a fixed positive horizon.

For single-command training on **every** letter, $S_a=\operatorname{span}\{g,A_ag,\ldots,A_a^{d-1}g\}$. The two alternatives simplify. Either every space has codimension at most one, or all the spaces are equal. In fact one deficient space of codimension at least two must contain every other space, forcing all to be deficient and equal. This explains why a scalar trajectory can sometimes identify a switch even though constant-command orders fail the worst-case criterion.

## Exact worst error of adding one command

In the skew case let $v$ be a **known** suffix response, for example that of a subsequence of a training template. Prepend $a$ of duration $t$. Put $P$ equal to projection onto $S_a$ and $u=(I-P)v$. The component $e^{tA_a}Pv$ is fixed. If the complement has at least two coordinates the unknown component can be any vector of norm $\|u\|$ making angle at most $Mt$ with $u$. The speed bound on a sphere proves inclusion, and a constant rotation in the plane of the two vectors proves attainability. The zero vector stays zero.

Write $\theta=\min(Mt,\pi/2)$. Among predictors of the final scalar from a fresh start, the center and minimax RMS radius are
$$
 e^{tA_a}Pv + (\cos\theta)u,\qquad
 \|u\|\sin\theta .                                             \tag{1}
$$
The first expression specifies the predicted column. Direct expansion bounds the distance from every point in the cap by the given radius. Rotations by $\pm\theta$ in one plane about the starting direction give two attainable columns at twice that distance from each other. If $\operatorname{codim}S_a\le1$ retain $u$ and set radius zero. A learner forced to execute one single admissible generator can have greater worst loss than the unrestricted center.

## Near-identification in a given model

Let $\delta$ denote training RMS discrepancy from a second model. For $E_a=A_a-\tilde A_a$,
$$
 \delta \asymp \|g-\tilde g\|+\max_a\|E_a W_a^{1/2}\|_F.         \tag{2}
$$
The constants are uniform on the bounded class for a fixed design. For the lower bound on $\delta$, the [uniform continuation estimate](switch_orders.md#why-coverage-gives-quantitative-control-of-derivatives) controls differences of the suffix columns and their derivatives on the training boxes after continuing the prefix times to zero. Subtraction gives $E_a v_i$ with the same bound. For the other direction, each $E_a v_i$ solves a bounded constant-coefficient equation in each time and its box norm is controlled by the right side of (2). Continue its first duration to include zero. Duhamel's formula and a telescoping sum prove (2). No overall coverage is needed.

For any **fixed** test horizon $H>0$ we also have
$$
 \Delta_H \asymp_H \|g-\tilde g\|+
 \max_{a,\,|w|\le d-1}\|E_a A_wg\| .                          \tag{3}
$$
The lower bound follows by taking derivatives at zero through order $d$ of test schedules in a small positive box with total time below $H$. The upper bound follows from the [scaled basis argument](switch_orders.md#propagation-without-an-inverse-condition-number), applied to the second term on the right directly. It works for arbitrary switch counts. The constants here may depend on the horizon.

Assume $\|A_a\|\le M-\gamma$ for every command with fixed $\gamma>0$. Let $W_a$ have eigenvectors $b_{ai}$ with eigenvalues $\lambda_{ai}\ge0$, and let $P_{aij}$ project on the indicated pair. Define
$$
 u_\epsilon(s)=\min(1,\epsilon/\sqrt s)\quad(s>0),\qquad
 u_\epsilon(0)=1.
$$
In the skew class for $0\le\epsilon\le1$, (2) and (3) give the local modulus
$$
 \sup_{\tilde A,\tilde g:\,\delta\le\epsilon}\Delta_H
 \asymp_{H,\gamma}
 \epsilon+\max_{a,\,i<j,\,|w|\le d-1}
 u_\epsilon(\lambda_{ai}+\lambda_{aj})\,\|P_{aij}A_wg\| .      \tag{4}
$$
Indeed in that basis $\|E_a W_a^{1/2}\|_F^2$ is the sum of squared skew entries above the diagonal weighted by the **sum** of the two eigenvalues. Each entry is also bounded by $2M$. Summing the contributions to (3) proves the upper bound. For the lower choose just the maximizing plane and change that skew entry by a sufficiently small fixed multiple of $u_\epsilon$. Its norm lies within the available slack, (2) bounds the training error and (3) gives the desired test error. A change of sensor by $\epsilon$ within the unit ball is always possible and is visible at zero test time. All choices of eigenbasis therefore give comparable moduli, even at ties.

For the contraction class with **both** norm and dissipation slack, $A_a+A_a^\top\preceq-2\gamma I$, use individual columns in place of planes. Replace the maximum in (4) by
$$
 \max_{a,\,i,\,|w|\le d-1}u_\epsilon(\lambda_{ai})\,
               |\langle b_{ai},A_wg\rangle|.
$$
The same proof uses a rank-one perturbation of the maximizing column. With exact data the criterion under these slack conditions is $S_a=R$ for every command. At a dissipation boundary some perturbations can be forbidden and this lower argument needs rechecking.

The eigenvalue sums also enter the [empirical skew fit](unitary_pilot.md). Its eight integrated columns per command form a finite design for a projected equation. They need not give the full population $W_a$ in this calculation. In particular a weakly excited plane can be harmless if future schedules cannot reach it, and a small regression residual alone cannot certify extrapolation.

## A population check on the matched schedules

Use the [six systems and three designs](motifs_pilot.md). Consider the underlying continuous training and probe laws before rounding starts, durations and labels. We computed $W_a$ by iterating the sensor second moment from the right. Each independent interval left-multiplies its vectorization by the average exponential of $I\otimes A_a + A_a\otimes I$. Compute the integral by one augmented matrix exponential. [Code](../scripts/motifs_geometry.py) · [All 1,782 spectra](../results/sweeps/motifs_geometry.csv)

| Case | Two | Three | Four |
| --- | --- | --- | --- |
| Plus or Minus | 3, 3, 2 | 4, 4, 4 | 4, 4, 4 |
| Lossless or Lossy | 4, 4, 3 | 4, 4, 3 | 4, 4, 4 |
| Rotation or Decay | 4, 4, 4 | 4, 4, 4 | 4, 4, 4 |

Ranks in A, B, C order. These computations check the predicted ranks on every pilot and replication system. Among the nominal zeros, the largest absolute computed eigenvalue was $1.27\times10^{-15}$ or smaller. The smallest positive one was .00598 or greater. In particular both general controls have full information already on Two. A failure on those controls would have to reflect conditioning, optimization, misspecification or some other issue beyond exact population ambiguity.

We can also compute the sharp uncertainty of the **entire probe distribution** in the two obstructed cases, with $M=1$. For the sign case take skew completions and for the damping case allow all dissipative completions. In each case the suffix after C is a subsequence of the training order. For Sign on Two, A and B are determined by skew symmetry. C vanishes on its two-dimensional known subspace, and its complementary block is one rotation of unknown speed in $[-1,1]$. Since $1.55<\pi/2$, the **same two** extreme speeds attain the radius in (1) at every probe time. The midpoint of those predictions is optimal even when measuring joint RMS over starts and durations.

For Damping on Two or Three, C annihilates its three-dimensional observed space. Dissipativity then also forces zero coupling into that space. Indeed a quadratic form of a symmetric negative semidefinite matrix can vanish only on its kernel. This applies to $A_C+A_C^\top$ on every vector already killed by $A_C$. Thus the unknown is one scalar damping in $[0,1]$. The corresponding two endpoints again attain the joint radius. In the smaller skew-only class Lossless would already be determined.

Put $s(r)=\mathbb E\sin^2(rT)$ and $u(r)=\mathbb E e^{-rT}$ for $T$ uniform on $[1,1.55]$. The two squared radii are
$$
 s(r_1)s(r_2)s(1),\qquad
 s(r_1)s(r_2)s(r_3)\,[1-2u(1)+u(2)]/4 .
$$
The 32-draw mean radii are .6912 and .2218. The actual simulated pairs use smaller maximum speeds $r_3$ and $r_4$ respectively. Their mean population half-distances are .6175 and .2000. These are separate from the empirical floors using the actual 256 test resets and rounded labels. [The fixed reset problem](switch_scalar.md) is different again.
