# When learning the features limits the forecast horizon

15 December 2026. Research draft. [Unknown encoder model](switch_encoder.md) · [Known features](switch_orders.md)

In a rotation model a unit of speed and a unit of feature amplitude are different physical quantities. On short data they can have almost the same effect. Even if the true features are orthonormal, estimating their norms from noisy samples can create a second limitation on long forecasts. The effect below comes from uncertainty about the **scale** of a weak feature.

## Statement

Use the [earlier switched observation model](switch_encoder.md) in dimension $d\ge2$ with $q\ge2$ commands, a fixed admissible speed bound and $H\ge1$. A fresh input is uniform on $[0,1]^p$ with $p\ge1$. Each unknown initial coordinate belongs to a fixed Hölder ball of smoothness $\beta>0$ with sufficiently large radius. At integer smoothness $\beta$ it suffices to have bounded derivatives through order $\beta-1$ and Lipschitz derivatives at that last order. Training gives $n$ independent inputs, commands and durations with **one** scalar label per example as before. Use independent, conditionally centered errors of bounded conditional variance. For the lower bounds it suffices to use Gaussian errors of fixed positive variance.

Measure risk by the square root of the expected squared worst-schedule $L^2$ error over fresh inputs, maximized over the class, then minimized over estimators. The lower bounds also apply if the test schedule must be chosen before seeing the training sample. Write
$$
 r=n^{-1/2},\quad z=rH^{d-2},\quad y=Hz,\quad
 a=\frac{2\beta}{2\beta+p},\quad
 \gamma=\min(1,\tfrac12+2\beta/p).
$$

Assume that training orders contain every reduced word through length **$d$ for dissipative generators and $d-1$ for skew generators**. Up to fixed constants, the minimax RMS errors are as follows.

| Features | Generators | Minimax error |
| --- | --- | --- |
| Unknown orthonormal | Dissipative | $\min(1,y^a+H^d r)$ |
| Bounded, uniformly nonsingular second moment with slack around identity | Skew | $\min(1,y^a+H^d r)$ |
| Unknown orthonormal | Skew | $\min(1,y^a+H z^\gamma)$ |

For skew motion and $\beta\ge p/4$ the last row reduces to $\min(1,y^a)$. Even with less smoothness the [unknown-metric argument](switch_metric.md) obtains the extra derivative estimate from the same orders. The lower bound holds on every fixed bounded training design. Missing a required pattern leaves a constant ambiguity even with smooth known features by the [two-world construction](switch_orders.md#the-missing-order-and-the-horizon-power).

For fixed $H$ all rows give the ordinary rate $n^{-\beta/(2\beta+p)}$. For horizons increasing with $n$, consistency in the last row requires and suffices that
$$
 H=o\!\left(n^{\,\gamma/[2(1+(d-2)\gamma)]}\right).
$$
For the other two rows the power of $n$ is $1/(2d)$. In particular the last row interpolates between that exponent as $\beta/p$ tends to zero and $1/(2(d-1))$ from $\beta=p/4$ onward. The error can have a separate, larger term due to learning the **shape** of the features. These are fixed-dimension results and the estimator proving the upper bound involves a global fit.

## 1. A finite list of functions of the input

Use uniform independent durations on the fixed boxes. Let $V$ be the matrix of latent columns obtained by projecting the training law onto normalized cell indicators, as in the [known-feature rate proof](switch_orders.md#from-observations-to-the-rate). Its columns are expectations of the sensor column times a bounded weight in the order and durations. The population table of scalar response functions is $F=\Phi V$. There are a fixed number $k$ of columns. Use a sufficiently fine **fixed** partition, independent of $n,H$. Two properties will be useful.

* Every fixed linear combination of the coordinates of one or two latent responses has training $L^2$ norm controlled by the Euclidean norm of its projected table row. Indeed it solves the same bounded-order ordinary differential equation in each time. The relative cell projection bound applies also to a scalar combination with arbitrarily large coefficients.
* For the scaled orthonormal basis $(s_i,b_i)$ of the true reachable space, each $s_i b_i$ is $Vu_i$ for a vector $u_i$ of bounded length. For any $h$, $|h^\top s_i b_i|\lesssim\|V^\top h\|$ by the preceding property, the derivative bound and the bounded generator expansion through $d-1$. Factor that linear functional through the range of $V^\top$ and extend by zero on its orthogonal complement. If the space has dimension $d$, the smallest of the $d$ singular values of $V$ is comparable to $s_d$. The representations just proved give the lower bound, and $b_d^\top V=O(s_d)$ by the trajectory bound on bounded training times. If the space is smaller set $s_d=0$.

Use piecewise polynomials of fixed degree at least $\lceil\beta\rceil$ on equal subcubes. Denote the orthogonal projection at dimension comparable to $m$ by $P_m$. The $L^2$ tail of every column of $\Phi$ is $O(m^{-\beta/p})$, by Taylor approximation on each cube. Round resolutions upwards, so the constants remain fixed. A fixed coarse projection $P_0$ of sufficiently large rank has $\sigma_{\min}(P_0\Phi)\gtrsim1$ uniformly, by the lower bound on the second moment.

Projecting $F$ amounts to taking expectations of products of the input basis, the label and the fixed time weights. Use sample averages. The total squared error has expectation $O(mr^2)$ at rank comparable to $m$. Moreover for any deterministic unit vector in either coefficient space a scalar projected error has variance $O(r^2)$ by orthonormality, bounded response and bounded conditional variance. Use independent groups of a fixed fraction of the observations whenever indicated.

## 2. Separate the input fit from the motion

It suffices to consider $y<1$. Estimate $P_0F$ and $P_mF$ with
$$
 m\asymp y^{-2p/(2\beta+p)}.
$$
Select an admissible model $(\Psi,\tilde A,\tilde g)$ fitting both estimates, using Frobenius errors divided by $r$ and $r\sqrt m$ respectively. A third constraint for rotations is specified below. Concretely minimize the largest normalized error to additive one. All objectives are continuous in the finite tables and model parameters, so one may use the first sufficiently accurate candidate in a countable dense subset. Let $K\ge1$ denote a constant times one plus the largest normalized error of the true model. It has bounded second moment. Constants denoted by $C$ below can depend on the fixed training problems.

Set $T=(P_0\Psi)^\dagger P_0\Phi$, a uniformly bounded operator. Write $\epsilon=Kr$. The coarse interval fit gives
$$
 \|\tilde V - T V\|_F+\|(P_0\Phi-P_0\Psi T)V\|_F\lesssim\epsilon .
$$
Thus the training norm of $\tilde v-Tv$ is $O(\epsilon)$. Its derivatives give
$$
 \|\tilde g-Tg\|\lesssim\epsilon,\qquad
 \|E_j b_i\|\lesssim \epsilon/s_i,\quad E_j=\tilde A_j T-T A_j.            \tag{1}
$$
The second estimate uses generator products through length $i$. With coverage $d-1$ it follows directly only through index $d-1$. In the full-rank skew case, apply the [last-column lemma](switch_metric.md) to get the remaining index. Its moment hypotheses follow from training norm control by differentiating products through degree $d$ with at most $d-1$ runs. If $s_d\le C\epsilon$, boundedness already gives (1) at this index. Otherwise the coarse residual applied to each $s_i b_i$ shows that $\|P_0\Phi-P_0\Psi T\|\lesssim\epsilon/s_d$. With a sufficiently large cutoff constant this bounds $T$ below as required.

For the encoder estimate use $\|P_m(\Phi-\Psi T)V\|_F\lesssim K r\sqrt m$. Apply the representation of $s_i b_i$ and the trajectory estimate $\sup_{t\le H}|b_i^\top v(t)|\lesssim s_i H^{i-1}$. Together with the polynomial tail this yields
$$
 \sup_{w,t}\|(\Phi-\Psi T)v(w,t)\|
 \lesssim K r \sqrt m\,H^{d-1}+m^{-\beta/p}\lesssim K y^a.                \tag{2}
$$
In the first two rows of the table integrate (1) along the trajectory for the other part of the discrepancy. Its bound is $C K r H^d$. The same argument gives $C K y$ if the reachable dimension is at most $d-1$. These establish the first two upper bounds and the lower-rank case of the third. For $g=0$ only the error in the fitted sensor is needed.

## 3. A separate estimate of the latent metric

Assume both feature maps are isometries. We only need an extra estimate in the full-rank case. Write $s=s_d$ and put
$$
 u=\min\left(1,\frac{8\beta}{4\beta+p}\right),\qquad
 \gamma=\frac1{2-u}.
$$
We will impose one further fit condition that guarantees
$$
 s\,\|T^\top T-I\|\lesssim K\left(r+r^u s^{1-u}\right).                   \tag{3}
$$
For $u=1$ the second term means $r$.

Use an independent pilot sample of constant fraction size to estimate the smallest singular value of the coarse projected table, with error $O(Kr)$ absorbed into $K$. Clip it below by $r$ and call it $\hat s$. The population value is comparable to $s$ by Section 1. If $s\lesssim Kr$ then (3) follows just from boundedness. Otherwise $\hat s\asymp s$ for a sufficiently large cutoff constant. Take
$$
 D\asymp(\hat s/r)^{\,4p/(4\beta+p)}.
$$
Conditional on the pilot, form two independent sample estimates of $P_DF$. Let $G$ be the symmetric part of their cross product, transposing the first table. The expectation is $F^*P_D F$. In particular, a large number of coefficients does not contribute a diagonal noise bias.

For a candidate table $V'$ use the **least** $K'\ge0$ such that for all unit vectors $b,c\in\mathbb R^k$,
$$
 |b^\top (G-(V')^\top V')c|
 \le C_0 D^{-2\beta/p}\|V'b\|\|V'c\|
 + K'\big[r(\|V'b\|+\|V'c\|)+r^2\sqrt D\big].
                                                                    \tag{4}
$$
Use $K'$ as the third normalized fitting error in Section 2. The first term pays for the omitted squared projection tail with sufficiently large fixed $C_0$. For the true model the two linear noise terms are controlled uniformly by the norm of the errors projected onto the fixed $d$ columns of $P_D\Phi$. Each has expected squared size $O(r^2)$. For independent errors $\xi,\xi'$ in two table columns,
$$
 \mathbb E\langle\xi,\xi'\rangle^2
 =\operatorname{tr}(\mathbb E\xi\xi^\top\,\mathbb E\xi'(\xi')^\top)
 \lesssim D r^4.
$$
This uses the scalar variance bound of Section 1. Summing over the fixed number of columns proves the bounded second moment of $K$, even if $D>n$. All statements hold conditionally on the pilot for these two new groups.

Apply (4) to both models with $b=u_i$, $c=u_j$ using homogeneity and the uniform coefficient bound. Since $\tilde V u_i=s_i T b_i+O(Kr)$, subtract the two inner-product approximations and divide by $s_i s_j$. When $s$ exceeds a fixed multiple of $Kr$ this gives
$$
 \|T^\top T-I\|\lesssim D^{-2\beta/p}+K(r/s+r^2\sqrt D/s^2).
$$
The product of two $O(Kr)$ perturbations is absorbed by $O(Kr/s)$ after division. Multiplying by $s$ and using the selected $D$ proves (3). The exponent in the last two terms before truncation is $8\beta/(4\beta+p)$ as a power of $r/s$. This is where estimating a squared norm differs from estimating the function.

## 4. A skew completion that changes one column

Write $h=\|T^\top T-I\|$ and $W=\operatorname{span}(b_1,\ldots,b_{d-1})$. If $s_{d-1}\lesssim\epsilon$, the trajectory along the last axis is bounded by $C s_{d-1}H^{d-2}$ using the entire last **two** coordinates. Even a bounded error in the final generator column costs only $C\epsilon H^{d-1}$ after integration. Otherwise $T$ is uniformly bounded below on $W$. Indeed the second coarse estimate of Section 2 and the representations via $V$ bound $(P_0\Phi-P_0\Psi T)|_W$ by $C\epsilon/s_{d-1}$. Take the cutoff constant sufficiently large.

Define $T'$ to equal $T$ on $W$ and to send $b_d$ to a unit normal $w$ of $TW$ with sign chosen closest to $Tb_d$. Then $\|w-T b_d\|\lesssim h$. For small $h$ this follows from the off-diagonal entries of $T^\top T$ and the final diagonal entry. For larger $h$ boundedness suffices. On a trajectory the cost of this change is at most $C h s H^{d-1}$.

For a command $j$ denote by $E'_j$ the discrepancy in (1) using $T'$. For $i<d$, the construction of the scaled directions gives $|b_d^\top A_j b_i|\lesssim s/s_i$. Hence
$$
 \|E'_j b_i\|\lesssim(\epsilon+h s)/s_i.
$$
The final column has no component along $w$ by skew symmetry in both models and the orthogonality of $w$ to $TW$. For $i<d$, taking its inner product with $Tb_i$ and using skew symmetry gives
$$
 \langle Tb_i,E'_j b_d\rangle
 =-\langle E'_j b_i,w\rangle
   +\langle b_i,A_j b_d\rangle-\langle Tb_i,T A_j b_d\rangle .
$$
Since $\|A_j b_d\|\lesssim s/s_{d-1}$, the last two terms together are bounded by $C h s/s_{d-1}$. This proves $\|E'_j b_d\|\lesssim(\epsilon+h s)/s_{d-1}$. Integrate the discrepancy through the schedule using the two-coordinate bound on the final component. The transformation preserves $Tg$. Including the cost of changing it back at the query, the latent part is at most
$$
 C(\epsilon+h s)H^{d-1}.                                               \tag{5}
$$
In particular this uses no product derivative of degree $d$.

If $u=1$, (3) and (5) already give the desired $O(Ky)$ for this part. If $u<1$ and $s\le s_* = r z^{-\gamma}$, substitution in (5) gives at most $C K H z^\gamma$, since $1-\gamma(1-u)=\gamma$. Finally if $s>s_*$ use (1) through degree $d$ on the original $T$. Integrating the last column with the unit trajectory bound costs at most $C H\epsilon/s\le C K H z^\gamma$. Earlier columns cost $O(Ky)$. This proves the last upper bound after using (2), bounded forecasts, and the second moment of $K$.

## 5. A weakly visible function

For the lower bound $y^a$ take a rotation chain in the sensor coordinates with all $d-1$ rates equal to a small constant divided by $H$, alternating two commands. A label on any bounded training schedule uses the final feature with coefficient at most $C H^{-(d-1)}$ by the product expansion. On the chronological revealing word with equal durations $H/(d-1)$ its coefficient is a fixed positive constant. Hold the sensor and all dynamics fixed.

Take $d$ smooth unit functions on disjoint interior boxes and reserve another box for perturbations of the last. Partition that box into $J\asymp b^{-p}$ subcubes of side comparable to $b$. On each use a scaled copy of the same smooth compactly supported bump with independently chosen sign and small amplitude $c b^\beta$. The sum has bounded Hölder norm and squared $L^2$ norm comparable to $c^2 b^{2\beta}$ independent of the signs. Add it to the last feature, multiplying the base last function by the same normalization factor in every alternative to keep unit norm. The features remain orthonormal. For alternatives differing by one sign, divergence of the data laws is at most
$$
 C c^2 n H^{-2(d-1)} b^{2\beta+p}.
$$
Choose $b\asymp\min(1,y^{2/(2\beta+p)})$ and $c$ sufficiently small. Each sign is then estimated incorrectly with at least a constant probability averaged over uniform signs, by pairing neighbors. A wrong sign detected from the forecast's inner product with that bump costs at least $c' b^{2\beta+p}$ in squared error on the revealing schedule. Sum over the disjoint cubes and take the square root.

For dissipative systems also use the [known-feature lower construction](switch_orders.md#the-missing-order-and-the-horizon-power). For a nonwhite class use the [speed and feature rescaling](switch_encoder.md#when-normalization-is-a-physical-assumption) with $\alpha$ a small multiple of $\min(1,H^d r)$. The Gaussian divergence is bounded by a small constant, giving the other terms of the first two rows.

## 6. A weakly visible scale

It remains to lower bound the rotation risk by $H z^\gamma$ in the rough case $\beta<p/4$. Assume first $H z^\gamma\le1$. If $H z^{1-\gamma}$ is bounded by a sufficiently large fixed constant, the lower bound already proved suffices, since
$$
 \frac{H z^\gamma}{(Hz)^a}
 =(H z^{1-\gamma})^{1-a}z^{2\gamma-1-a\gamma},
 \qquad 2\gamma-1-a\gamma=\gamma(u-a)>0.
$$
Otherwise take the same chain with its first $d-2$ rates $\lambda/H$ and its last rate $\omega=\lambda z^{1-\gamma}$, with fixed small $\lambda>0$. The first system uses the unperturbed smooth orthonormal functions. In the second use bumps of side $b\asymp z^{2/p}$ and amplitudes $c b^\beta$ as in Section 5. Denote their combined norm by $\nu\asymp c z^{2\beta/p}$. Replace the final feature by $\sqrt{1-\nu^2}\,\phi_d$ plus the signed bumps and the final speed by $\omega'=\omega/\sqrt{1-\nu^2}$.

**Indistinguishability in training.** On the original function supports the two conditional means differ uniformly by at most
$$
 C H^{-(d-2)}\omega^2\nu^2\lesssim c^2 r.
$$
Indeed, in the exponential expansion any path using the last edge must first use the preceding $d-2$ edges. Terms using that edge exactly once are unchanged because of the compensating feature factor. Every term using it twice or more has a difference bounded by a constant times its degree times the stated factor, summable at bounded training times. On the reserved box only the perturbed system has any signal. Its magnitude there is bounded by
$$
 B\lesssim H^{-(d-2)}\omega\nu\lesssim c H^{-(d-2)} z^{1/2}.
$$

For clarity, take a uniform mixture over the bump signs and compare with the base law. For a fixed pair of sign vectors, integration of their likelihood ratio product under the base Gaussian gives the $n$th power of the one-example expectation of $\exp(\Delta_\theta\Delta_{\theta'}/\sigma^2)$, with $\Delta$ the conditional mean shift. The supports are disjoint. Expanding this exponential to first order on the bump box and bounding its remainder, the expectation is at most
$$
 1+C(c^4 r^2+B^4)+\sum_{j=1}^J h_j\theta_j\theta'_j,
 \qquad 0\le h_j\le C B^2/J.
$$
Bound the power by an exponential and average the independent products of signs using $\cosh t\le e^{t^2/2}$. Thus one plus the chi-squared divergence is at most
$$
 \exp\{C(n c^4r^2+nB^4+n^2 B^4/J)\}.
$$
Here $J\asymp z^{-2}$, so each term is $O(c^4)$. Choose $c$ small. Total variation from the base law is bounded away from one.

**Separation in a forecast.** Give the first $d-2$ edges in backward sensor order equal shares of $H/2$ and the final edge time $H/2$. When $d=2$ only the latter step is needed. The amplitude reaching the penultimate coordinate before the last rotation is bounded below. Other edges of that same command are disjoint from the last plane. The final angle difference is comparable to
$$
 H\omega \nu^2\asymp c^2 H z^\gamma
$$
and can be kept below one. The separation of the two coordinates projected on the original last two feature functions is at least a constant times this angle minus $C\nu^2$. The subtracted term is absorbed because $H\omega$ is sufficiently large in the present case. This projection is the same for every sign vector. Testing the base against the mixture now gives the claimed risk. If $H z^\gamma>1$, apply the same construction at the smaller horizon where this product equals one and use nesting of test sets. Bounded sample sizes are covered by adjusting constants, or by the shape bound.

## Scope and prior work

The transition at $\beta=p/4$ is familiar from quadratic estimation in random-design regression. [Shen, Gao, Witten and Han](https://arxiv.org/pdf/1902.10822) study noise variance and related quadratic functionals. The calculation above uses a cross product at a resolution chosen for the least excited coordinate. The additional forecast power comes from the interaction between a norm estimate, the compensation of a speed change by a feature change, and the time available for the resulting phase error to accumulate. We do not claim a new generic quadratic estimator. The uniform upper bound is a statistical existence result. It is separate from whether a particular neural fitting algorithm reaches this error.

## Finite-sample check of the sign mixture

Here is a concrete version of Section 6 for $p=4,\ \beta=1/2$. It uses the **shorter** design of both alternating orders of length $d-1$, each with probability one half, independent uniform durations on $[1/2,1]$, and standard Gaussian label noise. For $d=2,3,4$ and positive integer $j$ set
$$
 H=2^{3j},\quad n=2^{(8+6(d-2))j},\quad
 \lambda=\tfrac12,\quad \omega=2^{-j-1},\quad\nu=\omega/4,\quad J=2^{8j}.
$$
Then $z=2^{-4j}$ and $H z^\gamma=1$. The shape term is $2^{-j/5}$. On each of $d$ disjoint half-side cubes take a product of four triangular tents of height one in their own local coordinates, multiplied by 36. The integral of its square is $36^2/(16\cdot3^4)=1$. In another such box split each dimension into $2^{2j}$ subintervals and use the same scaled tents within each cell times $\nu$ and the cell sign. The combined norm is $\nu$, and the amplitude is proportional to the square root of the cell side, as required by the Hölder condition.

Write $c=\sqrt{1-\nu^2}$. On the order reaching the last plane, the change on each of the two original feature supports and on the new support is bounded by a tent times
$$
 u=P(\cos\omega-\cos(\omega/c)),\quad
 v=P(\sin\omega-c\sin(\omega/c)),\quad
 b=P\nu\sin(\omega/c),\qquad P=\sin(1/(2H))^{d-2}.
$$
The bounds use monotonicity in each training time on the stated box. The opposite order gives no change. A uniform location in an occupied box makes each of its four individual tent heights independent uniform random variables. Define
$$
 M(x)=\sum_{k\ge1}\frac{(36x)^{2k}}{k!(2k+1)^4}
$$
and split the sum into even and odd terms. In the notation of Section 6 the common increment per example is at most $a_0=(M(u)+M(v)+M_{\rm even}(b))/32$. The nonnegative coefficient of each sign product is at most $b_0/J$ where $b_0=M_{\rm odd}(b)/32$. Averaging the exponential bound over signs therefore gives
$$
 \log(1+\chi^2)\le n a_0 + (n b_0)^2/(2J).
$$
Use $\mathrm{TV}\le\sqrt{\chi^2}/2$. For separation $D$ in the projected forecast at the schedule of Section 6, the testing bound on RMS loss is $D\sqrt{(1-\mathrm{TV})/8}$. An incorrect nearest-forecast decision costs at least $D^2/4$ in squared error.

The [calculation](../scripts/switch_smooth.py) uses 300 decimal digits, with [independent checks](../tests/test_switch_smooth.py) by integration, exact summation over sign counts at $J=256$, matrix exponentiation, and recomputation at 420 digits. Across [63 evaluations](../results/sweeps/switch_smooth.csv) through $j=160$, the upper bound on total variation stayed below .0127. The RMS lower bound stayed above .00060, .00015 and .0000095 in dimensions 2, 3 and 4, respectively. These tiny constants illustrate the distinction between the two powers. No large dataset was simulated. The bounds use exact model identities evaluated numerically, with no interval enclosure of rounding error.
