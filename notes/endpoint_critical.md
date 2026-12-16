# The logarithm when the number of transverse directions equals the smoothness

15 December 2026. Research draft. [Flows bounded away from rest](endpoint_speed.md) · [One scalar observation](endpoint_sensor.md) · [Unrestricted displacements](endpoint_rates.md)

The single-scale construction gives a pure power. A family of **different** temporal and spatial resolutions is needed to match the upper bound. The point requiring care is that the velocities must have uniformly bounded derivatives. An ellipsoid of Fourier coefficients would by itself allow a larger class. This proof first enforces the derivative bound and then controls the information leaked by that operation.

## Statement

Let $d=s+1$ with integer $s\ge2$ and $0<t\le H$ with $H$ fixed. Under the assumptions of either linked theorem, using the same nondegeneracy qualification for the lower examples, the minimax integrated **squared** error of predicting the lifted time-$t$ state has order
$$
 h=n^{-1/(3s+3)},\qquad
 R_n(t)\asymp
 \begin{cases}
 t^2 h^{2s},& t\le h,\\[2pt]
 n^{-2/3}[1+\log(t/h)]^{2/3},&h<t\le H.
 \end{cases}
$$
All constants may depend on the fixed class and horizon. Take conditionally centered noise with a uniform variance bound for the upper estimate. The lower examples have independent Gaussian errors of fixed positive variance. The scalar version concerns recovery of the full state with a sufficiently informative sensor. Predicting another scalar with unknown sensor has a separate rate.

Only the lower bound with large $t/h$ remains to prove. Write a point as $(r,z)\in\mathbb T\times\mathbb T^s$. Put
$$
 L=1+\log(t/h),\qquad D=(n/L)^{1/3},\qquad R=D^{1/(s+1)},\qquad \tau=\min(t,1).
$$
We will pack $\exp(c D L)$ velocities with query distances of order at least $1/D$ in $L^2$, while each pair has data divergence at most a small constant times $n/D^2=D L$. The constants in these two comparisons can differ. We use $\log(\tau R)\asymp L$ for sufficiently large $t/h$, since $R=h^{-1}L^{-1/(3s+3)}$ and $\tau\ge t/\max(1,H)$.

## Frequencies visible in the query

Choose a speed $a$ in a fixed compact subinterval of the allowed speeds with $\operatorname{dist}(at,\mathbb Z)\ge c_H\tau$, as in the [rectangular alternatives](endpoint_speed.md#two-kinds-of-hard-alternatives). Set $J=\lceil1/\tau\rceil$. Take dyadic blocks $l$ from $C J$ to $R/4$, where $C$ is a sufficiently large fixed constant. In each use integers
$$
 l\le j<2l,\qquad |e^{2\pi i j at}-1|\ge 1/2,\qquad
 K_l\le k_b<2K_l\quad(1\le b\le s),\quad K_l=\lceil(D/l)^{1/s}\rceil .
$$
At least a fixed fraction of the $j$ are retained. The magnitude of the mean of their exponentials before filtering is at most $1/(2l\,\operatorname{dist}(at,\mathbb Z))$ by the geometric sum, so the average squared distance from 1 is bounded below. Each block contributes order $l K_l^s\asymp D$ distinct pairs. There are $m\asymp DL$ pairs in their union $\Lambda$. On this set $|k|\gtrsim R$, $j\lesssim |k|$ and $j(|k|+j)^s\asymp D$.

For independent signs $\theta_{jk}$ define
$$
 W^0_\theta=\frac1{D\sqrt m}\sum_{\Lambda}\theta_{jk}\cos(2\pi(jr+k\cdot z)),
 \qquad u^0_\theta=\partial_r W^0_\theta.
$$
Taking $\Delta f=f(r+at,z)-f(r,z)$, orthogonality gives $\|\Delta(W^0_\theta-W^0_\eta)\|_2\ge c_0/D$ whenever their Hamming distance is at least $m/8$. The same separation holds on projection to the real span of the sine and cosine waves of $\Lambda$.

## Enforcing bounded derivatives

Fix an even integer $q>d$. Each derivative of $u^0$ of order through $s$ is a sign sum with pointwise sum of squared coefficients bounded by a constant, by the frequency relation above. The product moment generating function is bounded by $\exp(C\lambda^2)$ since $\cosh x\le\exp(x^2/2)$. Integration therefore gives $\mathbb E\|u^0\|_{W^{s,q}}^q\le C_q$. At least half the sign arrays have this norm bounded by a fixed number. A greedy removal of Hamming balls of radius $m/8$ keeps at least $\exp(c_1 m)$ separated arrays among them. Indeed each ball has size at most $\exp(m[-p\log p-(1-p)\log(1-p)])$ for $p=1/8$, by the binomial formula.

**Truncation fact.** For any fixed $\epsilon>0$ and any smooth periodic $f$ in a bounded $W^{s,q}$ ball, there is a smooth periodic $g$ with
$$
 \|g\|_{C^s}\le C_\epsilon,\qquad \|g-f\|_{H^s}\le\epsilon.
$$
Here $C_\epsilon$ is uniform in the ball. In particular this fact does not require bounding the greatest value of a random trigonometric polynomial by its typical value.

To see it, take the closed set where the centered maximal function of $|D^s f|^q$ is at most $B^q$. Use all derivative components and periodic extensions on balls of bounded radius. The complement has measure at most $C B^{-q}$ by the disjoint-ball covering estimate. The lower derivatives through $s-1$ have bounded sup norm by the Sobolev inequality for $q>d$. On good points at distance $\rho$ in a fixed coordinate patch, the derivatives of order $s-1$ differ by at most $CB\rho$. The same oscillation bound applies throughout the ball of radius $\rho$ at the first good point, by the scaled Morrey inequality on the ball of twice the radius and the good point's bound on its integral. Taylor integration gives the order $CB\rho^{s-|\beta|}$ remainder in the $\beta$-th derivative for all $|\beta|\le s-1$.

These are the jet conditions of the classical Whitney extension theorem, in the form of [Carruth, Frei-Pearson and Israel, Proposition 2.3](https://arxiv.org/pdf/2109.03770#page=14). Extend on finitely many slightly enlarged closed coordinate patches and combine by a smooth partition of unity. Empty patches can use zero. The seminorm bound and a single bounded prescribed jet give the full bound on each bounded patch. This produces a $C^{s-1,1}$ function of norm $O(B)$ with the prescribed jets on the good set. Weak derivatives of order $s$ coincide there almost everywhere by differentiability of the Lipschitz derivatives at density points. On the complement, Hölder's inequality for $f$ and the uniform bound for the extension give $H^s$ error at most $C B^{1-q/2}$. Take $B$ fixed and large, then mollify periodically with a sufficiently fine positive kernel. This preserves the bound on derivatives through order $s$ and gives convergence in $H^s$. This proves the fact.

Apply it to $u^0$ on the selected sign arrays. Remove low frequencies from each resulting $g$, separately in $r$ below $J$ and in $z$ below $R/8$. More precisely use the product of multipliers $1-\chi(j/J)$ and $1-\chi(k/(R/8))$ with smooth cutoffs equal to one on the unit ball and zero outside twice that ball. Take values in $[0,1]$. This fixes $u^0$. Each low-pass kernel is the periodization of a rescaled Schwartz function with constant $L^1$ bound, integral one and vanishing positive-order moments on the covering space before periodization. Thus the filtered $u$ satisfies
$$
 \|u-u^0\|_{H^s}\le\epsilon,\qquad
 \|u\|_{C^s}\le C_\epsilon,\qquad
 \|u\|_\infty\le C_\epsilon R^{-s}.
$$
For the last inequality apply Taylor's theorem in $z$ before the bounded longitudinal filter.

Let $W$ be its unique periodic primitive in $r$ with zero longitudinal mean. It has sup norm at most $C_\epsilon R^{-s}$, and $\|W\|_{C^s}\le C_\epsilon$ by integrating over a period. On $\Lambda$ and its negative, the $L^2$ norm of $W-W^0$ is at most $C\epsilon/D$ since the derivative multiplies by $2\pi i j$ and $j(|k|+j)^s\gtrsim D$. Take $\epsilon$ small and fixed. The projected query differences between all remaining $W$'s still exceed $c_0/(2D)$.

## Preventing leakage into the observations

Truncation can introduce extra waves. It is insufficient to project the loss when bounding the divergence of the **observations**. Instead retain many functions in the same small ball for the entire primitive. By the $H^s$ bound on $u$ and its longitudinal support the primitives lie in a common Fourier ellipsoid with axes at most
$$
 \frac{C_\epsilon}{|j|(|k|+|j|)^s},\qquad |j|>J .
$$
The number of axes of length at least $b$ is at most
$$
 \frac{C'}{b}\left[1+\log_+\left(\tau b^{-1/(s+1)}\right)\right].
$$
Indeed $|j|\le C b^{-1/(s+1)}$ and the transverse lattice count at each such $j$ is at most $C/(b|j|)$ because the transverse dimension is exactly $s$. The [finite projection and volume argument](endpoint_speed.md#entropy-using-elapsed-time-as-a-local-coordinate) gives the same bound up to constants for the log covering number at radius $b$. In particular at $b=A/D$, $A\ge1$, it is at most $C''DL/A$. Removing the low longitudinal modes was necessary for this estimate when $t/h$ grows slowly.

Fix $A$ large enough. One ball now contains a subcollection of size at least $\exp(c_2DL)$, for all of which
$$
 \|W_\theta-W_\eta\|_2\le 2A/D,\qquad
 \|\Delta(W_\theta-W_\eta)\|_2\ge c_0/(2D)
 \quad(\theta\ne\eta).
$$
The first estimate includes every frequency. The second uses only the original block frequencies.

## Realizing the functions by flows

For a fixed small $\lambda>0$ set
$$
 B_\theta(x)=x+\lambda W_\theta(x)e_1,\qquad
 v_\theta(x)=\frac{a e_1}{1+\lambda u_\theta(x)},\qquad
 G^\theta_b(x)=B_\theta^{-1}(B_\theta(x)+ab e_1).
$$
The maps and inverses are uniformly Lipschitz, velocities have bounded $C^s$ norms, and speeds stay in the allowed interval. Reducing $\lambda$ enforces any fixed slack needed at the smooth base. All three claims use the uniform bounds above. The last expression is the lift of the flow of $v_\theta$, by differentiation.

For every observation time $b$, applying $B_\theta$ to both candidate endpoints bounds their difference by a constant times
$$
 \lambda\left(|W_\theta-W_\eta|(x)+|W_\theta-W_\eta|(G_b^\eta(x))\right).
$$
The pushforward densities are uniformly bounded. Thus the squared integrated separation at late times is at most $C\lambda^2 A^2/D^2$. For a fixed Lipschitz sensor the same bound holds after reading it.

At the query the first coordinate displacement from the base translation is
$$
 \lambda[W_\theta(x)-W_\theta(G_t^\theta(x))]
 =-\lambda\Delta W_\theta(x)+O(\lambda^2 R^{-2s})
$$
uniformly. The residual uses only the first derivative in $r$, since the shift from the base is longitudinal and is $O(\lambda R^{-s})$. Because $2s>s+1$, $R^{-2s}=o(D^{-1})$. Thus the pairwise state distance at the query is at least $c\lambda/D$ in $L^2$.

The Gaussian data divergences are at most $C n\lambda^2 A^2/D^2=C\lambda^2 A^2 D L$. After fixing $A$, choose $\lambda$ small enough to make this less than one eighth of the log packing size. By Fano's inequality, choosing the nearest packed function to an estimated map fails with probability bounded below, so the worst squared error is at least $c' D^{-2}$. This is the asserted logarithmic lower bound. For bounded $t/h\ge1$ the original rectangular construction suffices.

For the [scalar experiment](endpoint_sensor.md#hard-alternatives-with-a-scalar-sensor), conjugate the whole construction by that section's fixed unimodular matrix. The same fixed cosine sensor and smooth time weights satisfy the rank assumption uniformly because all velocities are in a small $C^1$ neighborhood of the appropriate translations. The distance comparisons change by fixed factors. The divergence bound uses only the sensor's Lipschitz constant. This proves the critical lower bound for the second experiment as well.

## Scope

Mixed regularity and hyperbolic frequency counts have an extensive history. See [Temlyakov's survey of entropy estimates, §§1–2](https://arxiv.org/pdf/1602.08712#page=2) for related function classes. Here the transverse variables have **joint** isotropic regularity, the target translation depends on the query, and information is measured on long random trajectories. The construction gives a rate in the stated experiment. The constants can be large, the upper estimator may be infeasible, and the proof does not establish priority or a particular finite-sample performance advantage.
