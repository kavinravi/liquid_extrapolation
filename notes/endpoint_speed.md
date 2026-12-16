# A speed floor changes the cost of learning a flow

15 December 2026 UTC. Research draft. The [unrestricted forecast bound](endpoint_rates.md) uses speeds tending to zero in part of its lower bound. Excluding these can help. Nonzero speed provides a spatial direction along which integration smooths the response. The improvement depends on how many coordinates can vary transversely. We assume no known direction, constant direction or global straightening of the flow.

## Result

Consider the same $n$ independent starts and durations uniform on the unit torus and $[1,2]$ respectively, with one noisy lifted displacement at each. Use periodic autonomous vector fields with a common $C^s$ bound $M$, integer $s\ge2$, and
$$
 \inf_x |v(x)|\ge m>0.
$$
Take a norm with the norm of a constant field equal to its speed, and $m<M$. Constants can depend on $d,s,m,M$ and the noise bound. For the lower bound take fixed positive Gaussian noise. For the upper bound conditional centering and a bounded second moment suffice. Let $R_n^+(t)$ be minimax integrated squared error on a new uniform start. Set
$$
 h_*=n^{-1/(2s+d+2)},\qquad R_*=h_*^{2s+2},\qquad p=d-1.
$$
For $0<t\le h_*$, $R_n^+(t)\asymp t^2 h_*^{2s}$. For $h_*< t\le H$ with any fixed $H$,
$$
 \boxed{\displaystyle
 R_n^+(t)\asymp
 \begin{cases}
 R_*,&p<s,\\
 R_*[1+\log(t/h_*)]^{2/3},&p=s,\\
 t^2(nt^3)^{-2s/(2s+p)},&p>s .
 \end{cases}}                                                   \tag{1}
$$
For $p=s$ the [multiscale lower bound](endpoint_critical.md) supplies the logarithm missing from the rectangular examples below. Velocity risk remains of order $h_*^{2s}$. Bounds are uniform in the query for sufficiently large $n$ and constants can depend on $H$. With two derivatives and two state coordinates, the fixed-time power changes from $n^{-2/3}$ on the larger class to $n^{-3/4}$ with speed bounded away from zero. Large constants when $m$ is small may overwhelm the power gain.

## Entropy using elapsed time as a local coordinate

Start with $t\le t_0$ for a small fixed $t_0\le1/2$. In a neighborhood of a point $x_0$, select a coordinate $i$ with $|v_i(x_0)|\ge m/\sqrt d$. Let $\sigma_i(u)$ be the affine section through $x_0$ obtained by varying the other $p$ coordinates. Form
$$
 \Psi_v(u,r)=G_r^v(\sigma_i(u)).
$$
At the center the derivative columns are the corresponding unit vectors and $v(x_0)$. Its inverse norm is bounded in terms of $d,m,M$. All second derivatives have a uniform bound. On a fixed small box the derivative is uniformly close to its central value and the map has lower and upper Lipschitz bounds. The image of the inner half contains a ball around $x_0$ of fixed radius. For instance invert the central linear part and use contraction on a smaller closed ball. Take finitely many such centers to cover the torus and use lifts on these boxes. Set $t_0$ small enough that shifting $r$ by $t$ in the inner box stays inside a strictly larger box. Record every coordinate section at each center, so the cover construction need not know which component to select.

On the larger box, $\Psi_v$ and $\partial_r\Psi_v=v\circ\Psi_v$ are uniformly $C^s$. The latter bound needs only $s$ derivatives of the velocity. Multiply by a smooth cutoff equal to one on the required sites and zero near the boundary of a larger periodic box. The resulting functions and their $r$ derivatives have bounded $H^s$ norms. Fixed rescalings change constants only.

Compare two fields $v,w$ on the same section. Write $U_w=G_t^w-I$, which has Lipschitz constant at most $Ct$. At $x=\Psi_v(u,r)$ the exact identity is
$$
 (G_t^v-G_t^w)(x)
  =\Delta_t(\Psi_v-\Psi_w)(u,r)
    +U_w(\Psi_w(u,r))-U_w(\Psi_v(u,r)),
 \qquad \Delta_t f(u,r)=f(u,r+t)-f(u,r).
$$
Consequently squared $L^2$ forecast distance is bounded by a constant times the sum over the finite sections of
$$
 \|\Delta_t(\Psi_v-\Psi_w)\|_2^2+t^2\|\Psi_v-\Psi_w\|_2^2.      \tag{2}
$$
Use change of variables on the true chart and the bounded Jacobian there. No estimated inverse coordinate map appears in (2).

With transverse frequencies $k\in\mathbb Z^p$ and temporal frequency $j\in\mathbb Z$, put $l=1+|j|$. The regularity controls the sum of squared Fourier coefficients weighted by $(1+|k|+|j|)^{2s}l^2$. The combined multiplier in (2) is at most $C\min(tl,1)$ in norm. It suffices to cover an ellipsoid with axes bounded, up to constants, by
$$
 b_{k,l}=\min(t,1/l)(|k|+l)^{-s}.                            \tag{3}
$$
For an axis to exceed $u$, necessarily $l\le u^{-1/(s+1)}$. The number of possible $k$ at this $l$ is at most $C(\min(t,1/l)/u)^{p/s}$. This includes $p=0$. Summing below and above $l=1/t$, the number of axes exceeding $u$ is at most
$$
 C\begin{cases}
 u^{-d/(s+1)},&p<s,\\
 u^{-1}\,[1+\log_+(t u^{-1/(s+1)})],&p=s,\\
 u^{-p/s}t^{p/s-1},&p>s .
 \end{cases}                                                  \tag{4}
$$
Here $\log_+ z=\max(0,\log z)$. The last inequality also holds when the upper limit is below $1/t$ by summing the first part alone.

The same bounds hold for log covering numbers at radius $u$. Omit axes shorter than $u/4$, costing at most $u/4$ in norm. In the finite projection, take a maximal separated set at distance $u/2$. The disjoint balls of radius $u/4$ lie in twice the projected ellipsoid. Volume comparison bounds log size by $\sum_{b\ge u/4}\log(8 b/u)$ with constant rescalings allowed. Sum (4) over thresholds $2^a u/4$ for $a\ge0$. The resulting geometric series, including the possibly decreasing logarithm, gives (4) up to constants. A finite product of such covers controls (2). From each occupied cell choose one admissible flow as representative. This at most doubles the covering error. The result is a deterministic list of smooth maps. Constructing it can be computationally infeasible.

## From a cover to an estimator

For $t\le h_*$ use the [unrestricted upper bound](endpoint_rates.md). For $t>h_*$ apply the [finite-list result](endpoint_selection.md) to this cover. In particular expected error is at most $C(u^2+\log(2N)/n)$ for $N$ candidates, including the trivial singleton case. The selector uses only long observations and candidate maps. Take $u^2=R_*$ for $p<s$, $u^2=t^2(nt^3)^{-2s/(2s+p)}$ for $p>s$, and $u^2=R_*[1+\log(t/h_*)]^{2/3}$ for $p=s$. Substitution into (4) gives $\log(2N)\le Cnu^2$ throughout. For $p=s$ use $R_*^{3/2}=1/n$.

For a larger fixed horizon choose a fixed integer $J$ with $H/J<t_0$. For $t>t_0$ estimate at $t/J$ using a member of the cover and compose it $J$ times. Uniform Lipschitz bounds and bounded change of density of the true maps make the squared error larger by at most a fixed factor. For these queries $t/J$ stays bounded away from zero. No extra records are needed.

## Two kinds of hard alternatives

For every $t\le H$, let $c$ range in a fixed closed interval strictly inside $(m,M)$. Choose it so that
$$
 \operatorname{dist}(ct,\mathbb Z)\ge c_1\min(t,1).
$$
For small $t$ use the midpoint. For the remaining compact range the maximum over the speed interval of this distance is continuous, strictly positive and has a positive minimum. Dependence on the query is allowed in a minimax lower bound.

Tile the torus by rectangular boxes of longitudinal side $1/l$ in direction one and transverse sides $1/k$ in the other directions. Use the [bump and bit construction](endpoint_rates.md#why-the-powers-are-necessary) with these rescaled coordinates. Take a smooth scalar bump $\psi$ supported in a small central part of the box, affine with slope one in the first coordinate on a smaller open patch. With bits $\theta_B$ displace the first coordinate by
$$
 W(x)=a_0\sum_B\theta_B\psi(lx_1-j_1,kx'-j'),
 \qquad a_0=\lambda/(l k^s),\qquad l\le k.
$$
Extend periodically. Conjugate the constant translation of speed $c$ by $H_\theta=I+W e_1$. The velocity $c e_1/(1+\partial_1 W)$ has $C^s$ norm at most $c+C\lambda$ and minimum speed at least $c-C\lambda$. Indeed $\|\partial_1 W\|_{C^s}\le C a_0 l k^s$ and the denominator stays bounded away from zero. The coordinate map and inverse are uniformly bi-Lipschitz since $a_0 k\le\lambda$. Fix $\lambda$ sufficiently small.

Neighboring bit vectors change late displacements by at most $C a_0$, only if the start or the original endpoint is in the toggled box. Thus Gaussian divergence is bounded by
$$
 C n a_0^2/(lk^p)= C\lambda^2 n/(l^3 k^{2s+p}).               \tag{5}
$$
For $t$ up to a sufficiently small constant times $h_*$ use $l=k=\lceil h_*^{-1}\rceil$. The velocity difference on an inner patch is at least $c_2\lambda k^{-s}$ and both trajectories stay in the affine part for the query. The forecast difference there is at least $c_2\lambda t k^{-s}$. This gives the lower bound at small times and for velocity by pairing neighboring experiments, since (5) is small.

For the remaining times up to $h_*$ and above, increase $l=k$ to $\lceil C_0/h_*\rceil$ with fixed $C_0$ large enough that the query translates the center of each box clear of that same box, modulo the torus, by the lower bound on $\operatorname{dist}(ct,\mathbb Z)$. Actual endpoints differ from translation by at most $2a_0\|\psi\|_\infty$. On an inner patch where $|\psi|$ is bounded below, neighboring displacements therefore differ by at least $c_3 a_0$. Indeed the starting coordinates under the conjugacies differ by this amount. Both endpoints are outside the toggled box where the coordinate maps coincide. Apply the uniform upper Lipschitz bound of that common map to the two endpoints. The claim is uniform in the other bits. Integrate over each patch, average over every neighboring pair and sum over disjoint patches. With (5) small, the two-point testing bound gives risk at least $c_4 a_0^2\asymp R_*$. This also supplies the small-time lower bound on the remaining constant-factor range.

Finally if $p>s$ and $t\ge h_*$ take $l=\lceil C_0/\min(t,1)\rceil$ and $k=\lceil C_2(nt^3)^{1/(2s+p)}\rceil$ with $C_2$ large enough for $k\ge l$. The same translated-patch argument works, and (5) stays bounded by a small constant. The risk lower bound is $c_4 a_0^2\asymp t^2(nt^3)^{-2s/(2s+p)}$ up to constants depending on $H$. When the other bits affect both answers, use the sum of the two losses on the patch against the common part of their data laws. This avoids requiring a decoder independent of the other bits. These choices prove (1).

## A constructive special case

In dimension one, a velocity bounded away from zero has a lifted time coordinate $\tau(x)=\int_0^x du/v(u)$. Then $G_t(x)=\tau^{-1}(\tau(x)+t)$ has $s+1$ bounded spatial derivatives on a bounded horizon. The coordinate may be decreasing. In the [smoothing estimator](endpoint_rates.md#estimation-by-shifting-the-weight) use a kernel canceling powers through $s$ and **one bandwidth** $h_*=n^{-1/(2s+3)}$ at all times. For small $t$ the previous bound applies. For $t>h_*$ use ordinary $O(h_*^{s+1})$ bias on both maps separately and $O((nh_*)^{-1})$ integrated variance. This gives (1) directly. It also clarifies why tuning the cutoff using the worst unrestricted class can hurt on motions with sustained drift. Constants, noisy covariates and poor conditioning are separate problems.
