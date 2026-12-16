# How accurately can late observations predict an arbitrarily short step?

Research draft, 15 December 2026 UTC. This is a statistical version of the [single endpoint problem](endpoint_identity.md). The [duration theorem](flow_transfer.md) controls transfer from population errors for a given model. Here both the estimator and the number of observations matter. It is possible to predict a missing short step by shifting a time weight on the **same** set of observed transitions. This also identifies the rate at which the problem changes into estimating the instantaneous velocity.

## Result

Let $s\ge2$ be an integer, $d\ge1$, and let $v$ range over periodic vector fields on the unit $d$-torus with $C^s$ norm at most a fixed $M>0$. Write $G_t$ for the lift of the flow to $\mathbb R^d$, so $G_t(x)-x$ is periodic. Independently for $i=1,\ldots,n$ observe
$$
 X_i\sim {\rm Unif}([0,1]^d),\qquad T_i\sim {\rm Unif}([1,2]),\qquad
 Y_i=G_{T_i}(X_i)-X_i+\xi_i .
$$
The starts and durations are independent. Noise is conditionally centered with uniformly bounded second moment. For the lower bound take independent isotropic Gaussian noise with fixed positive variance. The records do not require revisiting an initial condition. Risk is expected squared $L^2$ error on a uniform new start, in lifted coordinates.

For a fixed horizon $H>0$ and any $0<t\le H$, let $R_n(t)$ be the minimax risk for $G_t$ and $R_n(v)$ the corresponding risk for the velocity. Up to constants depending only on $M,d,s,H$ and the noise bound, for all sufficiently large $n$,
$$
 \boxed{\displaystyle R_n(v)\asymp n^{-2s/(2s+d+2)},\qquad
 R_n(t)\asymp\min\left\{
 t^2 n^{-2s/(2s+d+2)},\
 t^{2d/(2s+d)} n^{-2s/(2s+d)}
 \right\}.} \tag{1}
$$
The lower constants also depend on the positive Gaussian variance. Equivalently the two bounds hold for fixed Gaussian noise, or when maximizing over the noise class as well. The constants are uniform in the query, which may shrink with $n$. At $t=0$ return the start exactly. At any fixed positive time, even strictly before all labels, the squared risk has the ordinary $d$-dimensional regression rate. Below $t_\circ=n^{-1/(2s+d+2)}$ the squared risk divided by $t^2$ has the rate for a first derivative. No further smoothness of the late response is assumed. The worst-case class includes velocities tending to zero with the query and sample size.

## Estimation by shifting the weight

Choose a smooth nonnegative bump $w$ integrating to one in $[1,1+b]$, zero outside, with $b<1/2$ sufficiently small depending on $M$. For $0\le t\le1/2$ define
$$
 A(x)=\int w(r)G_r(x)\,dr,\quad
 A_t(x)=\int w(r-t)G_r(x)\,dr,\quad D_t=A_t-A .
$$
Autonomy gives the exact identities
$$
 A_t=A\circ G_t,\qquad
 G_t(x)=A^{-1}\big(A(x)+D_t(x)\big).                         \tag{2}
$$
A change of weight gives a late observation of a trajectory started at the desired earlier endpoint. All averages in (2) are supported at observed times. To justify the inverse, factor out $G_1$ on the right of $A$. The remaining average of the $G_u$, $0\le u\le b$, differs from the identity by a periodic map with Lipschitz constant at most $e^{Lb}-1<1/2$ for a common derivative bound $L$ on $v$. This average has a globally Lipschitz inverse by contraction. The inverse of $G_1$ is $G_{-1}$ with Lipschitz constant at most $e^L$. Thus $A$ is uniformly bi-Lipschitz on the lift. Bounded derivatives of the flow through order $s$ on a fixed horizon follow by differentiating the flow equation successively and applying Grönwall. In particular $\|G_t-I\|_{C^s}\le C t$ for $0\le t\le H$ and $\|A-I\|_{C^s}\le C$.

Use a smooth compactly supported convolution kernel $K$ of mass one on $\mathbb R^d$, with moments of degrees one through $s-1$ equal to zero. A finite linear combination of dilates of a smooth bump suffices, by solving the Vandermonde system for these moments. Write $P_h f(x)=\int K(z)f(x-hz)\,dz$, applying it also to identity-plus-periodic maps. In the latter case $P_h I=I$. Let $A^h=P_h A$ and $D_t^h=P_h D_t$. Then $A^h$ remains uniformly bi-Lipschitz for all small $h$, since $\|D(A^h-A)\|_\infty=O(h)$ by the second derivative bound. Fix common lower and upper Lipschitz constants $a>0$ and $B$ for these maps.

**Cancellation of the smoothing bias.** The crucial estimate is
$$
 \left\|D_t^h-\left(A^h\circ G_t-A^h\right)\right\|_\infty
 =\left\|P_h(A\circ G_t)-(P_h A)\circ G_t\right\|_\infty
 \le C t h^s.                                               \tag{3}
$$
Smoothing the two terms separately with a triangle inequality loses the factor $t$. To prove (3), put $U=G_t-I$, $r=-hz$ and $\Delta=U(x+r)-U(x)$. The difference inside the convolution is
$$
 A(G_t(x)+r+\Delta)-A(G_t(x)+r)
 =\int_0^1 DA(G_t(x)+r+\lambda\Delta)\,\Delta\,d\lambda .
$$
Expand $\Delta$ in $r$ through degree $s-1$. It has zero constant term, coefficients $O(t)$ and remainder $O(t|r|^s)$. Expand the matrix factor as a function of $r$ through degree $s-2$, with remainder $O(|r|^{s-1})$ uniformly in $x,\lambda,t$. Since $|\Delta|\le Ct|r|$, their product consists of terms of degrees one through $s-1$ plus an $O(t|r|^s)$ remainder. All those polynomial terms integrate to zero. This argument uses only $s$ derivatives of $A$.

Let $K_h$ now denote the periodization of $h^{-d}K(\cdot/h)$. Compute
$$
 \widehat A(x)=x+\frac1n\sum_i K_h(x-X_i)w(T_i)Y_i,\qquad
 \widehat D_t(x)=\frac1n\sum_i K_h(x-X_i)[w(T_i-t)-w(T_i)]Y_i .
$$
Their expectations are $A^h,D_t^h$. Integrated variances are at most $C/(nh^d)$ and $C t^2/(nh^d)$, respectively. The latter uses the common observations and the bounded derivative of $w$. Also $\mathbb E\|D(\widehat A-A^h)\|_2^2\le C/(nh^{d+2})$. These bounds follow by independence, bounded response second moments and integrating the squared kernel or its gradient.

For a uniform risk bound, replace $\widehat A$ by a smooth enough invertible approximation $\bar A$ with Lipschitz constants in $[a,B]$. Specifically take an approximate nearest element in the class of $C^1$ bi-Lipschitz diffeomorphisms of this form, with periodic residual bounded by a sufficiently large fixed constant. Use distance in $H^1$ for $t\le h$ and in $L^2$ otherwise, on the periodic differences. The class includes $A^h$. For measurability use the first member of a fixed countable dense subset within $n^{-1}$ of the infimum in norm. Such a subset exists by separability. Thus the expected squared distance from $A^h$ in the chosen norm is at most a constant times the preceding bound plus $O(n^{-2})$. This is an existence argument. In a well-conditioned numerical fit the fitted average may already be invertible.

Write $Z=\bar A-A^h$. For the true flow, bounded change of density gives
$$
 \|Z\circ G_t-Z\|_2\le C\min\{\|Z\|_2,t\|DZ\|_2\}.
$$
For the second bound integrate $DZ(G_r)v(G_r)$ in $0\le r\le t$. Hence the forecast $\widehat G_t=\bar A^{-1}(\bar A+\widehat D_t)$ satisfies
$$
 \mathbb E\|\widehat G_t-G_t\|_2^2
 \le C\left[t^2h^{2s}+\frac{\min\{1,t^2/h^2\}}{nh^d}\right]. \tag{4}
$$
Indeed bound the forecast error by $a^{-1}$ times the residual after applying $\bar A$. Its three terms are (3), the error of $\widehat D_t$, and $Z-Z\circ G_t$. Constants absorb the negligible projection tolerance. The random errors need no independence across these terms.

Use $h=t_\circ$ for $t\le t_\circ$ and $h=(nt^2)^{-1/(2s+d)}$ otherwise. The two choices satisfy $t\le h$ and $t>h$, respectively. This proves the forecast upper bound through $1/2$. To cover a larger fixed horizon divide $t$ by a fixed integer $m\ge 2H$. Approximate the resulting short-step forecast in $L^2$ by a uniformly Lipschitz lifted map in a class containing $G_{t/m}$ as above. The error grows by at most a constant factor in norm plus $n^{-1}$. Compose it $m$ times. Telescoping with the estimated outer maps Lipschitz and true inner maps of bounded density distortion preserves the rate for $t>1/2$ up to a fixed factor.

For the velocity, take the derivative at zero of (3) and use $h=t_\circ$. Estimate $B=\partial_tD_t|_{0}$ by replacing the weight difference by $-w'(T_i)$. This has expectation $P_h B$ and integrated variance $O(1/(nh^d))$. The estimate $(D\bar A)^{-1}\widehat B$ with the $H^1$ projection has error bounded in squared mean by $C(h^{2s}+1/(nh^{d+2}))$. This follows from $\|P_h B-D A^h\,v\|_\infty\le Ch^s$, the bound on $v$, the inverse bound and the derivative variance. This proves the other upper bound without observing any derivative.

## Why the powers are necessary

Use smooth perturbations of a translated coordinate. For a spatial frequency $k$ tile the torus with $k^d$ cubes of side $1/k$. Choose a fixed smooth scalar bump $\psi$ supported strictly inside the unit cube, equal to $z_1-1/2$ on a smaller cube centered at $(1/2,\ldots,1/2)$. For bits $\sigma_j\in\{0,1\}$ indexed by the cubes define a periodic displacement and its coordinate map by
$$
 H_\sigma(x)=x+A_0\sum_j\sigma_j\psi(kx-j)e_1,\qquad
 A_0=\frac{\lambda}{c k^{s+1}} .
$$
The sum is extended periodically. Use a positive translation speed $c$ chosen below. Take $\lambda>0$ small and $A_0 k$ uniformly small. Then $H_\sigma$ and its inverse are uniformly bi-Lipschitz. The flow and field are
$$
 G_r^\sigma(x)=H_\sigma^{-1}(H_\sigma(x)+cr e_1),\qquad
 v_\sigma(x)=(DH_\sigma(x))^{-1} c e_1 .
$$
On a cube this velocity is $c e_1/(1+A_0 k\sigma_j\partial_1\psi(kx-j))$. Its $C^s$ norm is bounded by $c+C c A_0 k^{s+1}=c+C\lambda$, using $A_0k$ small. Choose both small enough for the class.

If only bit $j$ changes, the two late displacements differ by at most $C A_0$ everywhere. They agree unless the start or the endpoint under the first flow lies in cube $j$ modulo one. This follows by substituting the original endpoint in the changed coordinate equation. Both events have probability at most $C k^{-d}$ by the uniform bi-Lipschitz bounds, for every duration. Thus the Gaussian relative entropy between the two full data laws is at most
$$
 C n A_0^2 k^{-d}= C\lambda^2 n/(c^2 k^{2s+d+2}).          \tag{5}
$$

Set $c=c_0\min\{1,1/(kt)\}$ with $c_0>0$ fixed small enough that $kct\le c_0$ keeps trajectories from a smaller central cube inside the affine patch. There the two speeds are $c$ and $c/(1+A_0 k)$. The forecast separation is at least $C_1 c t A_0 k=C_1\lambda t k^{-s}$ on a fixed fraction of every toggled cube, independent of other bits. The velocity separation there is the same divided by $t$. For a bounded horizon and $s\ge2$ the required smallness of $A_0 k$ follows uniformly from these choices.

For $t\le t_\circ$ take $k=\lceil n^{1/(2s+d+2)}\rceil$. For $t>t_\circ$ take $k=\lceil(nt^2)^{1/(2s+d)}\rceil$. In both cases (5) is bounded by a small constant for sufficiently small fixed $\lambda$, uniformly in $t$. To see this, multiply $n/k^{2s+d+2}$ by $\max(1,k^2t^2)$ and use the two inequalities defining the regimes. Rounding $k$ changes constants only. For velocity alone take the first $k$ and speed $c_0$.

Finally, on each central patch decode its bit by the closer of the two possible answers in $L^2$. An error costs at least a quarter of their squared separation on the patch. For a uniformly random bit vector, pair neighboring vectors differing at that bit. Their testing error averaged over the bit is bounded below by a constant by (5) and Pinsker's inequality. Summing over disjoint patches cancels the volume factor $k^{-d}$ and gives $C_2 t^2 k^{-2s}$ for the forecast and $C_2 k^{-2s}$ for the velocity with its stated choice of $k$. This proves (1), including dimension one. All examples are smooth, autonomous and fully observable.

## Scope

The lower bound uses a class in which both conjugating coordinate and translation speed may vary. A prescribed drift, analytic fields, exact samples or a known finite Fourier class can give different rates. The [physical pilots](endpoint_pilot.md) are nearly noiseless and some have a correct finite dictionary. They cannot establish these nonparametric exponents. The construction here needs a spread of durations or an equivalent weighted design. An isolated duration generally admits exact aliases. A deterministic design can provide stronger quadrature accuracy, while noisy starts require an additional analysis.
