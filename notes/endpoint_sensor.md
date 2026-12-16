# Learning the motion behind one late scalar reading

15 December 2026. Research draft. [Weak identification](endpoint_identity.md) · [Shifted observations](endpoint_rates.md) · [Effect of a speed floor](endpoint_speed.md) · [Pilot design](readout_pilot.md)

A learner sees the starting coordinates and **one scalar** after a command of random duration between one and two. It must predict the entire state at a new time, or predict the unknown sensor after a sequence of commands it has never seen together. There is no time series on any one start. For example, the data could consist of one final light intensity for each independently prepared rotating sample.

The key assumption is that the gradients of several averages of the late readings span the state directions. It has two consequences. It makes small movements detectable even if some distant states look identical. It also bounds how much of the state space can move arbitrarily slowly. The second consequence changes the worst-case statistical rate.

## Design and results

Work on the unit $d$-torus. Write $G_r$ for the lift of the time-$r$ flow of an autonomous periodic vector field $v$. Let $v$ and an **unknown** periodic reading $g$ have bounded $C^s$ norms, integer $s\ge2$. Independently across $n$ examples, observe
$$
 X\sim{\rm Unif}([0,1]^d),\qquad T\sim{\rm Unif}([1,2]),\qquad
 Y=g(G_T X)+\xi.
$$
Take $X,T$ independent and the noise conditionally centered with uniformly bounded second moment. For lower bounds use independent fixed positive variance Gaussian noise. Multiple commands each get their own such sample, with a common $g$. Let $H$ be a fixed positive horizon. The results concern expected integrated squared error under fresh uniform starts. The state loss uses lifted coordinates, including the winding count.

Fix a known vector $w$ of finitely many smooth weights supported inside $[1,2-b]$ for a fixed $b>0$. Assume
$$
 A(x)=\int w(r)g(G_r x)\,dr,\qquad
 \inf_x\sigma_{\min}(DA(x))\ \ge\ \gamma>0.                 \tag{1}
$$
Use the smallest singular value on the **input** dimension. Write $p=d-1$, $h_*=n^{-1/(2s+d+2)}$, $R_*=h_*^{2s+2}$. Constants may depend on all fixed bounds, including the weights, $\gamma$ and $H$. The following are upper bounds for any such fixed problem. Matching lower orders refer to nondegenerate classes containing the smooth examples below, with weights and bounds fixed independently of $n,t$.

* **Velocity.** For every dimension the squared rate is $h_*^{2s}$.
* **State in dimensions $d\ge2$.** For a query $0<t\le h_*$ the squared rate is $t^2 h_*^{2s}$. For $h_*<t\le H$ it is
$$
 \begin{cases}
 R_* & p<s,\\
 R_*[1+\log(t/h_*)]^{2/3}&p=s,\\
 t^2(nt^3)^{-2s/(2s+p)} & p>s .
 \end{cases}                                                  \tag{2}
$$
At $p=s$ the [multiscale alternatives](endpoint_critical.md) attain the logarithmic factor. No speed floor is assumed here.
* **State in dimension one.** Without a speed floor the squared rate is $\min(t^2 h_*^{2s},t^{2/(2s+1)}n^{-2s/(2s+1)})$. With a speed floor use (2) and its small-time branch.
* **Unknown scalar after a fixed number of commands.** For any fixed finite alphabet and a bounded number of segments of bounded duration, $n$ examples per command and (1) for each, the worst-case squared rate is $n^{-2s/(2s+d)}$. A change of command is allowed after every segment. The constants need not be uniform as the number of changes grows.

In particular, with $s=d=2$ the class permits learning the full map at a fixed time with error $O(n^{-3/4})$ in squared loss. Predicting the unknown scalar can still cost order $n^{-2/3}$. This difference comes from the smoothness of the motion and the added cost of learning the sensor. Direct observation of the state on the **same restricted class of motions** is at least as favorable in these rate bounds. Comparing partial observations under (1) with full observations under unrestricted dynamics would silently change the class.

## Why local information is sufficient

By Taylor expansion and the uniform second derivative bound, there is an $r_0>0$ with
$$
 (\gamma/2)|z-z'|\le |A(z)-A(z')|\le B |z-z'|
 \qquad \text{if } |z-z'|\le r_0 .
$$
The lower inequality follows by bounding the change of the derivative along the segment. We only consider $0<t\le t_0$, choosing $t_0\le b$ small enough that any two candidate lifts with $\|Q-I\|_{C^s}\le C_0 t$ have pointwise distance at most $r_0$ and $\|DQ-I\|_\infty\le1/2$. Here $C_0$ can be fixed to include all true flows by the variational equations. The lifted straight-line interpolants from the identity to such a $Q$ have uniformly bounded inverse density. Define
$$
 A_t(x)=\int w(r-t)g(G_r x)\,dr=A(G_t x),\qquad D_t=A_t-A.
$$
Thus local invertibility suffices with a uniform bound on the speed. For larger times compose smaller increments, recording the lift throughout.

For an explicit estimator let $P_h$ be the [kernel smoothing operator](endpoint_rates.md#estimation-by-shifting-the-weight) of order $s$. Estimate $P_h A$ by the sum over observations of the periodized kernel $K_h(x-X)w(T)Y$ divided by $n$. Estimate $P_h D_t$ using $w(T-t)-w(T)$ on the **same** examples. Denote these estimates by $\widehat A,\widehat D$. Minimize
$$
 \left\|\widehat A\circ Q-\widehat A-\widehat D\right\|_2
$$
over the above class of candidate maps. A countable dense subset and additive norm tolerance $t/n$ suffice. This construction is statistical and may be computationally costly. There is no inversion of a noisy, possibly self-intersecting surface.

To check the rate set $Z=\widehat A-P_h A$. Uniformly over the class,
$$
 \|Z\circ Q-Z\|_2\le C\min(\|Z\|_2,t\|DZ\|_2).
$$
Use change of variables for the first bound and integrate along the straight-line interpolants for the second. The approximation error $E=P_h A-A$ obeys $\|E\|_\infty\le Ch^s$. For $G=G_t$, the [smoothing commutator](endpoint_rates.md#estimation-by-shifting-the-weight) gives $\|P_h(A\circ G)-(P_h A)\circ G\|_\infty\le Ct h^s$. In the difference between the criteria at $Q$ and $G$, retain $(P_h A)\circ Q-(P_h A)\circ G$ together. Its norm is at least $(\gamma/4)\|Q-G\|_2$ for small $h$ by $\|DE\|_\infty\le C h^{s-1}$. The two random composition errors are each controlled by the preceding uniform bound. Compare the minimized norm with its value at $G$ and use the triangle inequality. The resulting bound is
$$
 \mathbb E\|\widehat Q-G\|_2^2
 \le C\left(t^2h^{2s}+\frac{\min(1,t^2/h^2)}{n h^d}\right).    \tag{3}
$$
Here the integrated variances of $Z,DZ$ are bounded by $C/(n h^d)$ and $C/(n h^{d+2})$, respectively. The weight difference contributes $O(t^2/(n h^d))$ from $\widehat D$. Taking $h=h_*$ at $t\le h_*$ and $h=(nt^2)^{-1/(2s+d)}$ otherwise proves the small-time assertion and the unrestricted upper bound in one dimension. To estimate the velocity take $(\widehat Q-I)/t$ for $t\le h_*^s$ and use $\|(G_t-I)/t-v\|_\infty\le Ct$.

## A finite list and a small-speed volume bound

The [finite-list proof](endpoint_selection.md#directional-comparisons) also applies. For a periodic vector test $f$ of the dimension of $w$, use
$$
 Z_Q(f)=Y\,[w(T)^\top P_Q f(X)-w(T-t)^\top f(X)],
 \qquad P_Q f=(f\circ Q^{-1})|\det DQ^{-1}|.
$$
Its expectation is $\langle f,A\circ Q-A_t\rangle$. Its variance for bounded $\|f\|_2$ is at most $C\min(1,t^2(1+\|Df\|_2^2))$ by the interpolant bound. As in the list proof, estimate a coarse $A_0$ with first derivative error below $\gamma/4$ by fixed-degree trigonometric approximation and block means on independent pilot data. The exceptional probability is exponentially small. Use $(A_0\circ Q-A_0\circ P)/\|Q-P\|_2$ between two different candidates, in **all** dimensions. Local lower Lipschitz bounds suffice everywhere in that proof. In particular a list of $N$ candidates with $\log(2N)=o(n)$ and a member within distance $u$ of the true map gives a selection risk at most $C(u^2+\log(2N)/n)$. This last conclusion also follows by using the constant variance bound alone in the tournament.

For any $0<a\le1$,
$$
 \boxed{\left|\{x:|v(x)|\le a\}\right|\le C a^{d-1}.}           \tag{4}
$$
Indeed $|G_r x-x|\le C |v(x)|$ on this horizon by Grönwall. Hence at those points $A(x)$ is within $C a$ of the bounded line segment of vectors $g(x)\int w$. Cover the segment by $O(a^{-1})$ balls of radius $a$ and partition the torus into a fixed finite number of patches of diameter below $r_0$. In each patch, points mapping into one enlarged ball have diameter at most $C'a$ by (1), so occupy volume at most $C''a^d$. Sum these bounds. This explains both the improvement when $d\ge2$ and the exception in dimension one.

## Counting possible short maps near slow regions

Here $d\ge2$. This step is needed because (4) still allows actual zeros of the velocity. We show that the covering bound from the [speed-floor proof](endpoint_speed.md#entropy-using-elapsed-time-as-a-local-coordinate) remains valid. For $0<u<t\le t_0$ put
$$
 \mathcal E(u,t)=
 \begin{cases}
 u^{-d/(s+1)}&p<s,\\
 u^{-1}[1+\log_+(t u^{-1/(s+1)})]&p=s,\\
 u^{-p/s}t^{p/s-1}&p>s .
 \end{cases}                                                 \tag{5}
$$
Take a last dyadic scale $a_0\asymp(u/t)^{1/s}$. At dyadic speeds $a\ge a_0$ through the common speed bound, mark small grid cubes of side comparable to $\delta a$ which meet $\{a\le |v|<2a\}$. Also mark a last set at scale $a_0$ covering $\{|v|<a_0\}$. By Lipschitz continuity and (4), each set uses at most $C/a$ cubes, even though the ambient grid can have order $a^{-d}$ cubes. Recording the marked cubes and a finite choice of direction on each costs at most $C a_0^{-1}(1+|\log a_0|)$ in log cardinality. Constants absorb the finitely many scales with $a>1$.

In a regular marked cube with center $x_c$, pick a coordinate with velocity component of magnitude at least $c a$ at the center. This is possible for $\delta$ small. Use scaled coordinates $z=(x-x_c)/a$. The scaled field
$$
 V(z)=v(x_c+a z)/a
$$
on a fixed box has bounded $C^s$ norm and speed bounded below on a small box. Its degree-$s-1$ Taylor polynomial $P$ at zero has bounded coefficients, and $\|V-P\|_{C^s}\le C a^{s-1}$ on a fixed larger box. For derivatives of order $s$ this follows directly from scaling, and for lower orders by Taylor's formula. Work for fixed short positive and negative times on nested boxes so that the polynomial and original flows stay inside the larger box. The boxes and time limits can be chosen uniformly by their speed bounds. Choose $\delta$ and $t_0$ small enough for the following charts to cover each marked cube with room to shift time by $t$.

Let $\Psi$ be the flow of $V$ from the corresponding coordinate section, in variables $(z',r)$ with $p$ transverse coordinates, and $\Psi_P$ the flow of $P$ from the same section. The inverse chart bound on the inner box is uniform, as in the [speed-floor proof](endpoint_speed.md). In physical coordinates the difference $F=a(\Psi-\Psi_P)$ satisfies
$$
 \|F\|_{C^s}+\|\partial_r F\|_{C^s}\le C a^s.                 \tag{6}
$$
For details, use the equation for the difference with right hand side $(V-P)\circ\Psi + P\circ\Psi-P\circ\Psi_P$. The first term is $O(a^{s-1})$ through $s$ derivatives since $\Psi$ has bounded derivatives. In the second term the polynomial has uniformly bounded derivatives through $s+1$ on the box. For transverse derivatives through order $s$, the chain and product rules bound each difference by a constant times the sum of differences through that order. Integration and Grönwall give $O(a^{s-1})$. Applying the time equation successively gives the mixed derivatives of the differences through order $s$, then the derivatives of the time derivative through order $s$. Multiply by $a$. The polynomial part is essential. A bound merely by the chart diameter $O(a)$ could overcount the slow regions.

Encode the finitely many coefficients of $P$ to precision $c u/t$ on every marked cube. The resulting physical chart errors and their first time derivatives are $O(a u/t)$ by the same argument. They cost $O(u)$ in the norm
$$
 \|\Delta_t F\|_2 + t\|F\|_2,\qquad \Delta_t F(z',r)=F(z',r+t)-F(z',r).
$$
The extra log cardinality is $O(a_0^{-1}\log(2t/u))$. In the last set where no lower speed is required, encode these polynomial coefficients alone. For a trajectory starting at any point of such a cube the error in the physical displacement from replacing $V$ by $P$ is $O(t a_0^s)=O(u)$. The coefficient cost and rounding bound remain valid.

For the regular cubes use a fixed cutoff on the chart remainder as in the speed-floor proof. By (6) the Fourier ellipsoid has axes bounded by
$$
 C a^s\min(t,1/l)(|k|+l)^{-s},\qquad
 k\in\mathbb Z^p,\quad l=1+|j|,\quad j\in\mathbb Z .
$$
Consequently the log cardinality per cube to accuracy $u$ in the displayed difference norm is bounded by $C\mathcal E(u/a^s,t)$, using the axis count and volume estimate there. Constants multiplying the arguments only change the bound by a constant. Write $q$ for the inverse power of $u$ in (5). Since $sq>1$ for every $d\ge2,s\ge2$, summing over at most $C/a$ cubes per dyadic scale gives
$$
 \sum_a (C/a)\mathcal E(u/a^s,t)
 \le C'\mathcal E(u,t)\sum_a a^{s q-1}\le C''\mathcal E(u,t).
$$
The logarithm at the critical dimension can only decrease at scales $a<1$. The code for marks and polynomials costs no more in order, since $a_0^{-1}\asymp(t/u)^{1/s}$, $q>1/s$ and in the last regime $\mathcal E(u,t)\ge1/u$.

To verify the actual forecast error, take two fields with the same code and use the first field's chart for each marked regular region. At $x=x_c+a\Psi_v(z',r)$, put $U_w=G_t^w-I$. Their physical displacement difference is
$$
 a\Delta_t(\Psi_v-\Psi_w)
 + U_w(x_c+a\Psi_w)-U_w(x_c+a\Psi_v).
$$
The Lipschitz constant of $U_w$ is $O(t)$. Change variables in the first chart, with volume factor at most $C a^d$, to bound integrated squared error on this cube by $C a^d u^2$. The second chart only needs to be defined on the same parameter box. Summing gives $C u^2\sum_a a^{d-1}\le C'u^2$. The last set has uniform error $O(u)$. Representatives of occupied codes are therefore an admissible list with log cardinality at most $C\mathcal E(u,t)$.

Take $u^2$ equal to the desired upper bound in (2) or its critical version, on $h_*\le t\le t_0$. Then $\mathcal E(u,t)\le C n u^2$ as in the speed-floor calculation, and $u=o(t)$ uniformly. Use the list selector to finish the upper bound. For $t>t_0$, divide by one fixed large integer, estimate the smaller increment, and compose. All estimated maps have uniform Lipschitz bounds and all true maps have uniformly bounded changes of density. Telescoping thus preserves squared error up to a constant. This proof establishes existence of an estimator, with no claim of an efficient implementation.

## Hard alternatives with a scalar sensor

For $d\ge2$ take the smooth reading $g(x)=\lambda_0\sum_{i=1}^d\cos(2\pi x_i)$ with $\lambda_0>0$ fixed. Consider translations in direction $(1,2,\ldots,d)$ with scalar speed $c$ varying over a fixed compact interval inside $(0,\infty)$. Choose $2d$ equally spaced times strictly inside the permitted interval. For spacing $\delta$ small enough, the complex numbers $\exp(\pm 2\pi i j c\delta)$, $j=1,\ldots,d$, are distinct simultaneously for all these speeds. The $2d$ time evaluation rows of the sine and cosine basis have a uniform positive least singular value by the Vandermonde formula, the real change of basis and compactness. Evaluating the gradients of $g(G_r x)$ on these times amounts to multiplying this matrix by $d$ disjoint unit sine-cosine coefficient pairs, scaled by $2\pi\lambda_0$. Hence (1) holds uniformly in $x,c$ for sufficiently narrow fixed smooth bump averages around the times. The same conclusion persists with a fixed smaller $\gamma$ under sufficiently small uniform $C^1$ perturbations of the field and reading, by continuous dependence of the flow and its first derivative at the smooth base family.

Use coordinates $x_1=z_1$ and $x_j=j z_1+z_j$ for $j>1$. This is a unimodular torus change preserving volume and distorting derivatives and distances by fixed factors. In $z$ the translations run along the first axis. Apply the [rectangular conjugacy alternatives](endpoint_speed.md#two-kinds-of-hard-alternatives) in these coordinates, choosing the fixed perturbation amplitude sufficiently small for (1). All upper bounds on neighboring Gaussian divergences remain valid by the Lipschitz bound on $g$. All state and velocity separations survive the fixed linear change. This gives the small-query and velocity lower bounds and the two noncritical orders in (2). Apply the same change of coordinates to the [multiscale construction](endpoint_critical.md) when $p=s$. The sensor is even fixed across these alternatives.

For $d=1$ take $g(x)=\sin(2\pi x)$ and a smooth periodic velocity $v_0$ which vanishes on a closed interval around zero and is strictly positive elsewhere. Choose the interval small enough that $|g'|$ is bounded below there. At every start there is a time in the interior of $[1,2-b]$ with $g'(G_r x)DG_r(x)\ne0$. Stationary points have this property at every time. The other trajectories are nonconstant and the zero set of $g'$ is discrete. By continuity and compactness finitely many narrow smooth time weights give (1). The bound persists under small $C^1$ perturbations.

Add a positive constant $c$ uniformly small and perform the [unrestricted one-dimensional construction](endpoint_rates.md#why-the-powers-are-necessary) in a strictly smaller subinterval of the flat part. More precisely, conjugate the flow of $v_0+c$ by the bump map $H_\sigma$ using only cubes contained in that subinterval, still a fixed fraction of all cubes. There the base velocity is $c$, and the perturbation is zero everywhere else. Use $c=c_0\min(1,1/(kt))$ with $c_0$ small. The conjugated velocity is uniformly close in $C^1$ to $v_0$ by smallness of $c_0$ and the bump amplitude parameter. The central test patches stay in the affine bump region for length $t$. For long observations the conjugated endpoints are within $C A_0$ of the unperturbed ones by bounded derivatives of the base flow, with changes between neighbors possible only at the same start or endpoint events as before. Thus both the divergence and the short-time separation estimates used in that lower bound apply. If a positive speed floor is imposed instead, the translation proof works directly with $d=1$ and the speed-floor entropy proof needs no change.

## Recovering the reading after unfamiliar commands

For a fixed number of commands the fitted state error in squared norm is at most $C R_g$ with $R_g=n^{-2s/(2s+d)}$. It suffices here to use (3), dividing a longer command into a fixed number of small steps. The same bound holds after composing different commands by telescoping with the outer fitted maps Lipschitz and using the bounded density of the true inner maps.

Use fresh observations from one of the commands to learn $g$, reserving a fixed fraction of examples for this purpose. From the remaining data estimate maps $Q_r$ for $1\le r\le 2$. Each is a diffeomorphism with Jacobian and inverse Jacobian bounded uniformly. They can be chosen on a fixed grid of spacing at most $\sqrt{R_g}$ and used at nearest times. This avoids a measurable-selection issue and changes the integrated squared error by at most order $R_g$. For any Fourier wave $e_k$ use the held-back sample average of
$$
 Y\,\overline{e_k(Q_T X)}\,|\det DQ_T(X)|
$$
as its sensor coefficient. Conditional on the maps this has variance at most $C/n$ and mean the coefficient of
$$
 \widetilde g(z)=\int_1^2 g(G_r(Q_r^{-1}z))\,dr.
$$
By Jensen, change of variables and the Lipschitz bound on $g$, the expected squared distance between $\widetilde g$ and $g$ is at most $C R_g$. Sum coefficient variances through frequency radius $\lceil n^{1/(2s+d)}\rceil$ and use Parseval for this bias and the ordinary $C^s$ tail of $g$. This gives $\mathbb E\|\widehat g-g\|_2^2\le C R_g$. Evaluating the difference at the **estimated** final state costs only a constant factor by the inverse Jacobian bound, even though the map and fitted reading are dependent. Evaluate the remaining state error through the Lipschitz true $g$. These two bounds prove the asserted scalar upper bound for unseen command sequences.

For the lower bound fix motions satisfying (1) with slack, for example the translations above for every command. Perturb the reading in each cube of side $1/k$ by an independent smooth signed bump of amplitude $\lambda k^{-s}$ with $k=\lceil n^{1/(2s+d)}\rceil$. A small fixed $\lambda$ preserves the rank assumption. The integrated separation in each cube is of order $\lambda^2 k^{-2s-d}$ by invariance of the uniform start under the fixed translations. Neighboring data laws have divergence at most $C n\lambda^2 k^{-2s-d}$, including a fixed number of commands. The two-point testing argument summed over cubes gives $c R_g$. The common translation example suffices for a worst-case result. With different fixed diffeomorphic motions and rank slack, two-sided bounds on all densities give the same argument.

## Limitations and connections

A local observability condition is classical. [Krener and Ide](https://www.math.ucdavis.edu/~krener/101-125/125.CDC09.pdf#page=1) study local singular values of the map from the initial condition to an observed trajectory. Our compressed derivative uses a fixed finite family of time integrals. The initial state is recorded, and each integral is estimated across independent preparations. [Reconstruction of Network Dynamics from Partial Observations](https://epubs.siam.org/doi/full/10.1137/24M1655780) treats inference of node trajectories in a network with known dynamical equations. In this design both motion and readout are unknown. See the [broader review](endpoint_related.md) for weak equations and related rate results. No priority claim is intended.

A small singular value of one finite regression matrix is a warning about a numerical method. It does not logically imply failure of (1), or vice versa for a large singular value of a restricted dictionary. The pilot's Blind sign pair gives an exact obstruction for a particular experiment. Rank (1) is a sufficient condition for the positive results. The constants can diverge as a sensor loses sensitivity, the design assumes accurately known starts, and the statistical existence proof involves very large lists of maps. These results do not imply a particular neural model will find the right map by minimizing its training error.
