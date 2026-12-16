# Which times does a learned flow get for free?

Research draft, 15 December 2026 UTC. This argument grew out of a [special observation model](duration_spectrum.md). The conclusion here applies to fully observed autonomous dynamics. It allows different generators, different orbits, dissipation over a bounded horizon with bounded density change, and a fitted model that need only approximately compose. There is no periodicity assumption on the dynamics or their trajectories. Periodicity will enter in the proof through one observed duration.

**Example.** Suppose we see transitions at times $1$ and $\alpha$ in the same units. Assume a bounded smooth class of flows, start-state coverage and stable short transitions as specified below. With an irrational $\alpha$, perfect population data at these two times determine the answer at every other time. Yet a fixed multiple of their small mean-square errors suffices at time $t$ precisely when $t=m+n\alpha$ for integers $m,n$. An ideal flow model alone cannot change this. Varying one training duration over an interval restores a uniform linear guarantee throughout a bounded horizon. The result also quantifies the intermediate cases.

## Setup

Let $X$ be a bounded subset of a real Hilbert space with start distribution $\mu$. Write $G_t:X\to X$ for the true dynamics, $G_0=I$, $G_{u+v}=G_u\circ G_v$. Write $F_t:X\to X$ for a learned update with $F_0=I$. Time is rescaled so one observed duration is one. Use the state norm in the ambient space, for example chord distance on a product of circles. A constant input command can be fixed throughout the argument.

Define two population discrepancies using the norm in $H=L^2(\mu)$ of vector-valued maps.
$$
 d(t)=\|F_t-G_t\|_H,\qquad
 c(t)^2=\int_0^{3-t}\|F_{r+t}-F_r\circ F_t\|_H^2\,dr,\qquad 0\le t\le2 .
$$
Computing the second requires only start states and calls to $F$. It is zero for a semigroup. It tests a given duration $t$ against a range of other durations. A split test only at $t=1$ is insufficient.

Assume the following fixed bounds.

1. For $0\le u\le3$ the density of $(G_u)_\#\mu$ relative to $\mu$ is bounded above and below by positive constants. Volume-preserving dynamics with the uniform reference satisfy this. On a compact manifold a positive bounded density bounded away from zero and a smooth flow of diffeomorphisms with bounded Jacobians in both directions suffice.
2. The maps $F_u$ are uniformly Lipschitz in state for $u\le3$. For $0\le u\le b$, some fixed $0<b\le1/2$, require $\|F_u(x)-F_u(y)\|\ge a\|x-y\|$ with $a>0$. For example a residual $I+uN_u$ with $\sup\operatorname{Lip}(N_u)\le L$ has this property when $bL<1$. No inverse step is used at evaluation.
3. For an integer $s\ge1$ the curve $D(u)=F_u\circ G_{3-u}$ on $[0,3]$ has bounded $H^s([0,3];H)$ norm. This is a square-integrability bound on the curve and its time derivatives through order $s$. Uniformly bounded smooth derivatives of the two maps in time and state through this order suffice by the chain rule. The linear criterion below needs no derivative bounds.

For a probability law $\nu$ of other training times on $[0,2]$, write
$$
 E=d(1)^2+c(1)^2+\int(d(z)^2+c(z)^2)\,d\nu(z),
 \qquad D_j=\int\sin^2(\pi jz)\,d\nu(z),\quad j\ge1 .
$$
This weights one anchor group and the other durations equally, up to a common constant. The original observations can all be at times in $[1,2]$. Uniformly comparable changes of weights change only constants. We work at population level throughout.

## Result for one query

Define
$$
 B_s(t,\epsilon)=\sup_{j\ge1}\sin^2(\pi jt)\min\{j^{-2s},\epsilon/D_j\}.
$$
Use $\epsilon/0=\infty$. For $E\le\epsilon\le1$ and $0\le t\le2$,
$$
 \boxed{\displaystyle d(t)^2\ \le\ C\left[c(t)^2+t^2\epsilon+B_s(t,\epsilon)\right].}\tag{1}
$$
Here and below constants may depend on the fixed bounds and $s$. They are independent of the training law, accuracy, frequency and query. There is a **matching worst case for exact semigroups** already on the two-dimensional torus with area measure. More precisely, for bounded classes containing the smooth examples in the lower-bound proof and consisting only of semigroups,
$$
 \boxed{\displaystyle \sup_{E\le\epsilon} d(t)^2\ \asymp\
 \min\{1,t^2\epsilon+B_s(t,\epsilon)\}.}\tag{2}
$$
For exact flows with uniform spatial Lipschitz and start-density bounds at all positive times this also holds for $0\le t<\infty$. On a fixed bounded time range above two the same statement holds with corresponding bounds on that range. Strong contraction to a small region or chaotic expansion can make the required constants large or invalidate a uniform-in-horizon conclusion. A narrower class, for instance constant velocities alone, need not admit the lower bound.

An immediate consequence, also without the smoothness assumption, is a linear comparison $d(t)^2\le C_t[E+c(t)^2]$ for all models if
$$
 \sup_{j\ge1}\sin^2(\pi jt)/D_j<\infty .
$$
Use $0/0=0$. The condition is necessary for any class containing the exact shear examples at arbitrarily small amplitudes. If $\nu$ has finite positive support $z_1,\ldots,z_m$, it is equivalent to
$$
 \boxed{\displaystyle t\in\mathbb Z+\sum_i z_i\mathbb Z.}\tag{3}
$$
The bound has constants that can grow with the integer coefficients. The [weighted Cesàro proof](duration_spectrum.md#what-a-finite-set-can-certify) applies word for word with the positive weight $4^z$ removed. A probability law with any positive absolutely continuous component has $\inf_j D_j>0$, by integrating the cosine and using $L^1$ approximation. It thus gives a uniform bound on the entire interval. Every purely atomic law, including countable ones, has $\inf_jD_j=0$. Approximate the first finitely many atoms simultaneously by pigeonholing multiples modulo one and make the remaining mass arbitrarily small.

## Proof of the upper bound

The curve $D(u)$ uses the truth for time $3-u$, then the model for time $u$. For $r,r+t\in[0,3]$, $t\ge0$, its difference is
$$
 D(r+t)-D(r)=(F_{r+t}-F_r\circ G_t)\circ G_{3-r-t}.
$$
Insert $F_r\circ F_t$. By the density and Lipschitz bounds,
$$
 \int_0^{3-t}\|D(r+t)-D(r)\|_H^2\,dr\le C[d(t)^2+c(t)^2].\tag{4}
$$
Conversely, for $I=[b/2,b]$ the lower Lipschitz and density bounds give
$$
 d(t)^2\le C\left[c(t)^2+\int_I\|D(r+t)-D(r)\|_H^2\,dr\right].\tag{5}
$$
Indeed at each $r\in I$ the discrepancy of $F_r\circ F_t$ and $F_r\circ G_t$ bounds $a d(t)$ from below. This is the only use of the lower Lipschitz bound. Integration across $I$ avoids evaluating a norm at an isolated start time.

When the anchor is accurate and composes, $D$ nearly repeats one unit later by (4). Make a smooth periodic surrogate. Choose a smooth scalar function $\chi$ on $[0,1]$ equal to zero near zero and one on $[b/2,1]$, taking values between zero and one. Put
$$
 P(r)=\chi(r)D(r)+(1-\chi(r))D(r+1),\qquad 0\le r\le1,
$$
and extend with period one. The seam agrees on a neighborhood because both sides use the same piece of $D$ near one. All derivatives through order $s$ remain bounded in the required norm. The curve $P$ can leave the state space. It is only an auxiliary function in the ambient Hilbert space. Comparing blocks of length one by (4), at most two translations apart, gives
$$
 \int_0^3\|D-P\|_H^2\le C[d(1)^2+c(1)^2].\tag{6}
$$
In particular $P=D$ on $[b/2,1]$.

Write $A(t)=\int_0^1\|P(r+t)-P(r)\|_H^2\,dr$. By (4) and (6), $\int A(z)\,d\nu(z)\le CE$. For $0\le t\le1/2$, $r,r+t\in[b/2,1]$ whenever $r\in I$, so (5) costs no anchor discrepancy. For $1/2<t\le2$, (6) costs at most $CE\le4Ct^2E$. Together
$$
 d(t)^2\le C[c(t)^2+t^2 E + A(t)].\tag{7}
$$
This step retains the small-time factor, needed for controlling the derivative at zero.

For the complex Fourier coefficients $P_j$ in the complexification of $H$, Parseval gives
$$
 A(t)=8\sum_{j\ge1}\sin^2(\pi jt)\|P_j\|_H^2,\qquad
 \sum_{j\ge1}D_j\|P_j\|_H^2\le CE,\qquad
 \sum_{j\ge1}j^{2s}\|P_j\|_H^2\le C .
$$
Only the last inequality uses derivatives. The linear criterion follows immediately. For the sharper result bound $\sin^2(\pi jt)$ by $B_s(t,\epsilon)(j^{2s}+D_j/\epsilon)$ and sum to obtain (1).

For exact flows at $t=k+u$, integer $k\ge0$ and $0\le u<1$, replace the $k$ unit maps one at a time and then the $u$ map. Each error is evaluated on a true prefix and propagated by a fitted suffix. The assumed density and spatial bounds give $d(t)\le C(k d(1)+d(u))$. Periodicity gives $B_s(u,\epsilon)=B_s(t,\epsilon)$. Bounded state diameter gives the cap by a constant.

## Sharpness on ordinary smooth flows

Use $X=(\mathbb R/\mathbb Z)^2$ embedded as a pair of unit circles. For any positive integer $j$ let $p(x)=w\sin(2\pi jx)$ and set
$$
 G_t(x,y)=(x+t,y),\qquad
 F_t(x,y)=(x+t,y+p(x+t)-p(x))\pmod1.
$$
These are exact autonomous flows with generators $(1,0)$ and $(1,p'(x))$, preserve area and have uniformly bounded spatial derivatives of first order when $j|w|$ is bounded. For $|w|\le c j^{-s}$ the curve $D$ satisfies the required derivative bounds uniformly in $j$ by the chain rule. The anchor maps agree. Orthogonality of sine and cosine and comparability of chord and small angular displacement give
$$
 d(z)^2\asymp w^2\sin^2(\pi jz)\qquad\text{for every }z.
$$
Choose $w=c\min(j^{-s},\sqrt{\epsilon/D_j})$ with a small fixed $c$. Then $E\le\epsilon$ and taking the supremum gives the spectral term. The same example shows necessity of the linear criterion.

For the other term use the same $G$ and $F_t(x,y)=(x+t,y+vt)$ with $v=c\min(\sqrt\epsilon,1/t)$ for $t>0$. Choose this one constant velocity for the whole flow. Its training loss is at most $\epsilon$ for small fixed $c$, and $d(t)^2\gtrsim\min(1,t^2\epsilon)$. The larger of the two examples gives a constant times the sum subject to the cap. At $t=0$ both errors vanish.

## Recovering the vector field

For exact flows differentiable at zero in $H$ let $f,g$ denote the ambient velocities. From (7) and $\sin^2(\pi jt)\le\pi^2j^2t^2$,
$$
 \boxed{\displaystyle
 \sup_{E\le\epsilon}\|f-g\|_H^2\asymp
 \epsilon+\sup_{j\ge1} j^2\min(j^{-2s},\epsilon/D_j).}\tag{8}
$$
Divide by $t^2$ and take the limit. The upper bound is uniform in $t$ before passing to the limit. The lower bounds follow by differentiating the same two examples. For approximate flows the upper bound includes $C\liminf_{t\downarrow0}c(t)^2/t^2$, assuming the velocities exist. Without further regularity this term can be large. For $s=1$ the worst-case vector field need not converge even with a continuous spread of training intervals.

In a smooth class $s>1$, a continuous spread gives worst-case query error of order $\epsilon$ on $[0,1]$ and worst-case squared velocity error of order $\epsilon^{(s-1)/s}$. One extra badly approximable irrational time, for example $1+(\sqrt5-1)/2$, gives orders $\epsilon^{s/(s+1)}$ and $\epsilon^{(s-1)/(s+1)}$ respectively. Use $D_j\gtrsim j^{-2}$ and a pigeonhole approximant with $D_j\lesssim J^{-2}$ for $j\le J$ comparable to $J=\lceil\epsilon^{-1/(2s+2)}\rceil$. For worst-case queries pick $t=1/(2j)$. These are deterministic moduli given a population error budget. Estimating the errors or the predictor from noisy finite data is a separate problem.

## Limitations

The full state and fixed command matter. If a Transformer stores history outside the measured state, a split must propagate that memory before the composition term has the stated meaning. The density condition can fail when training covers one trajectory. With even a single missing region a small measured error need not bound the error after visiting that region. Fixed constants also matter. The smoothness bound on the joined path can grow with neural width and weights or with the physical frequency. The result alone cannot rank two unconstrained networks. A zero composition defect is compatible with the entire lower-bound construction.

See [related work on sampling and flow consistency](flow_related.md). The bounds here are working derivations for review.
