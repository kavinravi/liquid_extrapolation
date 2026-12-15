# How much state does parallel evaluation of a scalar flow require?

14 December 2026 UTC. Working result in real arithmetic. These are representation and approximation claims for a known plant. The separate [architecture experiments](sweeps.md) ask what is learnable from samples.

Consider a scalar actuator whose drive $u$ is constant within each token, with $|u|\le 1$, duration $t\ge 0$, and initial state $x\in[-1,1]$. Write $F_w(x)$ for the state after any finite word $w$ of tokens. We want to approximate this map uniformly in $w,x$, including arbitrarily short, long and numerous holds. Keep $\lambda,\beta>0$ fixed. Compare
$$
 \dot z=g_u(z),\qquad
 g_u(z)=
 \begin{cases}
 \lambda(u-z)(1+\beta (u-z)^2)&\text{cubic},\\
 \lambda(u-z)(1+\beta |u-z|)&\text{absolute}.
 \end{cases}
$$
Both preserve the interval and contract differences by at least the factor $e^{-\lambda t}$. A scalar sequential model can execute either exactly. We ask what happens when the incoming state has yet to be supplied to a block of tokens. This is relevant whenever a parallel prefix algorithm computes a result for a later block independently of earlier blocks.

## Results and scope

An **independent block summary** is a continuous encoder of a word into $\mathbb R^d$ and a decoder receiving just this summary and the incoming state. The encoder can depend on length. It must be continuous in the drive amplitudes at fixed lengths and times. The decoder can be arbitrary. A continuous associative scan with a state action supplies such a summary. More generally a retained summary can be expensive to compute or apply.

A separate complexity measure counts **recurrent coordinates** in a single input-conditioned affine recurrence, with a fixed affine terminal readout. Each update is $h\mapsto A_{u,t}h+b_{u,t}$ with continuous token-local coefficients. Initialization may be any function of $x$. Storing the product for a block can take quadratically many scalars in the state width. The two complexity measures need not coincide.

| Model and uniform goal at small $\epsilon$ | Cubic | Absolute |
| --- | --- | --- |
| Least dimension of an independent block summary | $\Theta(\log(1/\epsilon))$ | $\Theta(\epsilon^{-1/3})$ |
| Least affine recurrent width with affine readout | $\Theta(\log(1/\epsilon))$ | At least $\Omega(\epsilon^{-1/3})$ by the block argument |
| Commuting linear parts and an arbitrary function of $d$ fixed final projections | $d=\Omega(\log(1/\epsilon))$ | $d=\Omega(\epsilon^{-1/3})$ |

The upper bound for the cubic recurrence below is constructive. The matrices need not commute. It handles terminal values and averages over each token, and gives a composable block product using $O(\log^2(1/\epsilon))$ scalars. The matching logarithmic **summary** upper bound uses a different representation. Neither upper bound for summaries alone asserts associativity at that dimension. The projection lower bounds allow the preceding hidden state to have any finite width. A linear readout with commuting transitions has a stronger, fixed positive error floor from [just four histories](order_reversal.md).

All lower bounds here already hold on some **fixed** time horizon as commands get short. The constructions use genuine continuous amplitudes. The model may know the starting state via a prefix from rest, and the target can be an observed mean instead of an endpoint. We explain both reductions below. Neither a layer that attends across a proposed block boundary nor a stack with history-dependent later-layer inputs is covered by the token-local restriction.

## A uniform approximation by matrix products

The difficult issue with repeated projection is controlling error as the number of steps grows. Work backwards on scalar observables while applying the resulting matrices forwards to features. For a word of duration $T$, let $f_s(x)$ be the state at time $T$ started at $x$ at time $T-s$. Thus $f_0(x)=x$ and $f_T=F_w$. When extending the suffix backwards into a token with drive $u$, compose on the right by its short flow. On each open interval this gives
$$
 \partial_s f_s=g_u\,\partial_x f_s,\qquad
 \partial_s q_s=(g_u q_s)',\qquad \partial_s a_s=\langle 1,g_u q_s\rangle,
$$
where $q_s=f_s'$, $a_s=\langle 1,f_s\rangle$ and the real inner product uses $dx/2$ on $[-1,1]$. The fields are bounded on this domain. All variables are continuous across switches.

Let $P$ be orthogonal projection onto polynomials of degree $<m$. Solve the projected equations with $q_m(0)=1$, $a_m(0)=0$,
$$
 \dot q_m=P[(g_u q_m)'],\qquad \dot a_m=\langle 1,g_u q_m\rangle.
$$
The prime inside the projection denotes differentiation in $x$. For every real polynomial $v$ in the subspace, integration by parts gives
$$
 \langle v,P[(g_u v)']\rangle=
 \tfrac14 [g_u v^2]_{-1}^{1}+\tfrac12\langle v,g_u' v\rangle
 \ \le\ -\tfrac{\lambda}{2}\|v\|_2^2 .
$$
Both boundary contributions are nonpositive. The stability constant is independent of order, drive, durations and switching frequency. The same identity controls the integral of an additive error on the right-hand side. A scalar mean coordinate restores the constant lost under differentiation.

### Uniform analytic regularity for the cubic field

Write a complex state as $\xi+i\eta$. At any real drive,
$$
 \dot\eta=-\lambda\eta(1+3\beta(u-\xi)^2-\beta\eta^2).
$$
For $|\eta(0)|\le b<1/\sqrt{\beta}$, it follows that $|\eta(t)|\le b e^{-\lambda(1-\beta b^2)t}$. The real part stays bounded on every bounded initial strip segment. Once $|\xi|>1+\sqrt{3} b$ the real velocity points inward, by the factor $1+\beta(u-\xi)^2-3\beta\eta^2$. The polynomial ODE therefore has no finite-time escape on the strip, and each finite composition is holomorphic in its initial state by analytic dependence. Its derivative is the exponential of the integral of $g_u'$ along the trajectory. In particular
$$
 |q_s(x)|\le \exp\{-\lambda s+3\lambda\beta\int_0^s|\eta(t)|^2dt\}
 \le C_b e^{-\lambda s}.
$$
This bound holds uniformly over suffixes and complex initial states in the strip. No smallness condition on the real drive or $\beta$ is required.

Set
$$
 R_*=\beta^{-1/2}+\sqrt{1+\beta^{-1}}.
$$
Every Bernstein ellipse with parameter $1<R_0<R_*$ lies inside such a strip, since its imaginary semi-axis is $(R_0-R_0^{-1})/2$. For any $1<R<R_0$ we obtain
$$
 \|(I-P)q_s\|_{H^1}\le C_R R^{-m} e^{-\lambda s}.
$$
Here are the intermediate estimates. Substitute $x=(w+w^{-1})/2$ and use Cauchy's estimate on $|w|=R_0$. The Chebyshev coefficient of degree $j$ is bounded by $2 C_b e^{-\lambda s}R_0^{-j}$. The supremum of the derivative of the corresponding Chebyshev polynomial is at most $j^2$. Truncation at $m-1$ thus gives a polynomial $p$ with both value and derivative errors bounded by $C m^2 e^{-\lambda s}R_0^{-m}$. The projection of $q_s-p$ has no greater $L^2$ norm. Converting to a derivative bound costs just a polynomial in $m$. For example, a polynomial $v$ of degree $<m$ obeys $\|v\|_\infty\le m\|v\|_2$ by expansion in normalized Legendre polynomials, and $\|v'\|_\infty\le m^2\|v\|_\infty$ by Markov's inequality. Absorb all polynomial factors in $(R_0/R)^m$. This uses only the usual [ellipse approximation estimates](https://epubs.siam.org/doi/abs/10.1137/1.9781611975949.ch8).

### Stability of the full approximation

For $e=Pq_s-q_m$ the residual equation is
$$
 \dot e=P[(g_u e)'] + P[(g_u(I-P)q_s)'],\qquad e(0)=0 .
$$
The second term is bounded in $L^2$ by $C_R R^{-m} e^{-\lambda s}$. Applying the energy inequality on successive tokens gives
$$
 \|e(s)\|_2 \le C_R R^{-m} \int_0^s
 e^{-\lambda(s-t)/2}e^{-\lambda t}dt
 \le C'_R R^{-m}e^{-\lambda s/2}.
$$
The discarded part of the exact derivative satisfies the same upper bound. In particular the derivative error is integrable over every horizon, with integral at most $C''_R R^{-m}$. The mean error is bounded by that integral times a uniform field bound. Reconstructing $f_m$ as the primitive of $q_m$ with mean $a_m$ now gives
$$
 \boxed{\displaystyle\sup_{w,x}|F_w(x)-f_{m,T}(x)|\le C_R R^{-m}}\qquad (1<R<R_*).
$$
Indeed the sup norm of a mean-zero primitive is at most twice the $L^2(dx/2)$ norm of its derivative. The estimate also bounds every current-token mean since it holds at each intermediate endpoint. The number of steps never multiplies this error.

The limiting exponential base is sharp **within degree-$m$ polynomial dependence on the incoming state**. For a zero drive of duration $t$ the exact map is
$$
 \phi_t(x)=\frac{a_t x}{\sqrt{1+b_t x^2}},\qquad
 a_t=e^{-\lambda t},\quad b_t=\beta(1-a_t^2).
$$
For any $R>R_*$ we can fix $t$ large enough that the singularities $\pm i/\sqrt{b_t}$ lie strictly inside the ellipse of parameter $R$. Uniform $O(R^{-m})$ polynomial approximation for this one function would force holomorphic extension into that ellipse. To see this, differences of successive approximants have Chebyshev coefficients bounded by twice the real sup norm of the difference. Their series converges normally on every smaller ellipse by the same substitution, a contradiction. For the uniform error over all words, the limsup of the $m$th root is consequently $1/R_*$. For the tested $\beta=3$, $R_*=\sqrt 3$. This constant need not apply to rational functions or arbitrary learned encoders.

### Implementation as a scan

Choose $B_j(x)=\sqrt{2j+1}\,P_j(x)$, $j=0,\ldots,m-1$, where $P_j$ here is the Legendre polynomial. The column of observable coefficients consists of its mean followed by coefficients of its derivative. The initial observable $x$ has coefficient column $c=(0,1,0,\ldots)^\top$. Define
$$
 L_u=\begin{pmatrix}0&b^\top\\0&A\end{pmatrix},\qquad
 b_j=\langle 1,g_u B_j\rangle,\quad A_{ij}=\langle B_i,(g_u B_j)'\rangle .
$$
Initialize the **row** $h(x)$ with a one and the mean-zero primitives of the $B_j$ evaluated at $x$. Update it in chronological order by $h\gets h\exp(tL_u)$, and read $hc$. This follows from working backwards on the column for the suffix. For $w=(u_1,t_1),\ldots,(u_k,t_k)$ the result is $h(x)\exp(t_1L_{u_1})\cdots\exp(t_kL_{u_k})c$. A prefix product can be formed with a tree. The first coordinate stays one, so the other $m$ form an affine recurrence. Add a final column $c$ to $L_u$ and a bottom row of zeros to integrate the output. Reset that extra coordinate to zero at the beginning of a token to get its own interval integral, or carry it for cumulative output. For a positive duration divide by $t$ to get the interval mean. These exponential matrices have a dense multiplication cost. Parallel depth is only one measure of work.

For the smaller **summary** upper bound, keep the $m+1$ entries of the product times $c$. This is a continuous function of the word and works for every incoming $x$. The decoder evaluates the approximating polynomial by the same dot product. The full matrix product already establishes an upper bound for the recurrent width. Products of columns alone have no asserted composition rule.

### Connecting the lower bounds to architectures

We will construct continuously parameterized words $w(v)$ indexed by a sphere of dimension $k$, with the following two properties.

* Antipodal words have identical multisets of drive-duration pairs.
* For each $v$ some admissible incoming state $x$ separates $F_{w(v)}(x)$ and $F_{w(-v)}(x)$ by at least $\Delta_k>0$.

By [Borsuk–Ulam](https://arxiv.org/pdf/2401.02209#page=1) a continuous map of this sphere to $\mathbb R^d$, $d\le k$, identifies some antipodal pair. Equivalently apply the odd-map form to the difference of the two encodings, padding with zeros. We use this as follows.

1. For an independent block summary, a collision forces equal predictions at every $x$. Uniform error below $\Delta_k/2$ requires $d>k$.
2. For an affine recurrence of width $D$ followed by an affine readout, the output on a block is an affine function of the incoming $D$ numbers. Its $D+1$ coefficients form a continuous summary independent of the prefix, even if the matrices do not commute. Hence $D+1>k$ is necessary.
3. Suppose all the matrices commute. The block acts as $h\mapsto M(v)h+b(v)$ with $M(v)=M(-v)$ by the shared multiset. Let $C$ be the fixed $d$-row projection before a possibly discontinuous nonlinear readout. Apply the theorem to $C b(v)$ alone. Equality on antipodes gives equal projected outputs for **every** incoming hidden state. Again $d>k$ is necessary. There is no restriction on how the prefix initializes $h$.

All arguments can include the same appended affine query in the projection. The separation below occurs on a compact interior interval of possible incoming states. They are reachable from rest at a fixed earlier time by a constant prefix drive. Indeed the extremal drives approach $\pm1$, and varying the drive is continuous. Appending a common query and observing its mean preserves separation up to a fixed factor. If $|g_u'|\le L$ on the real domain, two states at distance $a$ stay ordered and at distance at least $ae^{-Lt}$ during the next $t$ units of time. A fixed positive sensor gain multiplies this bound. One can also use a prefilled constant tracer as in the [order calculation](order_reversal.md).

## Why a cubic field needs logarithmically many coordinates

Fix time $T>0$, let $N=2m$ and use the equal partition $t_j=jT/N$. Write $\phi_t$ for the undriven flow above. For a unit vector $v\in\mathbb R^m$ set $w=(v_1,-v_1,\ldots,v_m,-v_m)$ and drive by $\alpha w_j$ during step $j$. The two signs of $\alpha$ just swap neighboring tokens. At $\alpha=0$ the derivative $D_w(x)$ of the final state with respect to $\alpha$ is
$$
 D_w(x)=\phi_T'(x)\sum_{j=1}^N w_j
  \left(\frac{1}{\phi_{t_j}'(x)}-\frac{1}{\phi_{t_{j-1}}'(x)}\right).
$$
Indeed the flow on a single token is $u+\phi_t(x-u)$. Its derivative with respect to $u$ is one minus its spatial derivative. Apply the chain rule through the rest of the trajectory.

We need a direction-independent lower bound. Fix $R\in(0,1)$, use incoming states in $[0,\sqrt R]$, and set
$$
 y=R-x^2,\quad r_j=\frac{b_{t_j}}{1+b_{t_j}R},\quad
 \sigma_j=a_{t_j}^{-1}(1+b_{t_j}R)^{3/2}.
$$
Then $1/\phi_{t_j}'(x)=\sigma_j(1-r_j y)^{3/2}$. Set $w_0=w_{N+1}=0$, $d_j=\sigma_j(w_j-w_{j+1})$ for $j=0,\ldots,N$. Restrict $v$ by **one homogeneous linear condition**, $\sum_j d_j r_j=0$. The remaining unit sphere has dimension at least $m-2$. Also $\|d\|_2\ge 2$ since the odd indices include $2\sigma_{2i-1}v_i$ and $\sigma_j\ge1$.

Choose $s_i=r_i/r_N$ and evaluate at $x_i=\sqrt{R(1-s_i)}$. The derivative vector up to the factors $\phi_T'(x_i)$ is $Kd$, with
$$
 K_{ij}=(1-\gamma s_i s_j)^{3/2},\qquad \gamma=R r_N\in(0,1).
$$
The power series of $(1-z)^{3/2}$ starts $1-\tfrac32 z+\tfrac38 z^2+\cdots$. All coefficients $c_l$ with $l\ge2$ are positive and $\ge4^{-l}$. For $l=2$ and $3$ check explicitly, then use $c_{l+1}/c_l=(l-3/2)/(l+1)$. The sole negative term vanishes by our condition. Put $V_{li}=s_i^l$ for $0\le l,i\le N$. The first moment of $d$ vanishes, so
$$
 d^\top K d = \sum_{l=0}^\infty c_l\gamma^l
     \left(\sum_i d_i s_i^l\right)^2
 \ge(\gamma/4)^N\|Vd\|_2^2.
$$

The nodes have spacing at least $a/N$ for some fixed $a>0$, since $r(t)$ has derivative bounded below on $[0,T]$. The sum of absolute coefficients of the Lagrange polynomial at node $s_i$ is at most
$$
 \frac{2^N(N/a)^N}{i!(N-i)!}\le (4e/a)^N.
$$
This follows by multiplying the factors $s-s_j$ in the numerator and using the spacings in the denominator. Thus $\|V^{-1}\|_2\le C^N$ for a fixed $C$. Cauchy–Schwarz, the derivative formula and the uniform positive lower bound on $\phi_T'$ give $\max_i|D_w(x_i)|\ge e^{-C_1 m}$, increasing $C_1$ to absorb the dimension factor. This step provides a quantitative rate beyond a proof of infinite rank.

The second derivative in $\alpha$ is uniformly bounded for $|\alpha|\le1$. For the residual field $G(r)=\lambda r(1+\beta r^2)$ the variations satisfy
$$
 \dot p=G'(u-z)(w-p),\qquad
 \dot q=-G'(u-z)q+G''(u-z)(w-p)^2
$$
with zero initial conditions. Since $|p|\le1$ and $G'\ge\lambda$, $|q|\le4\|G''\|_{\infty,[-2,2]}/\lambda$. Take $\alpha=\delta e^{-C_1m}$ for a sufficiently small fixed positive $\delta$. Taylor's estimate gives a gap at least $e^{-C_2m}$ between antipodes at some $x_i$, uniformly over the sphere. Taking $m$ proportional to $\log(1/\epsilon)$ with a small enough constant proves all three cubic lower bounds.

## Absolute feedback has a different dimension law

The flow of one hold is
$$
 f(x)=u+\frac{a(x-u)}{1+d|x-u|},\quad
 a=e^{-\lambda t},\qquad d=\beta(1-a).
$$
It is increasing, continuously differentiable and fractional linear on each side of the drive. For any composite map $F$ write $R_F=1/\sqrt{F'}$ and $S_F=FR_F$. Both are continuous piecewise affine. To see the induction, $R_{f\circ F}=a^{-1/2}(R_F+d|S_F-u R_F|)$ and $S_{f\circ F}=uR_{f\circ F}+\sqrt a(S_F-uR_F)$. Every additional drive can add at most one new knot, where $F(x)=u$. Between knots
$$
 F(y)-F(x)=\frac{y-x}{R_F(x)R_F(y)}
$$
by integrating the derivative. This also holds up to the endpoints by continuity.

At an old knot the jump in $S_F'$ is $F$ times the jump in $R_F'$, because $F'$ is continuous. Consequently at any point the existing jump in $R_F'$ is multiplied by the same positive factor as $R_F$ on composition. If the drive equals $F$ there, the absolute-value term adds another jump. The local change in the ratio of jump to value, at a root $x_i$ of $F_{i-1}(x_i)=u_i$, is
$$
 \frac{[R_{F_i}'](x_i)}{R_{F_i}(x_i)}
 -\frac{[R_{F_{i-1}}'](x_i)}{R_{F_{i-1}}(x_i)}
 =2\beta(1-e^{-\lambda t_i})F_{i-1}'(x_i).
$$
The brackets mean right limit minus left limit. In particular $R_F$ is convex and jumps from coincident knots add.

### A continuous summary with error of order $m^{-3}$

Normalize by $\bar R=R_F/R_F(0)$. The log derivative formula for a flow and contraction give
$$
 |\log R_F(x)-\log R_F(y)|
 \le\lambda\beta\int_0^T e^{-\lambda s}|x-y|\,ds
 \le\beta |x-y|.
$$
Thus $\bar R$ is between $e^{-\beta}$ and $e^\beta$ even for unbounded total time. For every drive take the root $x_i$ just described, clamping the drive first to the interval $F_{i-1}([-1,1])$. This supplies a continuous choice including exterior roots at endpoints. Form the positive measure
$$
 d\nu=dx+\sum_i 2\beta(1-e^{-\lambda t_i})\,F_{i-1}'(x_i)\bar R(x_i)\,\delta_{x_i}.
$$
Its interior atoms record exactly the slope jumps of $\bar R$. Extra mass on the two boundaries is harmless. Its total mass is at most $2+2\beta e^\beta$ by telescoping with $F_{i-1}'\le e^{-\lambda\sum_{j<i}t_j}$.

Take $m+1$ quantiles at fractions $j/m$, including both endpoints. Store each node, its exact output and the normalized $R$ there. These are continuous coordinates in the amplitudes. The strictly monotone prefix maps have continuous clamped inverses for fixed durations. The measures therefore vary weakly continuously. The Lebesgue component forces the quantile at every interior fraction to be unique even when many fractions select one atom. More explicitly the bracketing inequalities $\nu([-1,x))\le p\,\nu([-1,1])\le\nu([-1,x])$ survive subsequential limits by the open and closed set bounds. Full support excludes two distinct solutions.

Two consecutive, distinct nodes enclose an open interval of mass at most $\nu([-1,1])/m$, bounding both its length and its total interior slope jump. On such a cell $[l,r]$ let $U$ interpolate $\bar R$ linearly and use
$$
 \widehat F(x)=F(l)+(F(r)-F(l))\frac{\int_l^x U^{-2}}{\int_l^r U^{-2}} .
$$
Repeated nodes can be skipped. The chord error in $\bar R$ is at most the product of length and total interior slope jump, hence at most $C/m^2$. For example sum the individual chord errors of the positive multiples of $(x-x_i)_+$ and use exactness for the affine part. Since both functions are bounded above and below, $U^{-2}$ has relative error $O(m^{-2})$ from $\bar R^{-2}$. The normalized partial integrals have the same order of absolute error. Multiplication by $F(r)-F(l)\le r-l$ gives the claimed $O(m^{-3})$ uniform error. The decoder is well defined at knots. Shrinking intervals have shrinking output ranges, giving continuity on the attainable summaries.

### A lower bound using displaced knots

The lower bound uses fixed total duration and works even with the multiset requirement for commuting recurrences. Let $L=\lambda(1+4\beta)$, $T_0=1/(32L)$, $\delta=1/64$, and $\tau=T_0/m$. Take $m$ equally spaced centers $c_i=-1/4+(i-1/2)/(2m)$. Define baseline drives sequentially by $u_i^0=F^0_{i-1}(c_i)$ with duration $\tau$. These are fixed numbers in $[-1/4,1/4]$. The baseline evolution sends the incoming point $c_i$ exactly to the next drive at step $i$.

For $v$ on the boundary of $[-1,1]^m$ take, in order,

1. the $m$ drives $u_i^0+\delta v_i/m$ with duration $\tau$ each,
2. the drive $+1$ for $(\log 8)/\lambda$,
3. the $m$ drives $u_i^0-\delta v_i/m$ with duration $\tau$ each.

The antipode exchanges the two lists. The sphere parameter here is the boundary of a cube, identified continuously and oddly with the Euclidean sphere by radial rescaling. For either sign the first-stage prefix differs from its baseline by at most $L T_0\delta/m$ in state, by contraction and the drive Lipschitz bound. Spatial derivatives lie between $e^{-L T_0}$ and one. Each root lies within $2\delta/m$ of its center. For an index with $|v_i|=1$, the two roots move in opposite directions by at least $31\delta/(32m)$ each. These distance bounds follow by evaluating the prefix at $c_i$ and applying the mean value theorem. The small intervals around the centers lie inside $[-1/2,1/2]$ and are disjoint. The middle hold sends all initial conditions to at least $3/4$ by contraction toward one. During the last stage they can move down by at most $2LT_0=1/16$, so no last-stage drive creates another knot. The middle hold creates none in the interior either.

Pick a root $\xi$ of the first map at an index of maximal displacement. Put $h=\delta/(4m)$. On the four points $\xi-2h,\xi-h,\xi,\xi+h$ the other map has no knot. The first has a sole knot at $\xi$, with $[R']/R\ge c/m$ there, by the jump formula, the lower derivative bound and $1-e^{-\lambda T_0/m}\ge(1-e^{-\lambda T_0})/m$. All constants are independent of $m$.

Let $A,B,C$ be successive increments of the output at these points. The quantity
$$
 (1+B/A)(1+B/C)
$$
is exactly four for the other map. For the first, writing $R_i$ for the four values starting at $i=0$, it is
$$
 \frac{R_0+R_2}{R_2}\frac{R_1+R_3}{R_1}
 =4+2h\frac{[R'](\xi)}{R_2}.
$$
Here $R_0+R_2=2R_1$ and $R_1+R_3=2R_2+h[R'](\xi)$. Every increment of either map is between $h e^{-L T}$ and $h$ for the same fixed total time $T$. The displayed test is therefore Lipschitz in the four output values with constant $C_T/h$. The maximum output disagreement must be at least $c_T h^2/m\ge c'_T/m^3$. The antipodal collision argument with $k=m-1$ proves the asserted $\Omega(\epsilon^{-1/3})$ bounds. This rate and the summary upper bound hold even though the state itself remains scalar and strictly contractive.

## What these results do and do not establish

A matrix recurrence with a sufficiently rich, input-dependent, noncommuting transition can approximate cubic hidden-state feedback on **every** schedule. The nonlinear scalar state is far smaller and uses the physical equation directly. The difference between the two nonlinear fields in the table concerns the cost of a block computed independently of its incoming state. It is compatible with both fields having the same contraction guarantee. It does not imply that a Transformer fitted at one duration learns the right generator, or that the explicit matrix implementation is faster. Approximation of the integral over an entire arbitrarily long word is a separate question. An additive error uniformly bounded for outputs may accumulate in an unnormalized total.

## Numerical checks

The [matrix implementation](../galerkin/__init__.py) uses normalized Legendre polynomials and $m+2$ Gauss nodes on the interval, splitting at the drive for absolute feedback. Integrands are polynomials of degree at most $2m$ on each segment. A direct computation of the symmetric part used high derivatives near the endpoints. It missed the prescribed linear-case eigenvalue bound by about $3.6\times10^{-9}$ at 64 modes. We kept the [first log](../results/sweeps/galerkin/first.log), applied the integration-by-parts identity to this part, kept the original threshold and repeated the experiment. The derivative block's largest symmetric-part eigenvalue over the entire new grid was below $-1+2\times10^{-12}$.

Over the [3,060 records](../results/sweeps/galerkin/scores.csv) from the [fixed protocol](galerkin_protocol.md), multiplying the lifted maps in a balanced tree and applying the product to the initial state changed final endpoints by at most $5.64\times10^{-15}$ and cumulative integrals by at most $1.78\times10^{-14}$ relative to serial evaluation. The worst error on the linear control was below $2\times10^{-13}$. Largest absolute state errors observed over tested times, states and schedules were as follows.

| Modes | Cubic endpoint | Cubic mean | Absolute endpoint | Absolute mean |
| ---: | ---: | ---: | ---: | ---: |
| 4 | .068 | .065 | .061 | .060 |
| 8 | .0068 | .0062 | .020 | .019 |
| 16 | .000051 | .000051 | .0046 | .0045 |
| 32 | $4.6\times10^{-9}$ | $4.2\times10^{-9}$ | .0010 | .00097 |
| 64 | $3.7\times10^{-13}$ | $2.5\times10^{-13}$ | .00024 | .00021 |

At eight modes the two cubic order gaps were +.019583 and −.012229, compared with the reference +.019649 and −.012256. Even at four modes the matrix recurrence reproduced both signs for both nonlinear plants. The one-mode update gave identical order differences at the two initial conditions, as expected from commutation.

The separate [knot implementation](../galerkin/knots.py) uses bisection on initial states to find preimages, then the normalized mass quantiles above. We tested eight examples of each of four word types and eight panel counts. On 128 independent uniform drives over total duration 1/8, the maximum over initial grids and words at 8, 16, 32, 64, 128 and 256 panels was respectively $5.92\times10^{-5}$, $8.60\times10^{-6}$, $1.37\times10^{-6}$, $1.81\times10^{-7}$, $2.52\times10^{-8}$ and $2.86\times10^{-9}$. For a single hold, four adaptive panels already hit the knot on all eight draws, giving errors below $4\times10^{-16}$. Uniform panels with the **same interpolation formula** still had worst error .00703 there. With knots deliberately spread evenly the choice of spacing made little difference at moderate order. All [512 measurements](../results/sweeps/knot/scores.csv) include the uniform comparison. Neither numerical family provides a lower bound for all algorithms.

## Relation to earlier work

* Lifting a nonlinear evolution to a linear one has extensive precedent. [Shi and Yang](https://arxiv.org/pdf/2310.19078#page=2) use a Chebyshev differentiation matrix in a Koopman approximation. [Nüske et al.](https://arxiv.org/pdf/2108.07102#page=1) analyze finite-data errors with control and bilinear models. Our upper bound starts with exact field coefficients and controls the projection of the spatial **derivative** by dissipation. Statistical and optimization errors remain separate.
* Exponential convergence in the degree of a lift is also established in other settings. [Amini et al.](https://arxiv.org/pdf/2207.07755#page=1) treat time-dependent systems using Carleman sections. [Boreale and Collodi](https://arxiv.org/pdf/2606.24473#page=2) study polynomial ODE truncation in monomial coordinates. The claim to check here is the combination of arbitrary switching, an unrestricted number of intervals and total duration, the precise cubic ellipse threshold, and converse estimates for these two specific actuators.
* The encoder question follows the continuous approximation viewpoint of [DeVore, Howard and Micchelli](https://doi.org/10.1007/BF01171759) and later work on [stable nonlinear approximation](https://arxiv.org/pdf/2009.09907#page=1). We use only continuity in the lower bounds and allow arbitrary decoders. Our arguments concern real-valued approximation accuracy. [Merrill et al., ICML 2026](https://proceedings.mlr.press/v306/merrill26a.html) analyze complexity classes under precision assumptions for linear and nonlinear RNNs. No conclusion about a circuit-class separation follows from the present result. No claim of priority is made.

## Reproduction

Use CPU only with single-threaded BLAS and a new output path. Both numerical scripts preserve all inputs, targets and approximation arrays. The cross-ratio regression uses 55 decimal digits for final differences because a common long hold can bring two endpoints very close. The implementation of the approximation itself is binary64.

~~~sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_galerkin.py tests/test_block_summary.py
out=$(mktemp -d)
python -m scripts.galerkin_scores "$out/matrix"
python -m scripts.knot_scores "$out/knots"
cmp "$out/matrix/scores.csv" results/sweeps/galerkin/scores.csv
cmp "$out/knots/scores.csv" results/sweeps/knot/scores.csv
~~~

Last digits depend on the BLAS, quadrature and matrix exponential implementations. The tests use numerical tolerances. File comparisons check the saved environment.
