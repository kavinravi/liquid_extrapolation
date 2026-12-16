# Which part of the signal survives an unknown sensor scale?

15 December 2026 UTC. A two-channel measurement can carry evidence through its dependence structure or through one channel alone. The distinction matters if the calibration of each instrument can change. This note extends the [rank calculation](ranks.md) to a larger class of sensors, including all four [learned interaction tasks](interaction_pilot.md). It also suggests a way to collect observations that retain univariate evidence.

## Result for known change locations

Keep the [experiment and notation](ranks.md#setting-and-result). The canonical reference distribution is uniform on the square. The sign is stationary and has correlation $\exp(-\kappa/n)$ at adjacent steps, with $\kappa\ge 0$ fixed. Assume the nonconstant score $\psi$ is twice continuously differentiable. Assume its reference distribution is symmetric about zero, so the densities $1+\theta_i\tanh(g_i\psi/\sqrt n)$ integrate to one. Let
$$
 f(u)=\mathbb E_V\psi(u,V),\quad h(v)=\mathbb E_U\psi(U,v),\qquad
 d=\mathbf 1\{\|f\|_2^2+\|h\|_2^2>0\}.
$$
When the score only depends on a single coordinate, assume it has an interior zero where its derivative is nonzero. Draw the observed gains independently from a common distribution with $0<c\le |g_i|\le C$ and write $\mu=\mathbb E g_i$. Their law may depend on $n$. Gains are exogenous. The unknown increasing transformations and partition are fixed independently of the gain draws.

Let $J_t$ be the number of segments in the available prefix. Let $R_t$ be the minimax expected squared error to the true current posterior $F_t$ over arbitrary procedures with the transformed data, gains, change locations and true model. The risk averages over the keys as well as the other data. For all sufficiently large $n$, uniformly over prefixes, partitions and these gain laws,
$$
 \boxed{\displaystyle R_t\asymp \frac{J_t+d\,t\mu^2}{n}.} \tag{1}
$$
Constants may depend on the score, the gain bounds and $\kappa$. With a pure interaction ($d=0$), the bounds also hold for each fixed sequence of admissible gains. The result prices the lost calibration. It assumes knowledge of the measurement and says nothing by itself about the quality of a learned approximation.

For a univariate sensor, a persistent mean gain can cost a constant at the terminal query even with just one unknown transformation. Changing the sampling probabilities to make the mean gain zero removes this penalty. This changes the **collection** of data. Multiplying the readings by fresh random signs after observing them would also change the signal of interest.

## A discrete mean correction

In each segment of available length $m$, replace each reading by its [rank midpoint](ranks.md#setting-and-result). If $x_r=(2r-1)/m-1$ for $1\le r\le m$, use the score
$$
 \widehat\psi_i=\psi(\widehat U_i,\widehat V_i)-c_m,\qquad
 c_m=m^{-2}\sum_{r,s=1}^m\psi(x_r,x_s).
$$
This subtracts the exact mean under independent ranks. It is zero for every generating law in the [interaction panel](interaction_pilot.md), by oddness in the second coordinate. For an arbitrary fitted function a zero population mean need not imply $c_m=0$. The uncorrected model diagnostics in [the length protocol](interaction_length.md) test the actual fitted functions. They do not assume this correction.

To prove the upper bound use the product reference $P$, including the gain draws, with likelihood bounds as in [equation (2)](ranks.md#upper-bound). Decompose $\psi$ into $f+h$ and the remainder $r=\psi-f-h$. Both conditional means of $r$ vanish. For this term the Taylor argument in the earlier proof applies. The two differentiated conditional means vanish, so each segment has a bounded fourth norm for its largest absolute partial sum of gain-weighted score errors. Before the mean correction, the expected score error is the grid mean of $r$. Its magnitude is at most $K/m$ by Taylor expansion on the midpoint cells and bounded second derivatives. Subtraction therefore adds at most a constant per segment to the partial sum bound. The corrected totals are independent across segments and centered even conditional on fixed gains. Their maximum cumulative sum has fourth norm $O(\sqrt{J_t})$.

For $f$ let $e_i$ denote the error $f(\widehat U_i)-f(U_i)$ minus its grid mean. It has fourth norm $O(m^{-1/2})$ on that segment by the rank error bound. Split the gains into $g_i-\mu$ and $\mu$. Conditional on all readings under $P$, the first terms are independent and centered. The maximal fourth moment of their partial sums is at most $K(\sum_i e_i^2)^2$ conditionally, whose expectation is at most $K'J_t^2$. For the second terms, the within-segment partial sums have maximal fourth norm at most $K|\mu|\sqrt m$ by the triangle inequality. Totals are centered and independent between segments. Applying the fourth-moment maximal inequality to the totals and bounding the maximum within segments by summing fourth powers gives a fourth norm at most $K'|\mu|\sqrt t$. The argument for $h$ is identical. Divide by $\sqrt n$, apply the running sum bound and transfer from $P$ by Cauchy–Schwarz. This proves the upper bound.

## A direction hidden from every estimator

For any smooth $w$ supported inside the open interval, use its flow $A_\eta$ solving $\partial_\eta A_\eta(x)=w(A_\eta(x))$, $A_0(x)=x$. This is an increasing bijection for every real $\eta$. Hide one independent standard normal time per segment on the first coordinate. On $P$, augmented by the normals, define
$$
 D_b=\partial_{\eta_b}-\sum_{i\in b}w(U_i)\partial_{U_i},\quad
 q_i=g_i w(U_i)\psi_u(U_i,V_i),\quad H_i=\partial F_t/\partial\ell_i .
$$
The subscript $u$ denotes a partial derivative. As in the [earlier lower bound](ranks.md#lower-bound-for-every-decoder), the observations are unchanged along $D_b$. For a bounded differentiable test $T_b$ independent of the normal, put
$$
 W_b=\eta_b T_b+\sum_{i\in b}\partial_{U_i}(w(U_i) T_b).
$$
Every bounded function of the observations and gains has zero inner product with $W_b$. In contrast,
$$
 -\mathbb E_P F_t W_b=n^{-1/2}\mathbb E_P\left[T_b\sum_{i\in b}H_i q_i\right]. \tag{2}
$$
The sensitivities $H_i$ lie in $[0,1]$ and their expectations have a uniform positive lower bound even conditional on the readings and gain at any single position. Indeed, hold that one bounded increment fixed and apply the [maximal partial sum argument](ranks.md#lower-bound-for-every-decoder) to all others. With probability at least one half all states are in a fixed compact set and every sensitivity is then bounded below. Also all derivatives of $F_t$ up to any fixed order in the increments are bounded independently of $n$. To see this, write $F_t$ as the mean of $\theta_t$ under path weights proportional to $\exp(\sum_i\theta_i\ell_i)$ times the prior. Differentiating any weighted expectation of products of signs yields a difference of two bounded moments or products of moments. Iterating a fixed number of times gives a finite bound.

**A marginal signal.** Suppose $f$ is nonconstant. Use a single common shift across the prefix and choose $w$ with $\mathbb E w(U)f'(U)\ne0$. Set $T=1$. The second norm of $W=\eta+\sum_i w'(U_i)$ is $O(\sqrt t)$. Write $H_i^0$ for the sensitivity with increment $i$ replaced by zero. By bounded derivatives $H_i-H_i^0=O(n^{-1/2})$, and $H_i^0$ is independent of the local data and gain. Thus
$$
 \mathbb E_P H_i q_i=\mu\,\mathbb E_P H_i^0\,\mathbb E w(U)f'(U)+O(n^{-1/2}).
$$
For $|\mu|\ge M/\sqrt n$ with $M$ large enough the terms have common sign and magnitude at least a constant times $|\mu|$. Equation (2) and Cauchy–Schwarz give the lower bound $c_1t\mu^2/n$. If only $h$ varies, exchange coordinates. For smaller $|\mu|$ this term is covered by the segment bound below since $t\mu^2\le M^2$.

## One direction per segment

Take $T_b=m_b^{-1}\sum_{i\in b}\tau_i$ for bounded local tests with bounded first derivative, centered conditional on the **local increment** under $P$. The $W_b$ are independent, centered and bounded in second norm. In fact $\sum w'$ and $T_b$ have fourth norms $O(\sqrt{m_b})$ and $O(m_b^{-1/2})$, and the rest of the derivative is a bounded average. In (2) every cross term with distinct positions vanishes by conditioning on all increments and the local data of the other position. It suffices to make $\mathbb E_P H_i q_i\tau_i$ uniformly positive. Then (2) summed over $b$ and Cauchy–Schwarz with $\|\sum W_b\|_2\le K\sqrt{J_t}$ give $c_2J_t/n$.

### Both coordinates matter

There is an interior point with $\psi_u\psi_v\ne0$. Otherwise on the open set where $\psi_u\ne0$ we have $\psi_v=0$ and hence $\psi_{uv}=0$. At fixed $u$ any nonzero value of $\psi_u$ must then persist unchanged across all $v$ by continuity. The same holds with the coordinates exchanged. A vertical and horizontal line on which the respective derivatives are nonzero would intersect, a contradiction.

Choose $w$ vanishing at the first coordinate of such a point with derivative of the appropriate sign. For $Q=w(u)\psi_u$ the continuous function
$$
 B=Q_u\psi_v-Q_v\psi_u
$$
is then strictly positive near the point. Choose a smooth nonnegative nonzero bump $\phi$ supported there. Set
$$
 \tau_i=g_i(\psi_u\phi_v-\psi_v\phi_u)(U_i,V_i).
$$
For any smooth function of $\psi$, integrating by parts in both variables gives zero against the factor in parentheses. Mixed derivatives cancel, as do derivatives of the function of $\psi$. This proves conditional centering, first for continuous tests by approximation and then for measurable tests. The conclusion holds even with gains fixed. Applying the same calculation with the extra factor $Q$ gives
$$
 \mathbb E_P H_i q_i\tau_i=\mathbb E_P g_i^2 H_i\phi(U_i,V_i) B(U_i,V_i)\ge c_3>0.
$$
In this calculation $H_i$ is a smooth function of the local score once the other increments and $g_i$ are fixed. The lower bound follows from the conditional sensitivity bound. This removes the need for separate odd symmetries of the two arguments.

### A single coordinate matters

Write $\psi=f(u)$, exchanging coordinates if needed. When $|\mu|>c/2$, the marginal lower bound already covers $J_t/n$ for sufficiently large $n$. Otherwise $\operatorname{Var}(g_i)\ge3c^2/4$. Take a neighborhood of the regular zero on which $f$ is invertible. Inside it choose $w$ equal to $1/f'$ on a smaller closed interval about the zero, with a differentiable cutoff. A continuously differentiable field suffices for the flow and adjoint above. Choose a smooth nonnegative nonzero bump $p$ near zero with support so small that for every admissible $g$ the corresponding inverse branch of $g f$ stays in that smaller interval. Within the branch take
$$
 \tau_i=|g_i f'(U_i)|(g_i-\mu)p(g_i f(U_i)),
$$
and zero outside. The support stays away from the ends of the branch. Changing variables to $y=g_i f(u)$ cancels the absolute Jacobian. Conditional centering follows from $\mathbb E(g_i-\mu)=0$. With $q_i=g_i$ on this support, the same integral for $H_i q_i\tau_i$ is
$$
 \frac{\operatorname{Var}(g_i)}{2}\int p(y)\,\mathbb E_{-i}H_i(\ell_i=y/\sqrt n)\,dy .
$$
This is uniformly positive. Combined with the previous case this proves the segment bound. The likelihood under the actual sign process is bounded below relative to $P$ as in the earlier proof. Each respective worst-case risk dominates the corresponding prior risk. Their maximum is at least half their sum, completing (1).

The [unknown boundary question](hidden_changes.md) is different. The prediction rule then has to decide how much history can safely be used to calibrate a measurement.
