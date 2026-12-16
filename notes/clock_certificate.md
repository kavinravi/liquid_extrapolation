# When short-record accuracy certifies a long prediction

15 December 2026 UTC. A learned power in the [signed pilot](signed_pilot.md) was far from the true value even when the model performed well in distribution. How well would it have to fit for short records alone to guarantee extrapolation? The answers below concern a specific family of one-state filters. They do not assume an unbiased estimator, a particular optimizer or a Gaussian observation model.

## Two results

Consider the [signed observation law](learning_changes.md) with the true sensor magnitude absorbed in $\phi$. Use $\|\,\|$ for the norm in $L^2$ of a uniform pair of ideal readings, and $\|\,\|_\infty$ for the essential supremum. At duration $h$ the ideal evidence increment is
$$
 u=S\sqrt{h_0}(h/h_0)^p\phi(X).
$$
Given the hidden sign $\theta$ the density relative to independent fair $S$ and uniform $X$ is $1+\theta\tanh u$. Assume $\phi$ odd in the second channel as in the experiment, uniformly bounded and $\|\phi\|\ge b>0$. The adjacent sign correlation is $e^{-\kappa h}$ with $\kappa\in[k,K]$ and $k>0$. Define
$$
 T_{r,l,h}(z)=
 \begin{cases}
 l^{-1/2}\operatorname{atanh}\big(e^{-rh}\tanh(\sqrt l\,z)\big)&l>0,\\
 e^{-rh}z & l=0.
 \end{cases}
$$
Starting at zero, the true state uses $T_{\kappa,1,h}$ followed by addition of $u$. Its output $\tanh z$ is the sign posterior. The fitted state uses $T_{r,l,h}$ and the same formula for the increment with $(\widehat p,\widehat\phi)$. Here $l=c^2$ is squared feedback strength. Include linear memory $l=0$. Fitted parameters can be chosen in any way independently of the test sequence. Treat them as fixed in the results. Keep $r,l$ in bounded nonnegative intervals and the exponents in a fixed compact subinterval of $(0,\infty)$ containing $1/2$ in its interior. Use ideal measurements and exact arithmetic.

**Test error.** Take $n$ steps of length $1/n$ and put
$$
 L=\log(nh_0),\qquad f=e^{(1/2-p)L}\phi,\qquad
 g=e^{(1/2-\widehat p)L}\widehat\phi .
$$
Assume $|(p-1/2)L|\le A$, so the true signal stays observable. Take $\|\widehat\phi\|_\infty\le B$ and $\|\widehat\phi\|_\infty\le B'\|\widehat\phi\|$. The latter holds for every fixed finite polynomial space on the square, with a constant depending on that space. There is no local restriction on the fitted exponent. Uniformly for sufficiently large $n$, the terminal mean squared difference from the true posterior satisfies
$$
 \boxed{\displaystyle
 R_n\asymp \min\{1,\ \|g-f\|^2+(r-\kappa)^2+(l-1)^2\}.} \tag{1}
$$
All implicit constants depend only on fixed bounds. This is also the excess squared loss for predicting the sign. In particular, adjusting a learned forgetting rate cannot remove the error floor of linear memory in this family. If the base score converges to the true score, the exponent needs error $o(1/L)$ for vanishing excess. Without that premise, a score amplitude and a clock error can compensate on one test grid.

**Transfer from short histories.** Let $E$ be the population excess sign loss averaged over positions in short histories of fixed length at least two, with both durations $h_0$ and $h_1=h_0 e^D$ represented in proportions bounded away from zero. The duration is constant inside each history. Take $0\le D\le D_{\max}$, and here additionally assume the true score has a fixed Lipschitz bound. Then
$$
 E\asymp\|\widehat\phi-\phi\|^2+D^2(\widehat p-p)^2+(r-\kappa)^2+(l-1)^2. \tag{2}
$$
In a class containing the truth and small power perturbations, for $D>0$ and $L\ge1$,
$$
 \boxed{\displaystyle
 \sup_{\text{fits with }E\le\epsilon} R_n
 \asymp \min\{1,(1+L^2/D^2)\epsilon\}.} \tag{3}
$$
When $D=0$ even $E=0$ allows order-one error. With the correct exponent supplied, the amplification in (3) disappears. Think of the guarantee as a requirement on the **excess over irreducible sign noise**. It does not convert a pass on the harness ID gate, a finite validation estimate or a small gradient into a proof of correctness.

## Flow and reference distribution

The exact autonomous flow of
$$
 b_{r,l}(z)=-r\,\frac{\sinh(2\sqrt l\, z)}{2\sqrt l},\qquad b_{r,0}(z)=-rz
$$
is $T_{r,l,h}$. The hyperbolic-sine discount at unit strength is classical, see [Veliz-Cuba, Kilpatrick and Josić](https://www.colorado.edu/amath/sites/default/files/attached-files/velizcuba_siamrev16.pdf). For a bounded input path $w$ starting at zero let
$$
 z(t)=w(t)+\int_0^t b_{r,l}(z(v))\,dv,\qquad F_{r,l}(w)=\tanh z(1).
$$
For a score $q$, set $W_q(t)=n^{-1/2}\sum_{i\le nt}S_iq(X_i)$. With inputs at the ends of the steps, the terminal answer is exactly $F_{r,l}(W_g)$. The sum path is a step function. No stochastic differential approximation is needed.

We will use a few deterministic bounds. The derivative $b_z$ is nonpositive. Writing the equation for $z-w$ shows that this difference cannot leave $[-\|w\|_\infty,\|w\|_\infty]$. Thus $\|z\|_\infty\le2\|w\|_\infty$. At fixed parameters two solutions differ by at most twice the supremum distance of the inputs, by the same argument applied to their difference. On a ball of input radius $M$, derivatives of $F$ through order three in $(w,r,l)$ have operator norms at most $C\exp(C M)$ with the uniform path norm. Indeed derivatives of $b$ of any fixed order satisfy such bounds on $|z|\le 2M$, including at $l=0$ by the power series in $l$. For a path perturbation $v$ the first variation solves $y=v+\int b_z y$. Its norm is at most $2\|v\|_\infty$. The other first variations and each higher variation solve linear equations with the same homogeneous coefficient and forcing terms made of lower variations and derivatives of $b$. Their propagator has norm at most one. Induction proves the bounds. Differentiation follows by Taylor expansion of the integral equation on each bounded ball and the same estimate for the remainders. At endpoints take one-sided derivatives.

Under the reference law $P$ all keys and coordinates are independent. Given the coordinates, the likelihood of each physical sign path's observations relative to $P$ is a product of $1+\theta_i\tanh(S_i f(X_i)/\sqrt n)$. Averaging over the stationary sign paths gives a likelihood $H$. It is uniformly bounded below by $\exp(-\|f\|_\infty^2/2)$ by Jensen, using $1+\theta\tanh u=e^{\theta u}/\cosh u$. Also $\mathbb E_P[H^2\mid X]\le\exp(\|f\|_\infty^2)$ by independence and Jensen. We may therefore prove lower bounds under $P$. For upper bounds condition first on $X$ and use Cauchy–Schwarz.

For a bounded score $q$, $\|W_q\|_\infty$ has uniformly sub-Gaussian tails given $X$ by the exponential maximal inequality for sums of independent signs. For $W_g-W_f$ its conditional fourth moment in supremum norm is at most $C(n^{-1}\sum_i (g-f)^2(X_i))^2$. Vary the input at the fitted parameters and then vary the parameters at the true input. The deterministic bounds and the likelihood comparison prove the upper bound of (1), with the cap following from bounded outputs.

## Detecting an arbitrary change of measurement shape

First suppose $\|g\|$ is bounded above by a fixed constant. The shape condition then bounds $\|g\|_\infty$. Write $g=\lambda f+v$ with $\langle v,f\rangle=0$. Define
$$
 d=\|g-f\|+|r-\kappa|+|l-1|,\qquad
 e=\|F_{r,l}(W_g)-F_{\kappa,1}(W_f)\|_{L^2(P)}.
$$
We claim that
$$
 \|v\|\le C(e+d/\sqrt n). \tag{4}
$$
The relative remainder matters. A bound with $1/\sqrt n$ alone could hide arbitrarily small misspecifications. The result allows an error concentrated on a very small region of the observation space.

If $v\ne0$, take $a=v/\|v\|$ and use the test statistic $W_a(1)$, which has unit second moment under $P$. For input $q$ and parameters $\eta=(r,l)$ let $w$ denote $W_q$ with its $i$th jump removed. Put $H_i(t)=\mathbf1_{\{t\ge i/n\}}$. Write $F_\eta(w+xH_i)$ as the sum of its value at zero jump, its linear term $x A_i(w,\eta)$ and a remainder, with
$$
 A_i(w,\eta)=(1-\tanh^2 z(1))\exp\!\left(\int_{i/n}^1 b_z(z(s))\,ds\right).
$$
Here $z$ is the solution without the jump. Uniformly in the omitted position, $0<A_i\le1$ and $\mathbb E_P A_i$ is bounded below by a positive constant. Indeed, the omitted path has bounded supremum with probability at least one half at a sufficiently large fixed cutoff, where both factors have a fixed positive lower bound.

In the inner product of the answer with $W_a(1)$ the constant term vanishes, and the linear term summed over positions is
$$
 \langle a,q\rangle\,n^{-1}\sum_i\mathbb E_P A_i(w,\eta).
$$
This vanishes for the true answer and is at least a fixed multiple of $\|v\|$ for the fitted one. To compare remainders, let $w_g,w_f$ be the two omitted paths and let $x,y$ be their omitted jumps. The Taylor remainders differ by at most
$$
 C e^{C(\|w_g\|_\infty+\|w_f\|_\infty)}
 \left[n^{-1/2}|x-y|+
 n^{-1}\big(\|w_g-w_f\|_\infty+|r-\kappa|+|l-1|\big)\right].
$$
This follows by writing each remainder as the squared jump times the integrated second derivative, using the third-derivative bound and $|x|+|y|=O(n^{-1/2})$. Multiply by $|a(X_i)|$. The omitted paths are independent of that position. We have $\mathbb E|a(X_i)||x-y|\le \|g-f\|/\sqrt n$, $\mathbb E|a(X_i)|\le1$ and $\mathbb E\|w_g-w_f\|_\infty^2\le 4\|g-f\|^2$. The exponential factor has bounded second moment. Thus after summing over $i$ with the factor $n^{-1/2}$ the remainder difference is at most $Cd/\sqrt n$. Cauchy–Schwarz now gives (4). This calculation needs no uniform bound on the normalized direction $a$.

## Detecting amplitude, forgetting and curvature separately

We next show, for bounded $\lambda$,
$$
 \|F_{r,l}(\lambda W_f)-F_{\kappa,1}(W_f)\|_{L^2(P)}
 \ \ge\ c_0(|\lambda-1|+|r-\kappa|+|l-1|). \tag{5}
$$
We only need a simple support fact. For any fixed polygonal path starting at zero and any positive radius, $W_f$ lies in the uniform ball about that path with probability bounded below for all sufficiently large $n$. This holds even along a triangular array with the stated uniform bounds. For the usual fixed-law convergence see [Donsker's theorem](https://mathweb.ucsd.edu/~williams/courses/m28917/pathspaceconv.pdf#page=12).

To verify the fact directly, divide time into $m$ equal intervals. Require each block sum to approximate the corresponding path increment to within $\epsilon/(4m)$ and the absolute partial sums within each block to stay below $\epsilon/4$. For fixed large $m$ and then sufficiently large $n$, the first event per block has probability at least $c\epsilon/\sqrt m$ by the scalar central limit theorem, since the target increment is $O(1/m)$ and $\|f\|$ is bounded above and away from zero. Uniformity follows along every subsequence with converging variances from the bounded summands and Lindeberg's condition. The second event fails with probability at most $C/(m\epsilon^2)$ by the maximal inequality. Choose $m$ large enough for a positive difference and for the target oscillation on each interval to be below $\epsilon/4$. Multiply the block probabilities by independence. Taking endpoints at $\lfloor nj/m\rfloor$ for the last index in each block gives the claimed uniform approximation.

If (5) fails along a sequence with $n\to\infty$, take convergent parameter subsequences. Normalize the path functional difference by the positive sum on the right. On each bounded ball the normalized difference converges uniformly, either to a nonzero multiple of the limiting difference, or to a directional derivative at $(1,\kappa,1)$ with the limiting normalized direction of norm one. This follows from the uniform derivative bounds. In either case the limit must vanish on every polygonal path by the support fact and continuity.

Apply a ramp of total size $x$ during the last $\delta$ units of time and let $\delta\downarrow0$. The terminal response tends to $\tanh(\lambda x)$ with the corresponding first derivatives, since the integral and its variations over the ramp are $O_x(\delta)$. Thus $\lambda=1$ or the direction in $\lambda$ is zero, respectively. Put the ramp at the beginning instead. The limiting response then becomes $\tanh(T_{r,l,1}(\lambda x))$. The outer map has positive derivative at every finite input. With $a_0=e^{-r}$,
$$
 T_{r,l,1}(x)=a_0 x-\tfrac13 a_0(1-a_0^2)l x^3+O(x^5).
$$
First the linear coefficient forces $r=\kappa$ or zero variation in $r$. Then the cubic coefficient forces $l=1$ or zero variation in $l$, since $\kappa>0$. Both cases contradict the nonzero difference or direction. This proves (5). If $\kappa=0$, changing $l$ at $r=0$ is indeed invisible.

Replacing $g$ by $\lambda f$ changes the fitted output by at most $C\|v\|$ in $L^2(P)$, using the path stability and the second-moment maximal inequality. Equations (4) and (5) now give $d\le C(e+d/\sqrt n)$. Absorb the last term for large $n$ and transfer to the actual law. This proves the lower bound of (1) on every bounded range of $\|g\|$.

## Large fitted amplitudes

It remains to rule out vanishing error along any sequence with $b_n=\|g\|\to\infty$. We have $b_n/\sqrt n\to0$ by the positive lower exponent bound, and $g/b_n$ is uniformly bounded. Under $P$ consider the last $m=\lfloor n H^2/b_n^2\rfloor$ readings for any fixed $H>0$. Then $m\to\infty$, $m/n\to0$ and the sum of their jumps converges in distribution to a centered Gaussian of variance $H^2$. The absolute maximum of the partial sums stays below $M$ except on an event of probability at most $H^2/M^2$.

Fix $K_0>0$. If the starting state of this block lies within $\pm(K_0+M+1)$, the entire state stays in a fixed bounded interval on the good event. This follows from the same deterministic bound with the initial state added to the input. The drift over this short block is then uniformly $o(1)$. A larger positive or negative starting state can only end outside $[-K_0,K_0]$, by comparison with the corresponding endpoint initial condition and monotonicity of the flow. Since the starting state is independent of the block under $P$, the probability of ending in that interval has limit superior at most
$$
 H^2/M^2 + 2K_0/(H\sqrt{2\pi}).
$$
For the second term use uniform convergence of distribution functions to a continuous Gaussian, allowing any translated interval. Let $M$ tend to infinity first and $H$ next. The fitted output therefore saturates in absolute value. The true state remains uniformly tight under $P$, so with probability bounded below its output stays a fixed distance from saturation. This prevents vanishing error. Together with the bounded-amplitude case a subsequence argument proves (1) uniformly, including its cap.

## From two short grids to one long grid

In a fixed short record the states and jumps are uniformly bounded, and the likelihood relative to independent coordinates and keys is bounded above and below by positive constants. On this bounded set the readout is bi-Lipschitz. Consequently the first-position errors at the two durations bound from below a constant times
$$
 \|\widehat\phi-\phi\|^2+
 \|e^{D\widehat p}\widehat\phi-e^{Dp}\phi\|^2 .
$$
By the triangle inequality, $\|\phi\|\ge b$ and bounded exponents this controls $\|\widehat\phi-\phi\|^2+D^2(\widehat p-p)^2$. Replace the fitted score and power by the true ones at a cost at most $C\sqrt E$ in short-record root mean square, by finite composition of Lipschitz maps.

At the second position on the $h_0$ grid the remaining state difference is exactly the difference of $T_{r,l,h_0}$ and $T_{\kappa,1,h_0}$ at the first true jump. Its squared integral controls $(r-\kappa)^2+(l-1)^2$ uniformly. For detail, a sequence violating this would have a uniformly convergent subsequence of true scores by the common Lipschitz and size bounds. Its limit is continuous, odd in the second variable, and has norm at least $b$. The support of its first jump thus contains an interval about zero. Extract parameters and normalize differences as in (5). A vanishing integral forces the limiting normalized difference to vanish throughout that interval by continuity. The identical linear and cubic tests with $e^{-r h_0}$ in place of $e^{-r}$ contradict this. This proves the lower bound of (2). The reverse direction follows by the same finite composition bound, with bounded derivatives in $r,l$ and both duration groups.

For (3), put $\delta=\widehat p-p$. When $L|\delta|\le1$, expanding $g-f$ in its shape and scale contributions gives $\|g-f\|\le C(\|\widehat\phi-\phi\|+L|\delta|)$. If $L|\delta|>1$, the cap suffices. For sharpness use the exact shape, rate and feedback with just a power perturbation of size
$$
 c_1\min(1/L,\sqrt\epsilon/D)
$$
in an allowed direction, with $c_1$ a sufficiently small positive constant. This is possible uniformly at large $n$ since the true exponent is local and $1/2$ is interior. Then (2) gives $E\le\epsilon$ while (1) gives a lower bound of order $\min(1,L^2\epsilon/D^2)$. This is equivalent to (3) because $L\ge1$ and $D$ is bounded above. At $D=0$ take $c_1/L$ with exactly zero training discrepancy. When the power is known, (1) and (2) give $R_n\asymp E$ under the fixed bounds.

## Interpretation

The reference duration used in a [parameterization](signed_replication.md) does not occur in these statements once coefficients are expressed at $h_0$. It can still affect the fit selected by optimization. An error in $\widehat p$ leads to a multiplicative shift $e^{-L(\widehat p-p)}$, so a small short-grid discrepancy can dominate the learned response on a long grid. In the exact model a fixed incorrect feedback strength also costs a positive amount, even after adjusting the score and rate. The constants can be small and depend on the true switching rate. The conclusion concerns squared posterior error, not the sign of a thresholded decision.

The [statistical bound](learning_changes.md) instead asks what is attainable with a fixed number of labelled training samples and unknown test calibrations. It allows arbitrary predictors and uses an estimator designed for that purpose. Equation (3) allows the worst fit within a loss tolerance. It does not imply that every fit pays the full amplification, or that there is a fundamental statistical need to learn $l$ when the latent law is known. All three equivalences assume the indicated scalar recurrence, exogenous fair polarity, observed times, stationary initialization and unaltered test coordinates. Models that can encode duration in a separate context network fall outside the identification step in (2).
