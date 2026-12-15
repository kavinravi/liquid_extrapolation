# How far can a fitted parallel controller predict?

15 December 2026 UTC. A statement about one nonlinear family. [Matched training designs](interference.md) give different amounts of information about the hidden feedback. [The algorithm](phase_repair.md) also has a finite horizon with exact coefficients. Could a learner remove this second limit **by fitting deliberately biased coefficients**? Here we allow any training estimator, including one optimized for the final forecast error. A common family of tests still imposes both limits.

## Experiment and result

Use the exact rotations, initial unit magnitudes, zero auxiliary, power scan $Q$, switch memory $l$ and final sensor $\operatorname{Re}(zv)$ of [phase repair](phase_repair.md). The same unknown triple $\beta=(\beta_H,\beta_Q,\beta_L)\in[-1,1]^3$ applies everywhere. There is no extra curvature parameter.

* Train on $N$ independent midpoint labels with Gaussian noise of standard deviation $\sigma$. Use balanced groups of four with $k=6$ repeated commands, active initial angle $\pi/4$, spectator $i$, two equal return cosines $\eta$ and one switch. Use either Cross or Blind as defined [here](interference.md). Earlier labels can be supplied too. Take $0<\eta\le .18$.
* Test on all bit strings of lengths up to $n$ with each return cosine in $[0,e]$ and arbitrary starting angles. Optionally the two reported starting angles may differ from their true values by at most $\rho$ radians each. The learner sees the reported angles and the exact commands. Only the training labels have Gaussian noise.
* Use squared error against the noiseless final sensor. Take the expectation over training and any randomization, then the supremum over tests, including allowed reporting errors, and over $\beta$. Minimize over the specified learners. The same rates hold if the supremum over tests moves **inside** the expectation.

Let $n\to\infty$, $e\downarrow0$, $n\le C_0\log(1/e)$ for any fixed $C_0$. Put $\phi=(1+\sqrt5)/2$ and
$$
 a=\begin{cases}
 \min(1,\sigma/(\eta^2\sqrt N)) &\text{Cross},\\
 1&\text{Blind}.
 \end{cases}
$$
The minimax risks for unrestricted prediction and for $r\ge1$ fixed rounds of phase repair satisfy
$$
\begin{aligned}
 \mathcal R_{\rm all}&\asymp
 \min\{1,\ \phi^{2n}(\rho^2+e^6 a^2)\},\\
 \boxed{\mathcal R_r}&\asymp_r
 \min\{1,\ \phi^{2n}(\rho^2+e^6 a^2+e^{2r+4})\}.
\end{aligned}
$$
For the second class, estimate **one triple** in the cube by any rule using training data, and use it unchanged for all tests and rounds. Use the prescribed initialization and sensor. No restriction is placed on the cost of the estimator. The oracle upper bound uses exact sequential inference. Constants may depend on $C_0$. A zero right side means exact recovery.

With accurate input angles, Cross moves from limited information to limited depth at $N$ of order $\sigma^2/(\eta^4 e^{2r-2})$ for $r>1$. Blind cannot cross the first limit by collecting more labels on the same support. For example at $n=c\log_\phi(1/e)+O(1)$ with $c>3$, uniform consistency requires all three conditions
$$
 \rho=o(e^c),\qquad a=o(e^{c-3}),\qquad r>c-2
$$
for the repaired algorithm. Each additional round costs two scans after the common initialization. None of these bounds excludes a better parallel algorithm. Input error here means uncertainty in the two initial angles. Internal floating-point roundoff is a separate issue.

## Upper bounds and the input limit

The [midpoint inverse](interference.md) on Cross gives a cube-valued estimate with mean squared coefficient error at most $K a^2$. One can average each group, clip to the response interval, invert the scalar gain, solve the linear system and clip each coordinate. Blind permits a constant estimate for this bound. The first three design rows have determinant of order $\eta^6$ and norm $O(\eta^2)$ on Cross. The observation derivatives in gain are bounded away from zero. This also applies at $\sigma=0$.

Write $x,y$ for active and spectator coordinates, $C,S$ for the cosine and sine in their rotation with the auxiliary $w$, and $h$ for the injection
$$
 h=\arg(1-Cw e^{-i(\arg x+\arg y)}/(S|x|)).
$$
We use the [uniform estimates](phase_repair.md) $|C|\le2e$, $|w|\le K j e$, and $||x|^2-1|\le K j^2 e^2$ through step $j$. A letter $L(j)$ denotes a polynomial with nonnegative coefficients, allowed to increase between estimates. In particular $eL(n)\to0$.

For a directional derivative in a unit coefficient direction let $P_j,W_j,F_j$ be maxima through step $j$ of absolute derivatives of the two powers, the complex auxiliary and the pair of lifted phases respectively. For one step $|\dot C|\le K(P_{j-1}+j^2e^2)$ and $|\dot S|\le K e(P_{j-1}+j^2e^2)$. Summing the differentiated auxiliary update, with carried multiplier of modulus at most one, and the active change $|w|^2-|w'|^2$ gives
$$
 W_j\le L(j)[P_j+e^2+e F_{j-1}],\qquad P_j\le L(j)e W_j .
$$
Substitute and absorb. Differentiating the injection then gives
$$
 |\dot h_j|\le L(j)[e^3+e^2 F_{j-1}].
$$
The phase derivative propagates by a pair of shears of norm $\phi$. Divide by $\phi^j$ and take maxima. The constant term sums against $\phi^{-j}$ and $e^2\sum_{j\le n}L(j)=o(1)$ absorbs the remainder. Thus $F_j\le K e^3\phi^j$. The power bound gives the same endpoint order since $L(j)/\phi^j$ is bounded. For a unit starting angle derivative the $e^2$ source in $W_j$ disappears and $F_0=1$, giving $K\phi^j$ instead. In fact the phase derivative in this case differs from its nominal value by at most $L(n)e^2\phi^j$.

Interpolation on the cube and along shortest angle arcs proves the first upper bound. Add the uniform [algorithmic approximation](phase_repair.md) to obtain the second. All sensors lie in $[-1,1]$ by conservation of energy. To see the matching $\rho$ term take nominal alternating returns. The phase sum is an integer linear form with a coefficient of order $\phi^n$. Two true starting angles separated by $c\min(\rho,\phi^{-n})$ can have the same report and sensor gap of order $\min(1,\rho\phi^n)$ at quadrature. Training cannot distinguish them.

## Three probes of future motion

The remainder of the proof takes $\rho=0$. Anchor the tests at $\beta_*=(1/2,0,0)$. First activate $z$ for $k$ steps, then take $m=n-k$ nominal steps alternating $v,z,v,\ldots$. Write $\theta,\alpha$ for the initial phases. A short pulse has cosine $d$ and a nominal one cosine zero. Use three prefixes.

| Prefix | $\alpha$ | $a_0$ | $(p,q,\ell)$ |
| --- | ---: | ---: | ---: |
| Short | $\pi/4$ | $1$ | $(1,1,1)$ |
| Short, nominal | $\pi/8$ | $e^{-i\alpha}$ | $(1,1,0)$ |
| Short, short | $\pi/6$ | $2\cos\alpha$ | $(3,2,1)$ |

Each prefix is independent of $\beta$. Immediately after it $w=a_0 d e^{i\theta}+O(d^3)$. The leading deficits in $|z|^2$ and $Q_z$ are $pd^2$ and $qd^2$ with $p=|a_0|^2$, and the next local deficit is $\ell d^2$. These identities follow by one or two rotations. The last prefix also works at other fixed $\alpha$ using $p=4\cos^2\alpha$.

Let $\Theta_j$ be the sum of the nominal phases **before** tail letter $j$, starting the tail at $(\theta+k\alpha,\alpha)$. Define a row $U_j(\theta)$, zero on even steps and on odd steps given by
$$
 U_j(\theta)=-\tfrac\pi2\,\operatorname{Im}
 \left[a_0 e^{i(\theta+\Theta_1-2\Theta_j)}\right]\,
 (p,q,\ell\,\mathbf1_{j=1}).
$$
Use the limiting row
$$
 A=\frac{\phi^2}{\sqrt5}\sum_{j\ge1}\phi^{-j}U_j(0).
$$
At the first step the imaginary part is $-|a_0|$ in every row of the table. The sum of subsequent odd weights relative to the first is $\phi^{-1}$. Thus each probe reads a nonzero multiple of its $(p,q)$, and the first and third also have a nonzero last entry. The second isolates $H+Q$, the first then separates $L$, and the third separates $H$ from $Q$. The three rows span the coefficient space.

Choose a true terminal phase equal to $\pi/2$ modulo a turn at the anchor. For each $n$ keep the same lift as $d$ varies, taking the closest such phase to the nominal terminal value at $\theta=0$. Let $\theta(d)$ enforce that value. Let $G(d)$ denote the **exact lifted terminal phase sum** at $\beta_*+\Delta$ minus the anchor value, using the same inputs. Uniformly for nonzero $D=\|\Delta\|$ with both triples in the cube, the following two approximations hold as $n\to\infty$, $0<d\le e$.
$$
 \frac{G(d)}{\phi^m d^3}=A\Delta+o(D),\qquad
 \frac{d\,G'(d)}{\phi^m d^3}=3A\Delta+o(D). \tag{1}
$$
The derivative follows the anchored curve. It prevents large wrapped phase changes from evading a common distribution of tests. We give the estimates below.

## Statistical lower bound

Take the first probe with $d=e$. Change only $H$, by $c\min(a,1/(e^3\phi^n))$ for a sufficiently small positive constant $c$. On Cross, each mean changes by at most $K\eta^2$ times this difference, so the Gaussian relative entropy stays bounded by a small constant. Blind gives identical training distributions. For $a=0$ there is no term to prove. Equation (1) gives an angular separation of order $\min(1,a e^3\phi^n)$ with magnitude below one. At exact quadrature the anchor has value zero. The other modulus tends to one, so the same separation holds in sensor value. Testing by the nearer prediction and the two-point risk inequality give the stated squared lower order for every predictor.

## Computational lower bound, even under biased estimates

Let
$$
 b=\min(e,\phi^{-n/(r+2)}),\qquad M=\phi^n b^{r+2}\le1.
$$
Use $\beta_*$ as truth. Mix the three probes equally with a fourth two-short probe at an angle for which $L_r(0,\alpha)\ne0$ in the [sharp lower bound](phase_repair.md). Use $d=\tau b$ with $\tau$ uniform on $(0,1)$. This distribution is fixed before fitting and independent of any estimator. We show that every single fitted triple incurs mean squared error at least $c_r M^2$ on this mixture. Averaging that inequality over training proves the lower bound with the test supremum **outside** the expectation.

Suppose otherwise along a sequence of $n,e$ and fitted triples. Each probe then has squared risk $o(M^2)$. Pass to subsequences as needed.

1. If $D/b^{r-1}\to\infty$, let $\Delta/D$ converge and choose one of the three rows whose limiting directional response is nonzero. Put $B=\phi^m b^3 D$. Then $B/M\to\infty$. On any fixed small interval $[u,2u]\subset(0,1)$, $G(\tau b)/B$ converges in value and first derivative in $\tau$ to a nonzero multiple of $\tau^3$ by (1). The approximation in phase by the repaired algorithm at the fitted triple costs at most $K_r M\tau^{r+2}$ by the uniform upper proof. If $B\to0$ this cannot cancel a signal of order $B$. If $B$ tends to a finite positive value, then $M\to0$ and the limiting sine has positive squared integral. If $B\to\infty$, take $u$ small enough that the approximation costs less than $1/4$ radians. The derivative has constant sign and magnitude between positive multiples of $B$. The proportion of the interval where $|\sin G|\ge 1/2$ is bounded below, by changing variables and counting complete periods. The repaired sensor has modulus factor tending to one. Each case contradicts the assumed risk.
2. Otherwise, for $r\ge2$ let $\Delta/b^{r-1}\to\lambda$. In particular the fitted triple tends to $\beta_*$. On the fourth probe the angular error of the repaired prediction relative to truth, divided by $M$, tends to
   $$
    \phi^{-2}\left[\tau^3 A\lambda+\tau^{r+2}L_r(0,\alpha)\right].
   $$
   Here $A$ is computed at the fourth angle. To justify using the algorithmic expansion at a changing triple, in [the power recursion](phase_repair.md) replace $g$ by $(\pi/2)(1/2+\widehat\beta_H)$. The two trajectories being subtracted there use the same $Q,l$ and fitted triple, so only the derivative in spectator power enters. The starting discrepancy is independent of the triple. All remainder estimates are uniform on the cube and the coefficients are continuous. Also $\theta(d)\to0$ uniformly. Equation (1) contributes the first term. The two powers of $\tau$ are different, so the limit is bounded away from zero on some closed interval near zero where its magnitude is below $1/2$. On that interval taking the sine preserves a constant fraction, giving the contradiction.
3. For $r=1$, take a limit of the estimated triples. On the first two probes the algorithmic error is $O(\phi^n d^4)$ by the [single-pulse bound](phase_repair.md). The same quadrature argument forces the limiting errors in $H+Q$ and $L$ to vanish. In the first repaired round the supplied spectator power is **exactly** $Q_y$, so only the sum and $L$ matter for all tests. Replace the fitted triple by $(1/2,\widehat\beta_H+\widehat\beta_Q-1/2,\widehat\beta_L)$, eventually in the cube. This leaves the prediction unchanged and the new triple converges to $\beta_*$. Now the fourth probe has limiting scaled angular error $\phi^{-2}\tau^3 L_1(0,\alpha)$, again impossible.

The maximum of the three risk lower bounds controls their truncated sum up to a fixed factor. This proves the result once (1) is established.

## Checking the two sensitivity formulas

### Controlling the anchor as pulse size changes

The nominal terminal slope in $\theta$ is $F^{\rm fib}_{m+2}$, where $F^{\rm fib}_1=F^{\rm fib}_2=1$. The starting-angle estimate above gives a relative error $o(1)$ uniformly in $\theta,d$. Hence the lifted terminal map is strictly increasing with derivative bounded below by $c\phi^m$ and covers the line. The solution $\theta(d)$ is unique for the specified lift and smooth, with $\theta(0)=O(\phi^{-m})$.

In the rest of this section a dot denotes $d\,\partial_d$ along the anchored curve. With this derivative the anchor trajectory has
$$
 \max|\dot w|\le L(n)d,\qquad
 \max(|\dot P|+|\dot f|)\le L(n)d^2
 \tag{2}
$$
where $P$ denotes the pair of powers and $f$ the pair of lifted phases. To see the terminal condition's role let $J=\max|\dot f|$. The auxiliary and power estimates used above, now with an explicit cosine source of order $d$ on the prefix, give $L(n)d(1+J)$ and $L(n)d^2(1+J)$ respectively. Hence all injection derivatives have magnitude at most $L(n)d^2(1+J)$.

For the phase derivatives on the tail the incoming $v$ derivative is zero and the final sum vanishes. The solution of this linear shear recurrence is bounded by an absolute constant times the sum of absolute injection derivatives, including at its starting point. Indeed group a $v$ and $z$ update into the symmetric matrix with rows $(2,1),(1,1)$ in $z,v$ order. Its orthogonal eigendirections have eigenvalues $\phi^2$ and $\phi^{-2}$. For a possible last unpaired step use terminal row $(2,1)$ instead of $(1,1)$ and move its injection to the right. If the initial $z$ derivative is $u$, the final equation bounds $|u|$ by a constant times the sum of forcings after division by $F^{\rm fib}_{m+2}$. Propagate the contracting component forward. At the end the expanding component is bounded by the terminal row condition since its coefficient is bounded away from zero. Propagate this component backward. This proves the bound. The prefix itself adds only a bounded number of injections with $v$ fixed. Thus $J\le L(n)d^2(1+J)$, proving (2) by absorption.

Integrating (2) from zero shows that all anchor phases differ from their nominal values at $\theta(0)$ by at most $L(n)d^2$, even at the end. On the tail $C=O(L(n)d^2)$ with the same derivative bound, so power changes there are $O(L(n)d^3)$ with their dotted derivatives. In particular the $z$ deficit is $pd^2+O(L(n)d^3)$ and the $v$ deficit is $O(L(n)d^3)$. Transporting the auxiliary by the conjugate spectator phases gives
$$
 w\exp[-i(f_z+f_v)]
 =d\,a_0 e^{i(\theta(0)+\Theta_1-2\Theta_j)}+O(L(n)d^2)
$$
just before tail letter $j$, with nominal phases at $\theta(0)$. The same formula holds after applying a dot, since every nominal factor on the right is fixed.

### Comparing two exact trajectories

Let $\delta$ denote the fitted exact motion minus the anchor. For a scalar or vector $v$ write $[v]=|v|+|\dot v|$. Let $X_j$ be the maximum of $[\delta f]$ through tail position $j$ and similarly $W_j,P_j$ for $[\delta w]$ and $[\delta P]$. All differences vanish initially. For a smooth function of physical variables near these trajectories the difference and its dot can be bounded using bounded first and second derivatives, since the **anchor** derivatives are bounded by (2). In angle factors use $[\delta e^{if}]\le (1+|\dot f_*|)[\delta f]$ up to an absolute constant, so even large lifted differences are permitted.

On the tail $|C|\le L(n)d^2$ for both trajectories and $[\delta C]\le L(n)(d^2 D+P_{j-1})$. In the auxiliary equation carry the fitted undifferentiated unitary coefficient times the previous difference when bounding values. For derivatives carry that same coefficient times the derivative difference and use the derivative of the coefficient difference times the undifferentiated fitted state, plus the anchor coefficient derivative times the state difference. This avoids any product of two potentially large derivative errors. Summing and using the active power change gives
$$
 W_j\le L(n)(d^2 D+P_j+d X_{j-1}),\qquad P_j\le L(n)d W_j .
$$
For the second estimate use the fitted auxiliary of size $O(L(n)d)$ multiplying the derivative difference and (2) multiplying the value difference. Absorbing as before gives $W_j\le L(n)(d^2D+d X_{j-1})$, $P_j\le L(n)(d^3D+d^2 X_{j-1})$.

At tail letter $j$, the explicit change of $C$ at fixed anchor state has leading term
$$
 \tfrac\pi2 d^2\,\mathbf1_{j\ {\rm odd}}
 (p\Delta_H+q\Delta_Q+\ell\mathbf1_{j=1}\Delta_L),
$$
with bracket error at most $L(n)d^3D$. This follows from the power expansions and the Taylor formula for cosine at $\pi/2$. Varying the state costs at most $L(n)P_{j-1}$. In the injection, the leading effect is the negative imaginary part of this cosine change times the transported auxiliary above. A change in auxiliary costs $L(n)d^2 W_{j-1}$, a phase or denominator change costs $L(n)d^3(X_{j-1}+P_{j-1}+d^2 D)$, and replacing the argument by its linear part adds at most $L(n)d^3$ times the bracket of the change in its complex input. These bounds also follow by writing each dotted product difference with the undifferentiated fitted factor and the differentiated anchor factor. Therefore
$$
 [\delta h_j-d^3 U_j(\theta(0))\Delta]
 \le L(n)(d^4D+d^2 X_{j-1}).
$$
The weighted shear sum gives $X_j\le K d^3D\phi^j$ by absorption. Its remainder at $m$, divided by $d^3\phi^m$, is bounded by $L(n)dD=o(D)$ including the dot. The exact terminal weights are $F^{\rm fib}_{m-j+2}$. After division by $\phi^m$ they converge to $\phi^{2-j}/\sqrt5$ with summable majorant. Since $\theta(0)\to0$, dominated convergence for the rows proves (1), including the factor three from differentiating $d^3$.

## The constants on the finite test bank

The [calibration simulation](phase_tradeoff_test.md) uses a finite panel and a particular estimator, so the constants can be predicted. Hold $T=\phi^n e^3$ fixed and use any fixed quadrature probes in the proof with $d=\tau e$. Let $J$ map four Cross group means to the unconstrained triple by inverting the four gains and solving least squares on the four rows. Denote its derivative at the true means by $J'$ and put $K=2\eta^2 J'$. On this panel $\sigma=\eta^2$. With $Z$ four independent standard Gaussians, clipping is inactive near the true means at the interior triple $\beta_*$. Thus the estimation error for large $N$ is
$$
 \Delta=N^{-1/2}KZ+O_{L^2}(N^{-1}).
$$
The coefficient for the first two probes in the algorithmic expansion is zero. For the others write $L_r=L_r(0,\alpha)$ from [the power recursion](phase_repair.md). For fixed $r\ge2$ and $N\to\infty$, equations (1) and the uniform phase expansion give the following leading **signed sensor error** on each probe at the positive-sine quadrature.
$$
 -T\phi^{-k}\left[\tau^3 N^{-1/2} A K Z + e^{r-1}\tau^{r+2} L_r\right]
 +o_{L^2}(N^{-1/2}+e^{r-1}).
$$
The bounded clipped estimator is Lipschitz near the means and its exceptional probability decays exponentially in $N$. The uniform bounds in the proof and the Gaussian moment bounds therefore also justify linearizing sine and replacing the modulus factor by one in mean square.

On taking RMS over the tests and noise this gives
$$
 \sqrt{V^2/N+D_r^2 e^{2r-2}}+o(N^{-1/2}+e^{r-1}),\quad
 V^2=T^2\,\mathrm{avg}\ \phi^{-2k}\tau^6\|AK\|^2,\quad
 D_r^2=T^2\,\mathrm{avg}\ \phi^{-2k}\tau^{2r+4}L_r^2.
$$
The two contributions match at $\log_2 N=2\log_2(V/D_r)-2(r-1)\log_2 e$. In a finite sample use the actual four Gaussian draws per fit **before squaring** to retain the cross term. The sequential version has $D_r=0$. For the first repaired round with oracle coefficients use the RMS of $\sin(T\phi^{-k}\tau^3 L_1)$, since the phase need not be small. The power scaling alone omits the variation of $D_r$ with round and test bank. These constants concern only the specified fitted controller.
