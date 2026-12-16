# Remembering one unknown speed

15 December 2026. Working theorem motivated by the [blind forecast](readout_paths.md). [Numerical precision](readout_resolution.md) · [Related calibration problem](rotation_memory.md)

A hidden speed is shared by every occurrence of a command. The learner knows its distribution but cannot infer its value from the training data. At deployment it must predict the conditional mean for any sequence of commands, without intermediate readings. One solution keeps several possible trajectories alive and averages their sensor readings. Another stores a function of the unknown speed and postpones averaging. How much information does each need?

## Statement

Use angles in radians. Fix any $H>0$. The initial $(x,y)$ on the two-torus is known. Apply any finite sequence of the following commands, with positive durations and total duration at most $H$.
$$
 A:\quad \dot x=0,\quad\dot y=d,\qquad
 B:\quad \dot x=\cos y,\quad\dot y=0 .
$$
The final reading is $\cos x$. The same speed $d$ is used throughout. Its known law $\mu$ has compact support and dominates a positive constant times Lebesgue measure on some nonempty open interval. This includes two equally likely signs with magnitude uniform in $[.9,1.1]$. Training on A alone and B alone gives no information about $d$, even with every start and duration. The target is the expected reading over $\mu$, uniformly over starts and sequences.

For a B interval of duration $b_j$, write $a_j$ for the cumulative A time when it begins. The terminal phase and forecast are
$$
 X(d)=x+\sum_j b_j\cos(y+a_j d),\qquad P=\int \cos X(d)\,d\mu(d).       \tag{1}
$$

Define three costs for absolute error $\epsilon$ at every prefix.

* $D(\epsilon)$ is the minimum number of real coordinates in a recurrent state. At each fixed command order require continuous encoding in durations. A decoder can also use the start and command order. Past durations must be encoded. Real arithmetic and an arbitrary decoder are allowed.
* $B(\epsilon)$ counts bits with arbitrary encoders for **completed prefixes**. After encoding, an arbitrary continuation within budget may be supplied. Computation and intermediate rounding are unconstrained.
* $N(\epsilon)$ counts fixed trajectories. Fix real speeds $d_i$ and weights $w_i$ independently of starts and commands and output $\sum_i w_i\cos X(d_i)$. Signed weights are allowed. This is a restricted class of predictors.

For $L=\log(1/\epsilon)$, with natural logarithms, as $\epsilon$ tends to zero,
$$
 \boxed{
 D(\epsilon)\asymp \frac L{\log L},\qquad
 B(\epsilon)\asymp \frac{L^2}{\log L},\qquad
 N(\epsilon)\sim \frac L{2\log\log L}.
 }                                                               \tag{2}
$$
More precisely the optimal uniform error $E_n$ with $n$ fixed trajectories satisfies
$$
 \log E_n=-2n\log\log n+O(n).                                     \tag{3}
$$
Constants may depend on $\mu$ and $H$. Thus the number of necessary fixed trajectories grows asymptotically faster than the sufficient real memory for a general recurrent implementation. This compares **memory**, with no advantage in decoder work claimed. Adaptive or input-dependent nodes, general weighted states and learned output layers are outside (3). No restriction on their decoder is needed for the lower bound in (2) on continuous state.

## A sufficient continuous state

Keep elapsed A time and $m$ power sums $s_\ell=\sum_j b_j a_j^\ell$, $0\le\ell<m$. Each B increments these using the current clock. The decoder can approximate $X(d)$ with
$$
 x+\Re\left(e^{iy}\sum_{\ell<m}\frac{(id)^\ell}{\ell!}s_\ell\right).
$$
For $|d|\le M$, error is at most $H(HM)^m/m!$ by Taylor's formula on the real line. The expected cosine inherits this error by its Lipschitz bound. Take $m=(1+o(1))L/\log L$, chosen so the bound is at most $\epsilon/2$. Integrate the approximate cosine at the end. This rule is also associative on blocks. Append the second block by shifting its A times by the first block's elapsed A time using the binomial formula.

For storage normalize $a_j$ by $H$, so every moment lies in $[0,H]$. Rounding each normalized moment by $\delta$ changes the phase by at most $\delta e^{HM}$. A clock error $\delta$ changes the total future phase by at most $MH\delta$. Taking $\delta=c\epsilon$ with sufficiently small fixed $c$ gives the bit upper bound, also if the decoder appends a future segment. Rounding occurs once.

### The same state with two different output layers

There is a simpler implementation with the same asymptotic memory. Select $m$ distinct speeds in $[-M,M]$, even the very same nodes used by an ordinary Gaussian ensemble. Maintain a single A clock and the unwrapped $X(d_i)$ for each node. At the end, interpolate the phases with the degree $m-1$ polynomial and **then** apply the cosine and average over the speed law. The interpolation error is bounded by
$$
 \frac{\sup |X^{(m)}|}{m!}\max_{|d|\le M}\prod_{j=1}^m |d-d_j|
 \le H(2MH)^m/m!.
$$
This is the usual interpolation remainder, since the analytic continuation of the phase uses the actual lift. Large multiples of a whole turn may not be discarded independently at each node. A fine quadrature can compute the final integral. The phase approximation and averaging errors add. The exact arithmetic bound makes no assertion about stability of a badly conditioned node set.

By contrast, interpolating the **readings** at these same Gaussian nodes and integrating that polynomial gives exactly the original Gaussian average. Its worst case must pay (3). Changing only the output layer of the same state therefore changes the asymptotic trajectory count sufficient for a uniform guarantee. Time and working memory for a dense interpolating decoder can be higher. This distinction motivates the [matched decoder experiment](readout_decoder.md).

## Why the prefix must retain many independent numbers

The following argument uses only positive durations, one starting point and two more intervals. Let $a>0$ be small enough that $3a<H/2$ and $\cos(2ad)\ge1/2$ throughout the bounded support. With $n$ B intervals, place them at cumulative A times $ja/n$, $j=0,\ldots,n-1$. End the prefix with the last A interval so total A time is $a$. Take $x=y=0$. Choose durations $(2+u_j)\eta/n$ where $u$ is in the Euclidean unit ball in $\mathbb R^n$ and $3\eta<\min(H/4,1/4)$. Thus
$$
 X_u(d)=\frac{\eta}{n}\sum_{j=0}^{n-1}(2+u_j)\cos(jad/n)
 \quad\text{and}\quad 0\le |X_u|\le 3\eta .
$$

**Conditioning.** For any real vector $v$ and $n\ge2$,
$$
 \int\left|\sum_j v_j\cos(jad/n)\right|^2d\mu(d)
       \ge e^{-C n\log n}\|v\|_2^2.                               \tag{4}
$$
Choose a closed interval strictly inside the density lower bound and away from zero. Shrink $a$ if needed. Under $z=\cos(ad/n)$ its image is an interval of length comparable to $n^{-2}$ and the pushed measure dominates a constant times uniform probability there. The sum is a polynomial $p(z)=\sum_j v_j T_j(z)$ of degree below $n$ in Chebyshev polynomials. On that interval the maximum is at most $n$ times its normalized $L^2$ norm, by expanding in the orthonormal Legendre basis and using $|P_j|\le1$ on $[-1,1]$. Interpolate at $n$ equispaced points there. Each denominator factor in a Lagrange basis polynomial is at least $c/n^3$ and the numerators are bounded by two throughout $[-1,1]$. The global maximum is therefore at most $e^{C n\log n}$ times the local norm. Chebyshev orthogonality bounds $\|v\|_2$ by $\sqrt 2$ times the global maximum. This proves (4) with adjusted constants.

**A distinguishing continuation.** Extend by A to a cumulative time $s\in[a,3a]$ and by B for $\beta>0$. A zero-length extra A is omitted. The forecast difference between $u$ and $v$ as a function of $\beta$ has derivative at zero
$$
 -\int(\sin X_u-\sin X_v)\cos(sd)\,d\mu.
$$
Write $h=u-v$, $p_h=\sum_j h_j\cos(jad/n)$. By the mean value formula, $\sin X_u-\sin X_v=(\eta/n)p_h m(d)$ with $m\ge1/2$. Take the two probe times $s=2a\pm ja/n$ for each $j$. The sum of their cosines is $2\cos(2ad)\cos(jad/n)$. Weight those sums by $h_j$. The absolute value of the resulting combination of derivatives is at least
$$
 \frac{\eta}{2n}\int p_h^2\,d\mu .
$$
Since $\|h\|_1\le\sqrt n\|h\|_2$, some single probe has derivative of magnitude at least $\lambda_n\|h\|_2$ for $\lambda_n=e^{-C' n\log n}$. The second derivative of the difference is bounded by $\sup|X_u-X_v|\le \eta\|h\|_2$ for all such continuations. Take a sufficiently small fixed multiple of $\lambda_n$ as the final duration and compare with stopping after the extra A alone. At least one of the two differences has magnitude at least $e^{-C'' n\log n}\|h\|_2$.

If fewer than $n$ real coordinates are retained, the Borsuk–Ulam theorem on the boundary sphere gives antipodal coefficients with identical states. No decoder can distinguish them even with the same future commands supplied. Choosing $n=\lfloor c L/\log L\rfloor$ with $c$ small proves the lower bound. For bits, a packing of the ball at separation $3\epsilon e^{C''n\log n}$ contains $\exp(\Omega(nL))$ points by the volume bound. No two can share a code. This proves the second lower bound. Giving the initial state, fixed order or interval count to the decoder does not help here.

## The cost of averaging fixed trajectories

**Upper bound.** View $f(d)=\cos X(d)$ as an entire function. On the complex circle $|d|=R$,
$$
 |f(d)|\le\exp(H e^{HR}).
$$
The initial phase is real and the sum of B durations is at most $H$. For $R>2M$ the degree $2n-1$ Taylor polynomial has uniform error at most $2\exp(H e^{HR})(M/R)^{2n}$ on the support, by Cauchy's coefficient bound. The $n$-node Gaussian rule for the **whole probability measure** is positive, supported in its convex hull, and exact for this polynomial. The integral error is bounded by twice the polynomial error, using the same bound over the convex hull. Take $R=(\log n)/H$. This gives the upper half of (3). In the experiments we instead used separate Legendre rules on two short intervals. Those are convenient at moderate order and need not attain this asymptotic leading constant per total node.

**Lower bound.** A single A followed by one B is enough. Let $\nu=\sum_i w_i\delta_{d_i}$ and let $\delta$ be the worst forecast error. Choose a fixed $0<b<\min(1,H/2)$ for B and vary A time over $0<a<H/2$. Varying the initial $x$ bounds the modulus of
$$
 \int \exp(i b\cos(y+ad))\,d(\mu-\nu)(d)
$$
by $\delta$ for every $y$. Take its $k$th Fourier coefficient in $y$. Its modulus is $|J_k(b)|\,|\widehat\mu(ka)-\widehat\nu(ka)|$ with $\widehat\mu(t)=\int e^{itd}d\mu(d)$. Expanding the exponential as a product in $e^{iy}$ and $e^{-iy}$ gives the alternating series for $J_k$ with leading term $(b/2)^k/k!$ and a tail bounded by the first omitted term. Hence $|J_k(b)|\ge (b/2)^k/(2k!)$. By continuity and conjugation the maximum transform error on $[-kH/2,kH/2]$ is at most $2\delta k!(2/b)^k$.

Set $\tau=kH/(2n)$ and $Q(z)=\prod_{j=1}^n(z-e^{i\tau d_j})$. The trigonometric polynomial $|Q(e^{i\tau d})|^2$ vanishes on the approximating measure, has coefficient absolute sum at most $4^n$ and uses only the controlled frequencies. Thus
$$
 \int |Q(e^{i\tau d})|^2\,d\mu(d)
    \le 4^n\,2\delta k!(2/b)^k.                                    \tag{5}
$$
On a fixed interval $I$ with density bounded below and normalized uniform measure $U_I$, for small $\tau>0$ and every real phase $\theta$,
$$
 \int_I\log|e^{i\tau d}-e^{i\theta}|\,dU_I(d)\ge \log\tau-C.
$$
Indeed, shift $\theta$ by a multiple of $2\pi$ to within $\pi$ of the center phase. For an arc of length at most one the chord is at least a fixed multiple of the absolute phase difference on this lifted interval. The average of $\log|d-u|$ over $I$ is uniformly bounded below over all $u$. Apply Jensen's inequality to the product and the density bound. The left side of (5) is at least $c(c'\tau)^{2n}$, uniformly over node positions. Taking $k=\lfloor n/\log n\rfloor$ gives $2n\log\tau=-2n\log\log n+O(n)$ and $\log k!=O(n)$. This proves (3). Monotonicity and inversion give the last assertion of (2).

The argument does not require real sensor observations during deployment. If observations update the law of the speed, or if the speed is resampled between tokens, equation (1) changes. The theorem concerns only a fixed latent parameter in an open-loop forecast.

## Prior work and scope

Polynomial representation, interpolation across uncertain parameters, changing variables to reduce phase errors and quadrature under a prior all have substantial precedent.

* [Xiu and Hesthaven, SIAM Journal on Scientific Computing, 2005](https://publications.sci.utah.edu/publications/xiu05/Xiu_SIAM_JSC2005.pdf#page=5) evaluate differential equation solutions at collocation nodes and interpolate in random inputs. The phase decoder here is an instance of stochastic collocation. [Desai, Witteveen and Sarkar, Journal of Vibration and Acoustics, 2013](https://ir.cwi.nl/pub/21410) report improved polynomial approximation of an oscillatory response by aligning phases in time. Our ablation compares interpolation of the real lifted coordinate and interpolation of the periodic response across parameters at one fixed time.
* [Dao, De Sa and Ré, NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/file/62f91ce9b820a491ee78c108636db089-Paper.pdf#page=4) use Gaussian quadrature to approximate kernel Fourier averages. [Ma, Wu and Yang](https://arxiv.org/pdf/2404.08913) use moment matching and trigonometric moment matrices to bound approximation by finite Gaussian mixtures. The polynomial in (5) witnesses a missing trigonometric moment. The sensor's $k$th spatial harmonic sets the price of recovering the transform at a wider range of frequencies here.
* [Goda, Kazashi and Tanaka](https://arxiv.org/pdf/2401.07196) establish lower estimates for numerical integration on analytic function classes. Using a large ambient function class alone would give no lower bound on a smaller family of attainable signals. Our lower construction uses only a single switch.
* Continuous encoders and antipodal collisions are standard in nonlinear approximation, for example [DeVore, Howard and Micchelli, Manuscripta Mathematica, 1989](https://gwern.net/doc/cs/algorithm/1989-devore.pdf#page=6). What requires a separate argument here is a quantitative family of **allowed positive-duration continuations** that can distinguish prefixes of bounded total duration. The decoder receives a future command rather than a requested parameter value.

The result to check against further prior work is the joint rate comparison (2)–(3) under precisely the stated information model. There is no claim of priority for interpolating a latent state, maintaining a distribution over trajectories, using moments or performing a quadrature after interpolation.

## Seeing the schedule changes the problem

The poor showing of fixed weights against tuned weights in the [duration experiment](speed_replication.md) raises a specific question. What can a linear average of **sensor readings** do if its weights depend on the schedule? Keep $H$ fixed and the starts arbitrary. The weights and any chosen speeds below must be independent of the start, including its $y$ coordinate.

**One A then one B.** Allow the nodes and weights to be selected after seeing the durations. With arbitrary real speed nodes, the optimal uniform error now has logarithm $-n\log n+O(n)$. With fixed nodes in the support and duration-dependent signed weights the error is between $\exp(-n\log n-O(n))$ and $\exp(-\tfrac12 n\log n+O(n))$. Both give order $L/\log L$ trajectories.

**Arbitrary schedules.** If both nodes and weights can depend on the entire schedule, $\Theta(L/\log L)$ trajectories suffice and are necessary. The upper bound can use positive weights and speeds in the support. Constructing the weights may itself require solving an integration problem. No rate assertion for arbitrary schedules with fixed nodes and varying weights follows from the upper bound.

### Proof

For the lower bound fix small positive A and B durations $a,b$ with $a+b\le H$. Hold these fixed for the whole construction. Write $z=e^{iad}$. The $y$ harmonics through degree $n$ imply that moment errors for Laurent powers $z^{-n},\ldots,z^n$ are bounded by $2\delta n!(2/b)^n$ as before. Use the same annihilator (5) with step $\tau=a$ independent of $n$. Its true squared integral is at least $\exp(-C n)$ by the interval argument. Therefore $\log\delta\ge -n\log n-O(n)$. Choosing the rule after observing the durations cannot change this conclusion.

For the matching upper bound push the law to the unit circle by $d\mapsto e^{iad}$. An $n$-point Szegő quadrature integrates Laurent powers with indices $-(n-1),\ldots,n-1$ exactly. To see this, consider the space of polynomials through degree $n-1$ in the pushed $L^2$ norm. It has dimension $n$ by the interval assumption. On the subspace through degree $n-2$, multiplication by $z$ is an isometry into this space. Extend it to a unitary map, by completing bases, and take its spectral measure at the constant one. Its first $n-1$ powers acting on one give $z^k$ exactly and negative moments follow by conjugation. Each eigenvalue has a real speed preimage. These speeds can be outside the support. For $a=0$ one node suffices. Expanding the integrand in $y$ gives coefficients of modulus $|J_k(b)|$. Uniformly for $0\le b\le H$ the discarded tails sum to $\exp(-n\log n+O(n))$ or less, by the factorial bound in the [pilot](speed_pilot.md). Both measures have mass one.

There is another construction using fixed speeds with signed weights. For odd $n=2m+1$ select equally spaced $d_j$ inside an interval of positive density of width less than $\pi/H$. Set $\theta=ad$. For $a>0$, trigonometric interpolation of degree $m$ at $\theta_j=ad_j$ has real cardinal functions
$$
 \ell_j(\theta)=\prod_{l\ne j}
 \frac{\sin((\theta-\theta_l)/2)}{\sin((\theta_j-\theta_l)/2)}.
$$
There are $2m$ sine factors so the product is a trigonometric polynomial of degree at most $m$ and takes the required nodal values. On the support, each numerator is at most $C a$ in absolute value. Each denominator is at least $c a |j-l|/n$. Thus $\sum_j |\ell_j|\le e^{C'n}$ uniformly, using the factorials from the products of index differences. Integrate these functions against the speed law to obtain weights. They are independent of $x,y$ and give exact integration through degree $m$. Multiplying the Bessel tail by this exponential still gives the claimed upper bound. At even $n$ ignore one node. The possibility of exponentially large weights is relevant with noisy or imperfect fitted states.

Finally consider any schedule with
$$
 C(d)=\sum_j b_j e^{ia_j d},\qquad X(d)=x+\Re(e^{iy}C(d)),\qquad |C|\le H.
$$
The Fourier coefficients in $y$ of $\exp(i\Re(e^{iy}C(d)))$ have moduli $|J_k(|C(d)|)|$, with the order-zero coefficient real and the negative coefficients determined by the positive ones up to conjugation and sign. Their dependence on $d$ is continuous even where $C=0$. Match the real order-zero coefficient and both real coordinates through harmonic $m$. The vector of $2m+1$ integrals belongs to the convex hull of a compact image of the speed support. Carathéodory's theorem gives a probability distribution on at most $2m+2$ speeds matching it. The tail again costs at most $\exp(-m\log m+O(m))$. This gives the arbitrary-schedule upper bound. The one-switch lower bound remains in force.

### Relation to the fitted rule

Weighted on the [duration grid](speed_pilot.md) keeps Gaussian nodes fixed. Its matrix is a Gram matrix of functions of the known start. Solving against their prior average is an application of optimally weighted kernel quadrature, with an explicit dependence on duration. It targets mean square over starts. The cardinal construction above addresses worst-case absolute error and need not be stable. Neither requires the true hidden speed.

The relevant standard tools include [Kim and Reichel on Szegő rules, p. 2](https://www.math.kent.edu/~reichel/publications/sz.pdf#page=2), [Bayer and Teichmann on positive cubature](https://arxiv.org/pdf/math/0502473#page=3), [Huszár and Duvenaud on optimizing quadrature weights](https://arxiv.org/pdf/1204.1664) and [Narayanan, Zhang and Li on moment representations of ensembles](https://arxiv.org/pdf/2009.02646). These results motivate the techniques. The particular rates above require both the harmonic tail and attainable forecast family in this problem.
