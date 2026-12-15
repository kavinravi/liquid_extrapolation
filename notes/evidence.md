# How many weighted sums of a long history suffice?

15 December 2026 UTC. A finite-sample filtering problem where increasing the input length keeps total information of order one. This sets up a test of the **kind of recurrence** a time-dependent network needs. A scalar nonlinear filter is exact. A parallel product of small matrices is also exact. Compressing the raw observations to a few linear combinations before applying an arbitrary neural network incurs a specific approximation cost.

## Experiment

Fix $q>0$ and $\kappa\ge0$. Generate an unobserved sign $\theta_i\in\{-1,1\}$, initially fair, with probability $(1-a)/2$ of flipping at each subsequent step, independently, where $a=e^{-\kappa/n}$. Observe
$$
 X_i=\sqrt{q/n}\,\theta_i+Z_i,\quad Z_i\overset{\rm iid}\sim N(0,1),\quad 1\le i\le n .
$$
The independent noises are independent of the signs. The goal is to predict the final sign under squared loss. Write $F(X)=\mathbb E[\theta_n\mid X]$. By orthogonality, the excess risk of any estimate over the optimal prediction equals its mean squared distance to $F$. In particular we can compute this excess directly without subtracting two noisy losses.

This scaling matters. Making the record longer gives more observations, but it also makes each one weaker. The terminal signal stays substantial. With $S=\sum X_i/\sqrt n$,
$$
 \mathbb E F^2 \ \ge\
 \frac{(\mathbb E\,\theta_n S)^2}{\mathbb E S^2}
 \ \ge\ c_0:=\frac{q e^{-2\kappa}}{1+q}>0,
$$
since $\mathbb E[\theta_i\theta_n]=a^{n-i}$. Even for large $n$, predicting zero incurs a definite cost. If we predict the sign after an additional time $t$ without observations, the conditional mean is $e^{-\kappa t} F$ and the corresponding optimal squared approximation errors scale by $e^{-2\kappa t}$.

## A scalar filter and an exact parallel control

Let $R_i$ be half the posterior log odds after observation $i$. Given $R_0=0$, put
$$
 b=\sqrt{q/n},\qquad
 \phi(r)=\operatorname{atanh}(a\tanh r),\qquad
 R_i=\phi(R_{i-1})+bX_i,\quad F=\tanh R_n .
$$
For $\kappa=0$ use $\phi(r)=r$. The transition multiplies the previous posterior mean by $a$, and the ratio of the two Gaussian densities at $X_i$ is $e^{2bX_i}$. These observations give the recursion directly. In mean coordinates it has another form. Let $u_i=\tanh(bX_i)$, $h_0=0$. Then
$$
 h_i=\frac{a h_{i-1}+u_i}{1+a u_i h_{i-1}}.
$$
First relax toward zero at rate $\kappa$ for time $1/n$. Then integrate $\dot h=bX_i(1-h^2)$ for one unit. For $\ell=bX_i\ne0$ this last field is
$$
 \dot h=|\ell|(1+\mathrm{sign}(\ell)h)\big(\mathrm{sign}(\ell)-h\big).
$$
This is an exact relaxation toward a bounded target with a positive, state-dependent rate in the open interval. At zero input use zero rate. The two fields are run successively. A single frozen-rate Euler step does not in general implement the second field.

Equivalently apply the product of the input-dependent matrices
$$
 \begin{pmatrix}a&u_i\\a u_i&1\end{pmatrix}
$$
to $(0,1)^\top$, then divide the first entry by the second. The positive denominators follow from $|h_i|,|u_i|<1$ in exact arithmetic. Scaling intermediate matrices by any positive factor leaves the answer unchanged. This is a two-coordinate homogeneous linear update with **multiplicative input dependence**. Its products can be evaluated by an associative prefix scan. It falls outside the compression class below. In floating point it is also possible to propagate the two nonnegative forward probabilities with common rescaling to avoid cancellation.

## The dimension theorem

An algorithm can observe up to $d$ real numbers of the form $v_j^\top X$, with arbitrary real coefficients. The direction $v_j$ can depend measurably on earlier answers, independent randomness, $q,\kappa,n$ and the entire training set if independent of this test record. No other access to this record is allowed. The output can be **any measurable function** of this information. Let $E_{n,d}$ be the infimum of excess risks.

* If $\kappa=0$, then $E_{n,1}=0$. Just compute $\tanh(b\sum_i X_i)$.
* For any fixed $\kappa,q>0$ there are positive constants $c,C,\gamma$ depending only on these parameters such that
$$
 \boxed{\qquad c d^{-3}\ \le\ E_{n,d}\ \le\ C d^{-3},
       \qquad 1\le d\le\gamma n.\qquad}
$$
The upper bound holds for every $1\le d\le n$. The lower bound needs the restriction. Using all $n$ coordinates is exact. The root mean squared approximation error in the stated range is thus of order $d^{-3/2}$. These are information bounds, allowing unlimited computation after measurement.

A fixed linear recurrence with time-dependent matrices and linear injection of each scalar $X_i$, followed by an arbitrary head on its final $d$ coordinates, is in this class. So are any $d$ fixed convolution outputs or fixed weighted attention sums of **raw observations**. Nonlinear token maps, weights chosen after inspecting the record, and general selective state-space models need separate analysis. Our lower bound does not cover them. In particular using the displayed two-dimensional product is perfectly consistent with the theorem.

All arguments below are finite-dimensional and uniform in $n$. A limit diffusion is unnecessary.

## Bounds on the recursion

Use two reference distributions on $X$. Write $Q_0=N(0,I_n)$ and $Q_+=N(b{\bf1},I_n)$, the latter corresponding to an all-positive record of latent signs. In this section estimates hold under either. Constants below can change between displays and can depend on $q,\kappa$ and any fixed moment order. Denote $L^p$ norms by $\|\cdot\|_p$.

Put $S_j=b\sum_{i=1}^j X_i$, with $S_0=0$, and $M=\max_{0\le i\le n}|R_i|$. Since $\phi$ preserves sign and $|\phi(r)|\le |r|$,
$$
 S_j-\max_{i\le j}S_i\ \le\ R_j\ \le\ S_j-\min_{i\le j}S_i.
$$
This follows by induction, using $\phi(r)$ between $0$ and $r$ for $r\ge0$ and between $r$ and $0$ otherwise. The independent centered Gaussian increments in $S$ have total variance $q$, and its possible drift is at most $q$ in magnitude. Stopping the exponential martingale of the centered sum at the first upcrossing of $x$ bounds the maximum tail by $\exp(-x^2/(2q))$, after optimizing the exponential parameter. Apply also to the negative sum. Thus every fixed exponential moment of $M$ is bounded uniformly in $n$.

Here and below $A=C\exp(CM)$ denotes a random bound, allowing larger constants on different occurrences. For $|r|\le M$ and $D(r)=1+(1-a^2)\sinh^2 r$,
$$
 \phi'(r)=a/D(r),\qquad
 \phi''(r)=-a(1-a^2)\sinh(2r)/D(r)^2.
$$
In particular $0<\phi'\le1$, $|\phi(r)-r|+|1-\phi'(r)|+|\phi''(r)|\le A/n$ and
$$
 |n\phi''(r)+2\kappa\sinh(2r)|\le A/n .
$$
Use $a=1-\kappa/n+O(n^{-2})$, $D\ge1$ and integrate the derivative bound for the first difference. Summing the recursion over an interval of $m\ge1$ steps, the drift and the deviations $\phi(r)-r$ cost at most $A m/n$. The same Gaussian maximal bound with variance $qm/n$ now gives, for every fixed $p\ge1$,
$$
 \left\|\max_{0\le j\le m}|R_{i+j}-R_i|\right\|_p\le C_p\sqrt{m/n}
 \quad(0\le i\le n-m).
$$

## Upper bound by two measurements per block

Write $G_{ij}=\prod_{k=i}^{j-1}\phi'(R_k)$ for $i\le j$, with empty product one. Each $G$ is in $(0,1]$ and $1-G_{ij}\le A(j-i)/n$. The gradient components are $b\,g_i$ with
$$
 g_i=(1-F^2)G_{in},\qquad g_{i+1}-g_i=(1-\phi'(R_i))g_{i+1}.
$$
For $i,j<n$ the first differences satisfy
$$
 \| (g_{i+1}-g_i)-(g_{j+1}-g_j)\|_4
 \le \frac Cn\sqrt{|i-j|/n}.
$$
Indeed $|g_i-g_j|\le A|i-j|/n$, and the mean value theorem bounds $|\phi'(R_i)-\phi'(R_j)|$ by $A |R_i-R_j|/n$. Apply the preceding moment bounds and Cauchy–Schwarz.

For $d\ge2$ take $\lfloor d/2\rfloor$ consecutive blocks, as equal as possible. In each record the sum and the index-weighted sum, using just one measurement on a singleton. Let $P$ be orthogonal projection onto the resulting subspace of blockwise linear vectors. Within each block use its first value and first difference to approximate $g_i$ by a linear function of $i$. The $L^4$ error per component is at most $C d^{-3/2}$ by summing the last inequality on a block of length at most $C n/d$. Projection minimizes squared error pointwise, so, by the triangle inequality in $L^2$ applied to the sum of squared component errors, under $Q_0$
$$
 \mathbb E_0 \|(I-P)\nabla F\|^4\le C d^{-6},
$$
where an unadorned vector norm is Euclidean. Here $n b^2=q$. For $d=1$ the eventual upper bound follows by boundedness of $F$.

Output $\widehat F(PX)=\mathbb E_0[F(X)\mid PX]$. To control its error take independent standard Gaussian vectors $X,Z$ and rotate the discarded part,
$$
 Y_t=PX+(I-P)(X\cos t+Z\sin t),\qquad 0\le t\le\pi/2 .
$$
At each time $Y_t$ is standard Gaussian and its derivative is independent centered Gaussian with covariance $I-P$. Conditional Jensen, integration of the derivative of $F(Y_t)$, and the fourth moment of a scalar Gaussian give
$$
 \mathbb E_0|F-\widehat F|^4
 \le\mathbb E |F(Y_0)-F(Y_{\pi/2})|^4
 \le C\mathbb E_0\|(I-P)\nabla F\|^4 .
$$
Finally the density of the true marginal of $X$ relative to $Q_0$ is $L=\mathbb E_\theta\exp(b\theta^\top X-q/2)$. Jensen gives $\mathbb E_0 L^2\le e^q$. Cauchy–Schwarz transfers the bound to squared error at most $C d^{-3}$ under the true law.

## A lower bound even for adaptive measurements

Use $Q_+$. The true mixture assigns probability $\tfrac12[(1+a)/2]^{n-1}\ge e^{-\kappa}/2$ to this component. It suffices to lower-bound the mean squared error in approximating the **same** $F$ under $Q_+$. This is not a request to estimate a sign known to be positive. $F$ is the fixed filter computed for the original mixture.

Under $Q_+$, $\mathbb E_+ F\ge c_0$. To see this, under the original law $\mathbb E[F\mid\theta_n=+1]=\mathbb E F^2$ by sign symmetry and the projection identity. The all-positive shift dominates each latent path coordinatewise, and $F$ is increasing in every observation by the gradient formula.

### The second derivative on a short final interval

Fix $m\ge2$, $m/n\le\delta\le1$. Consider any vector $v$ supported on the last $m$ coordinates with zero sum. Write $V_k=\sum_{i\le k}v_i$, with $V_0=V_n=0$, and $U_k=\sum_{i\le k}v_i G_{ik}$. Differentiating the recursion twice in direction $v$ gives
$$
 v^\top(\nabla^2 F)v=\frac qn\left[
   -2F(1-F^2) U_n^2+
   (1-F^2)\sum_{k=1}^{n-1}G_{k+1,n}\phi''(R_k)U_k^2
 \right].
$$
The first variation of $R_k$ is $bU_k$. Each second variation inserts $\phi''$ at a transition and then propagates by the remaining first derivatives. We claim the following *simultaneous* estimate with a single nonnegative random variable $B$ for all such $v$.
$$
 \left|v^\top(\nabla^2 F)v+
         \frac{4\kappa q}{n^2}F\|V\|^2\right|
 \le \frac{q}{n^2}B\|V\|^2,\qquad \mathbb E_+ B\le C\sqrt{\delta}.
$$

Indeed summation by parts gives
$$
 U_k-V_k=\sum_{j<k}(\phi'(R_j)-1)G_{j+1,k}V_j.
$$
Each difference is bounded by $A\sqrt m\|V\|/n$. Therefore $n U_n^2\le A\delta\|V\|^2$ and $\sum_k|U_k^2-V_k^2|\le A\delta\|V\|^2$ by Cauchy–Schwarz. In the sum the coefficient $(1-F^2)G_{k+1,n} n\phi''(R_k)$ is bounded by $A$. Throughout the final interval it differs from $-4\kappa F$ by at most
$$
 A\left(\delta+\max_{n-m\le j\le n}|R_j-R_n|\right).
$$
Use the estimate on $n\phi''$, the bound on $1-G$, the derivative of $\sinh(2r)$ and $(1-F^2)\sinh(2R_n)=2F$. This expression, with a sufficiently large choice of constants in $A$, also absorbs the two summation errors and serves as $B$. Its expectation is bounded as claimed by the maximal increment estimate. Uniformity over $v$ matters because the algorithm may select directions adaptively.

### The missing Gaussian directions

Let $\mathcal A$ contain the random seed, choices and answers of the algorithm. Each new direction is chosen before seeing its answer, using only the preceding information. Under $Q_+$, conditional on $\mathcal A$, the remaining randomness of $X$ is a standard Gaussian in the orthogonal complement of the span of all asked directions, plus a known conditional mean. This follows inductively by projecting each new direction off the preceding ones. A zero residual direction adds no information. On a nonzero residual direction the corresponding fresh normal coefficient is independent of the remaining Gaussian coordinates. One may pad early stopping with zero directions.

Take $\delta>0$ sufficiently small, depending only on $q,\kappa$. With probability at least $c_0/4$ under $Q_+$ the following two bounds hold together.
$$
 \mathbb E_+[F\mid\mathcal A]\ge c_0/2,\qquad
 \mathbb E_+[B\mid\mathcal A]\le\kappa c_0 .
$$
The first event has probability at least $c_0/2$ by boundedness and the mean estimate. Markov's inequality and the choice of $\delta$ bound the probability of failing the second by $c_0/4$. On this event the conditional expected Hessian has negative quadratic form at most $-\kappa q c_0\|V\|^2/n^2$ on every vector under consideration.

Take $m=\lfloor\delta n\rfloor$ and $\gamma$ small enough that $m\ge 2d+1$ and $m\ge\delta n/2$ when $1\le d\le\gamma n$. In local coordinates on the final $m$ positions choose cumulative sums $V$ in the span of the $2d$ sine waves $\sin(\pi l j/m)$, $1\le l\le 2d$, $0\le j\le m$. Both boundary values vanish. Their first differences span a space of dimension $2d$. Orthogonality of the sine waves and the discrete Dirichlet Laplacian eigenvalues $4\sin^2(\pi l/(2m))$ give
$$
 \|v\|^2\le (2\pi d/m)^2\|V\|^2 .
$$
At least $d$ dimensions of this space are orthogonal to all asked directions. Choose an orthonormal list $v_1,\ldots,v_d$ there conditional on the transcript. A fixed ordering in Gram–Schmidt on projected coordinate vectors suffices for measurability.

Under the conditional Gaussian law the variables $Z_l=v_l^\top(X-\mathbb E_+[X\mid\mathcal A])$ are independent standard normals. The functions $(Z_l^2-1)/\sqrt2$ form an orthonormal set orthogonal to constants. Conditional integration by parts twice gives
$$
 \mathbb E_+[F(Z_l^2-1)\mid\mathcal A]
   =\mathbb E_+[v_l^\top(\nabla^2 F)v_l\mid\mathcal A].
$$
Here $F(Z_l^2-1)$ denotes multiplication of $F(X)$ by $(Z_l^2-1)$. The integration varies $X$ only along an unmeasured direction while keeping the transcript fixed. Smoothness and the exponential moment bounds justify the identity, also directly for fixed $n$ since the derivatives are bounded at fixed positive $\kappa$. On the stated event each right side has magnitude at least $c/d^2$. By Bessel's inequality the conditional variance of $F$ is at least $d(c/d^2)^2/2$. Averaging and then multiplying by the mixture mass proves the lower bound.

The constants can be small. This theorem gives an order and a mechanism, with no promise that a trained two-coordinate model will be more accurate on a finite grid than a wide linear filter.

## Reading this alongside prior work

* The binary update and the need to discount previous evidence are established. [Veliz-Cuba, Kilpatrick and Josić](https://www.colorado.edu/amath/sites/default/files/attached-files/velizcuba_siamrev16.pdf) analyze decision making in changing environments. Their equation (3.4) gives the hyperbolic-sine discount for continuous log odds. With our half log odds and flip intensity $\kappa/2$, the deterministic term is $-(\kappa/2)\sinh(2R)$. Here the discrete transition is exact at each duration.
* A parallel prefix product is an important baseline. [Hassan, Särkkä and García-Fernández](https://arxiv.org/abs/2102.05743) formulate hidden Markov filtering, smoothing and Viterbi inference with associative operators. The two-state formula here is a specialization. [Mah and Williams](https://openreview.net/pdf?id=nqSKma5ljd) also compare linear recurrences to exact belief updates, including near-optimal behavior on their examples. A [2026 follow-up listing](https://lacuna.tiptreesystems.com/work/linear-approximations-to-hmm-filtering) points to [a manuscript by Mah and colleagues](https://openreview.net/forum?id=9ETaeeas7a). Its full text could not be verified through OpenReview during this pass. Check that paper directly before any priority claim. The bound here permits an arbitrary measurable output function of the linear measurements and fixes a particular length-dependent Gaussian experiment.
* Work on [wavelet compression of HMM observations](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0286074) chooses blocks from the data and allows only self-transitions within them. The [two-sum construction](bridges.md) fixes blocks independently of readings, retains the endpoint transition law and approximates the distribution conditional on those endpoints. Data-dependent compression that inspects every sample is outside the linear query theorem. [Integrated continuous-time HMMs](https://arxiv.org/abs/1807.11907) also address observations depending on a hidden interval trajectory.
* [Hofmann, Müller-Gronbach and Ritter](https://doi.org/10.1006/jcom.2001.0627) compare linear and standard information for approximating a whole scalar stochastic trajectory in an integrated norm. [Müller-Gronbach](https://arxiv.org/abs/math/0503531) studies terminal approximation from sequential point observations of a Brownian driver. The experiment here gives a finite Gaussian vector with a mixture distribution, lets each question be any linear functional, and evaluates a single posterior at the final step. The distinction between integrated and terminal loss and between point queries and arbitrary measurements matters for the exponent.

See also the [gain calculation](weak_signals.md) for pre-normalized attention and positive smoothers. These references delimit the comparison. No exhaustive literature claim is implied.
