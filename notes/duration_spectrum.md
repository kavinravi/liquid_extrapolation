# Exactly which test durations can short records certify?

15 December 2026 UTC. This result concerns a family of nonlinear changes to the observation clock in the [joint sensor experiment](conjugate_model.md). It gives a transfer law for arbitrary training distributions. The same model is used at every test length. We compare predictors at population level, independently of how they are trained.

## Three conclusions

* Training at log intervals $z_1,\ldots,z_m$ gives a **linear bound** on unseen excess error precisely at translations that are integer combinations of $1,z_1,\ldots,z_m$. An irrational spacing can determine the correct prediction at every length from exact population data, while failing to control how much a small training error is amplified at a specific new length.
* **No fixed finite set** of training intervals gives a uniform linear bound over all finer test grids in this family. Giving any positive fraction of the training law an absolutely continuous density suffices. The best constant depends on the law.
* There is a sharp formula for how much unseen error is possible at each population training error budget. For example, for one additional badly approximable irrational spacing and smoothness $s$ in the log coordinate, worst-case unseen squared error is of order $\epsilon^{s/(s+1)}$ at training excess $\epsilon$. A continuous spread of spacings improves that order to $\epsilon$.

This is a model of a specific ambiguity. The durations act by a translation in an unknown periodic coordinate. The derivative in ordinary sensor magnitude can oscillate all the way down to zero, so this model and the [smooth-at-zero class](unknown_link.md) have different regularity. The exact periodic identity is important to the claims below.

## Model

Use $h_0=1/16$, $h=h_0 4^z$, $b=\log 2$ and $X$ uniform on $[-1,1]$. Let $G$ be an increasing lift of a circle map, meaning $G(a+1)=G(a)+1$, with derivative between fixed positive constants, with slack at one. Each reading has mean response
$$
 u=|x|,\quad a=\log_2 u,\qquad
 m^G_z(x)=.4\operatorname{sign}(x)\,2^{G^{-1}(G(a)+z)}
$$
with value zero at zero. Thus $m^G_k(x)=.4x\,2^k$ for every integer $k$ where the response is in range. On $0\le z\le1$ the absolute mean is at most .8. The binary polarity $S$ has conditional mean $\theta m^G_z(X)$ given coordinate and sign. The independent coordinates, fair initial sign, conditional independence and sign transition with correlation $e^{-\kappa h}$ are as in [the previous model](unknown_link.md#model-and-result). Both predictors use the same true rate $0\le\kappa\le K$.

The truth uses $G$ and a candidate uses another admissible lift $F$. Each predicts the sign after seeing the current measurement, by the corresponding exact filter. Denote the candidate's expected excess squared sign loss by $E_\nu$ on short labelled records of a fixed finite length, averaging all positions. Each record has a fixed $z\sim\nu$ on $[0,1]$. At test take one unit of time, $n\ge64$ readings at $1/n$, with $q=\log_4(n/16)$ and $z=-q$. Denote the terminal excess squared loss by $R_n$. By conditional expectation, excess sign loss is the squared discrepancy of the two posterior predictions, averaged under the true law.

Write
$$
 P(a)=F(G^{-1}(a))-a,\qquad
 D_j(\nu)=\int 4^z\sin^2(\pi jz)\,d\nu(z),
 \qquad H_j(q)=\sin^2(\pi jq).
$$
Then $P$ is periodic of period one. Write $P_j$ for its complex Fourier coefficients on one period. With constants uniform in both clocks, $n$, $\nu$ and $\kappa$,
$$
 \boxed{\displaystyle
 E_\nu\asymp\sum_{j\ge1}|P_j|^2 D_j(\nu),\qquad
 R_n\asymp\sum_{j\ge1}|P_j|^2 H_j(q).} \tag{1}
$$
The estimates concern finite, nonlinear changes in the clock. They do not use a linearization. The constant Fourier mode has no effect on any prediction.

## A finite filter comparison

Here is a useful step independent of periodicity. For any two fixed scalar scores $f,g$ bounded by $M$, let their evidence increments on a unit test record be $S_i f(X_i)/\sqrt n$ and $S_i g(X_i)/\sqrt n$. The true signed response is $\tanh(f/\sqrt n)$. With the common sign rate as above the mean squared discrepancy of the terminal filter outputs is comparable to $\|f-g\|_2^2$, uniformly over $n\ge1$. All constants below may depend on $K,M$. The lower bound permits a positive switching rate.

Condition first on all coordinates and use a reference law of independent fair polarities. Under the reference the conditional density ratio of the true law is
$$
 L=\mathbb E_{\theta}\exp\left(\sum_i \theta_i S_i f(X_i)/\sqrt n\right)
       \bigg/\prod_i\cosh\left(f(X_i)/\sqrt n\right).
$$
By Jensen's inequality and fairness of every sign, $L\ge e^{-M^2/2}$. By Jensen once more, now applied to the square, and $\cosh v\le e^{v^2/2}$, $\mathbb E_S L^2\le e^{2M^2}$. The subscript $S$ below always denotes the conditional reference law.

The two half log odds $Z_i,W_i$ start at zero, apply $\psi(t)=\operatorname{atanh}(\rho\tanh t)$ with $\rho=e^{-\kappa/n}$, then add their respective increments. Their difference $D_i^*=Z_i-W_i$ satisfies
$$
 D_i^*=A_{i-1}D_{i-1}^*+S_i\delta_i,\qquad
 0\le A_{i-1}\le1,\qquad
 \delta_i=(f(X_i)-g(X_i))/\sqrt n ,
$$
where $A$ is the secant slope, using the derivative at coincident inputs. Iterated conditioning on the past gives
$$
 \mathbb E_S |D_i^*|^2\le V_i,\quad
 \mathbb E_S |D_i^*|^4\le 3V_i^2,\quad
 V_i=\sum_{l\le i}\delta_l^2 .
$$
For the fourth moment expand the fourth power and retain only even powers of the last fair polarity. Also $\mathbb E_S \cosh(t Z_i)\le\exp(t^2 M^2/2)$ for every fixed $t$ by the same conditioning and $|\psi(z)|\le |z|$. The bound holds for $W_i$ as well. The upper bound follows from the unit Lipschitz constant of tanh, the fourth moment and Cauchy–Schwarz with $L$.

For the lower bound,
$$
 1-\psi'(t)=
 \frac{(1-\rho)(1+\rho\tanh^2 t)}{1-\rho^2\tanh^2 t}
 \le (2K/n)\cosh^2 t .
$$
Let $B_i=\max(|Z_i|,|W_i|)$. Hence $1-A_i^2\le (C/n)e^{2B_i}$. The exponential moments just proved and the fourth moment bound imply
$$
 \mathbb E_S[(D_i^*)^2 e^{2B_i}\mathbf1_{B_i>T}]\le C e^{-T}V_i .
$$
Indeed on this event use $e^{2B_i}\le e^{-T}e^{3B_i}$ and apply Cauchy–Schwarz. After integrating over coordinates, $\mathbb E V_i\le v=\|f-g\|_2^2$ and $\mathbb E\delta_i^2=v/n$. Choose $T$ fixed large enough that the tail in the decrement costs at most $v/(2n)$. The reference second moments $a_i=\mathbb E|D_i^*|^2$ thus satisfy
$$
 a_{i+1}\ge (1-C_T/n)a_i+v/(2n).
$$
For $n\ge2C_T$ geometric summation gives $a_n\ge c v$. For smaller $n$ keep the last innovation alone, $a_n\ge v/n$. Finally choose a possibly larger fixed truncation threshold to retain at least half this lower bound on the event of bounded terminal log odds. On this interval tanh has derivative bounded below. The positive lower bound on $L$ transfers the result to the true distribution.

This argument also works for an arbitrary fixed bounded score on a different independent input distribution. A mismatch of the transition rates needs a separate analysis.

## Proof of the spectral formula

In training, the first prediction gives the lower bound on excess, a fixed fraction of $\|m^F_z-m^G_z\|_2^2$. For the upper bound use the unit Lipschitz memory in log odds, the fixed length and bounded derivative of atanh on the training range. At test $\sqrt n\,\operatorname{atanh}(m_{-q})$ is uniformly bounded because $2^{-q}\sqrt n=4$ and the lift moves each log input by $-q$ to within one. The filter comparison gives
$$
 R_n\asymp n\|m^F_{-q}-m^G_{-q}\|_2^2.
$$

Let $T_z^F(a)=F^{-1}(F(a)+z)$. Substitution yields the identity
$$
 F(T_z^G(a))-F(T_z^F(a))=P(G(a)+z)-P(G(a)).
$$
Since $F$ is bi-Lipschitz and both $T_z$ lie within one of $a+z$, the absolute response difference is comparable to $2^z u$ times the absolute difference on the right. Under $u=2^a$ the resulting squared integral is proportional up to constants to
$$
 4^z\int_{-\infty}^0 2^{3a}|P(G(a)+z)-P(G(a))|^2\,da .
$$
On $[-1,0]$ the density is bounded above and below. All preceding intervals give geometric copies. Change variables by $G$ on the final interval and use periodicity and the two slope bounds. Parseval's identity gives
$$
 \|m^F_z-m^G_z\|_2^2\asymp
 4^z\sum_{j\ge1}|P_j|^2\sin^2(\pi jz).
$$
Averaging in training and using $n4^{-q}=16$ at test prove (1).

## Exact population transfer criterion

For fixed $q$ a linear bound $R_n\le C E_\nu$ holds for every pair if and only if
$$
 M_\nu(q)=\sup_{j\ge1}\frac{H_j(q)}{D_j(\nu)}<\infty , \tag{2}
$$
interpreting $0/0$ as zero and positive over zero as infinite. Its best constant is comparable to $M_\nu(q)$. Sufficiency is immediate from (1). For necessity take $G$ the identity and $F(a)=a+c_j\sin(2\pi j a)$ where $c_j>0$ is small enough for admissibility. This argument works for arbitrarily strong fixed smoothness requirements that allow small smooth perturbations.

### What a finite set can certify

Suppose the law has positive masses at precisely $z_1,\ldots,z_m$. The condition in (2) is equivalent to
$$
 \boxed{\displaystyle q\in\mathbb Z+z_1\mathbb Z+\cdots+z_m\mathbb Z.} \tag{3}
$$
For a representation $q=k+\sum_i l_i z_i$ use $|\sin\pi j q|\le\sum_i |l_i||\sin\pi j z_i|$ by addition and then Cauchy–Schwarz. The implied upper bound on (2) is $\sum_i l_i^2/(4^{z_i}\nu\{z_i\})$.

For the reverse implication suppose (2) holds so
$$
 \cos(2\pi j q)\ge 1-C\sum_i(1-\cos(2\pi j z_i)).
$$
Average over positive integers $j$ with weight
$$
 W_N(j)=\prod_{i=1}^m\left(\frac{1+\cos(2\pi j z_i)}{2}\right)^N .
$$
For fixed $N$ the limiting Cesàro mean of each such trigonometric polynomial is the sum of coefficients with integer frequencies, by the geometric sum formula. If (3) fails, the weighted cosine on the left has mean zero. The mean weight is at least $(2N+1)^{-m}$ since all coefficients are nonnegative and each constant term is $\binom{2N}{N}/4^N\ge1/(2N+1)$. The weighted average of each discrepancy on the right, normalized by the mean weight, tends to zero as $N$ grows. Indeed below any fixed threshold $\delta$ the discrepancy is at most $\delta$, and above it the weight is at most $(1-\delta/2)^N$. This contradicts the inequality.

Exact determination from $E_\nu=0$ is weaker. In that case $P$ is invariant under all translations generated by the support and hence their closure, by continuity. Conversely for a finite subgroup of order $l$ a single wave at frequency $l$ is invariant on it and distinguishes every translation outside. An infinite subgroup of the circle is dense, since differences give arbitrarily short nonzero steps. In particular a single irrational training location suffices for exact determination in this family. But if $q=3/2$ it cannot give a linear error guarantee by (3).

### Uniform transfer and conditioning

As $n$ ranges over integers at least 64 the fractional parts of $q$ are dense. For any $t\in[0,1]$ round $16\cdot4^{k+t}$ to a neighboring integer and let $k$ increase. Thus the optimal uniform transfer constant is comparable to $1/\inf_j D_j(\nu)$. For finite $m$, the pigeonhole principle applied to $j(z_1,\ldots,z_m)$ modulo one, $0\le j\le H^m$, gives some $1\le j\le H^m$ with all distances to integers at most $1/H$. So $\inf_j D_j=0$. For a law with a positive absolutely continuous component, the contribution of that component to $D_j$ converges to half its $4^z$-weighted mass. One can verify this first for interval indicators by direct integration of the cosine and then by $L^1$ approximation. Its contribution at each fixed frequency is strictly positive. This proves the uniform conclusion.

The failure for finite schedules is a failure of a linear inequality. It need not imply a nonzero limiting error. To quantify this, fix an integer $s\ge1$ and also bound the derivatives of $F,G$ up to order $s$ with slack for the identity. Then for $0<\epsilon\le1$,
$$
 \boxed{\displaystyle
 \sup_{E_\nu\le\epsilon} R_n\asymp
 \sup_{j\ge1}H_j(q)\min\left(j^{-2s},\frac{\epsilon}{D_j(\nu)}\right).} \tag{4}
$$
Take $\epsilon/0=\infty$. The derivative bounds and the positive lower slope bound imply $\sum j^{2s}|P_j|^2\le C$ by the chain rule for the inverse and Parseval. Denote the right side of (4) by $B$. For each $j$, $H_j(q)\le B(j^{2s}+D_j/\epsilon)$. Summing proves the upper bound. A single sine perturbation of the identity of amplitude a small constant times $\min(j^{-s},\sqrt{\epsilon/D_j})$ gives the lower bound. There is no need to locate the supremum at a finite frequency.

For example, let the only interior mass be at $\alpha$ with $\operatorname{dist}(j\alpha,\mathbb Z)\ge c/j$ for all $j\ge1$. This includes $\alpha=(\sqrt5-1)/2$, as follows from the quadratic equation and the nonzero integer $l^2+lj-j^2$ at the nearest integer $l$ to $j\alpha$. Then $D_j\ge c'/j^2$, so (4) is at most $C\epsilon^{s/(s+1)}$. With $H$ of order $\epsilon^{-1/(2s+2)}$, a pigeonhole approximation gives $1\le j\le H$ with $D_j\le C/H^2$. Choose a test length for which $H_j(q)\ge1/2$ by density. This gives the matching lower bound on worst-case query error.

## Context and scope

Conjugacy to a rotation is built into this family. [Fayad and Khanin, Annals of Mathematics 2009](https://annals.math.princeton.edu/2009/170-2/p16) study the different question of when commuting circle diffeomorphisms admit simultaneous smooth linearization. Small Fourier denominators controlled by irrational approximation also appear in [Johnstone et al., periodic wavelet deconvolution](https://academic.oup.com/jrsssb/article/66/3/547/7098441). See also the [system aliasing references](time_related.md). Here the relative coordinate change yields the nonlinear increment in (1), the object measured is terminal filtering excess, and the problem in (2)–(4) is deterministic stability of transfer given a population loss. A statistical guarantee from finitely many training labels requires an additional estimation argument. In particular, the constants need not be favorable in a particular neural implementation.
