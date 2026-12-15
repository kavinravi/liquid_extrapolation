# Switching the sensor polarity when the zero point is unknown

15 December 2026 UTC. A fixed error in a [learned measurement](feature.md) can grow into a large error in a long weak-signal sequence. Is independent noise calibration essential? In one simple model, the answer depends strongly on **when the sign of the sensing gain can be changed**. Here the optimal rate can be characterized over all fixed binary schedules, even allowing arbitrary prediction algorithms.

## Experiment and claim

Use a stationary sign process with adjacent correlation $a=e^{-\kappa/n}$, $\kappa>0$, as in the [Gaussian experiment](evidence.md). Choose a deterministic schedule $w_i\in\{-1,1\}$ known to the decoder. Observe
$$
 X_i=\mu+w_i g\,\theta_i/\sqrt n + Z_i,\qquad
 C_j=\mu+Z'_j,\quad 1\le i\le n,\quad 1\le j\le N .
$$
Here $g>0$, noises are independent standard Gaussians independent of the signs, and the real offset $\mu$ is unknown. The $N\ge0$ calibration observations contain no signal. Gain reversal happens **before the offset is added**. Changing signs in a file after collecting it cannot create this design. Fix $g,\kappa$ and let $\lambda=n/(n+N)$.

Let $F_\mu$ denote the conditional mean of the last sign when $\mu$ is known. Let $\mathcal R(w)$ be the infimum over all estimators not given $\mu$ of $\sup_\mu\mathbb E_\mu(\widehat F-F_\mu)^2$. This is the excess squared sign loss due to the unknown offset. Uniformly in $N$, for sufficiently large $n$,
$$
 \begin{array}{ll}
 \mathcal R(+,+,+,+,\ldots) &\asymp\lambda,\\
 \mathbb E_w\mathcal R(w)\quad\text{for independent fair signs} &\asymp\lambda/n,\\
 \mathcal R(+,-,+,-,\ldots)\quad (2\mid n)&\asymp\lambda/n^2,\\
 \mathcal R(+,-,-,+,\ldots)\quad (4\mid n)&\asymp\lambda/n^4,\\
 \displaystyle\inf_{w\in\{-1,1\}^n}\mathcal R(w)\quad(4\mid n)&\asymp\lambda/n^4 .
 \end{array} \tag{1}
$$
The fourth line repeats the indicated four signs. The last lower bound applies to all deterministic schedules at every sufficiently large $n$. The same simple estimator attains each upper bound. Subtract the grand mean of all $n+N$ observations from the first $n$, multiply by the prescribed signs and run the scalar feedback filter as if the offset were known.

The four-step ABBA order is long established in measurement design. See [Swanson and Schlamminger on drift removal](https://arxiv.org/abs/1009.1894) and the [NIST Gage Block Handbook](https://nvlpubs.nist.gov/nistpubs/Legacy/MONO/nistmonograph180.pdf). Here the objective is the final posterior of an evolving hidden state when each additional measurement is weaker. There is only a constant nuisance, and the lower bound permits any nonlinear decoder. These distinctions matter before making comparisons with earlier work.

## One lost direction

Let $Y=(w_i(X_i-\mu), C_j-\mu)$ denote the clean vector. Define the unit direction $v=(w_1,\ldots,w_n,1,\ldots,1)/\sqrt{n+N}$ and $P=I-vv^\top$. From the raw observations we can recover $PY$. Conversely the remaining scalar is $\langle v,Y\rangle+\sqrt{n+N}\mu$. It follows that
$$
 \mathcal R(w)=\mathbb E\operatorname{Var}(F(Y)\mid PY),\qquad
 F(Y)=\mathbb E(\theta_n\mid Y).
$$
The upper bound is the conditional expectation based on the projection. For the lower bound give $\mu$ an independent centered Gaussian prior of variance $T^2$. Rescale the scalar observation by $\sqrt{n+N}T$. Its joint law with $Y$ converges in total variation to that of an independent standard Gaussian and $Y$ as $T\to\infty$, since the conditional mean shift tends to zero for every $Y$ and the conditional variance is one. Squared loss against $F$ can be bounded by four by clipping to $[-1,1]$, so the optimal prior risk converges to the projected risk. This proves the equality.

Use independent standard Gaussian reference measure $Q$ on the entire clean vector and let $L$ be the true density. Sign symmetry gives $L\ge e^{-g^2/2}$, and Gaussian shift moments give bounded $\|L\|_p$ for all fixed finite $p$, uniformly in dimension. Write $b=g/\sqrt n$ and set
$$
 K_i=L^2\operatorname{Cov}(\theta_i,\theta_n\mid Y),\qquad
 H_w=\sum_i w_i K_i .
$$
Differentiating the posterior with respect to the lost coordinate gives
$$
 L^2 \partial_v F=\sqrt{\lambda}\,g H_w/n.
$$

Let $\Pi_2$ denote orthogonal projection under $Q$ onto polynomials of total degree at most two, including constants. There exist positive fixed constants such that
$$
 c\,\lambda n^{-2}\|\Pi_2 H_w\|_2^2
 \ \le\ \mathcal R(w)\
 \le\ \mathbb E(F(PY)-F(Y))^2
 \ \le\ C\,\lambda n^{-2}\|H_w\|_2^2 . \tag{2}
$$
All norms here are under $Q$.

**Upper bound.** Condition on all signs and $PY$. The omitted coordinate $t$ has unit variance Gaussian density $\rho_\nu$ with $|\nu|\le g$. For fixed remaining coordinates let $f(t)=F(PY+tv)$. Use
$$
 (f(t)-f(0))^2\le |t|\int_{\min(t,0)}^{\max(t,0)} |f'(s)|^2\,ds.
$$
For $s\ge0$, $\int_s^\infty t\rho_\nu(t)\,dt=\rho_\nu(s)+\nu\int_s^\infty\rho_\nu(t)\,dt\le C_g\rho_\nu(s)$. The bound follows from the Gaussian tail ratio on $s-\nu\ge-g$. Reflect for $s<0$. Integrating gives a constant times the true expectation of $(\partial_v F)^2$. Substitute the derivative formula and the uniform lower bound on $L$.

**Lower bound.** For a bounded estimate $G(PY)$ and a polynomial $p$ of degree at most two with $\|p\|_2=1$, integrate by parts in the missing coordinate,
$$
 \sqrt\lambda\,g\,\mathbb E_Q[p H_w]/n
 =\mathbb E_Q (F-G)\left[(v^\top Y)p L^2-\partial_v(p L^2)\right].
$$
The measurable estimate is constant along each integration line. The squared second factor divided by $L$ has bounded expectation since $|\partial_v L|\le g L$, $L$ has bounded fixed moments and fixed-degree Gaussian polynomials have dimension-independent moment comparisons. For degree two these follow directly by diagonalizing the quadratic form and expanding fourth and eighth moments of independent centered terms. Also $\|\partial_v p\|_2\le \sqrt2$ by the normalized Hermite basis. Cauchy–Schwarz and optimization over $p$ give (2).

## Cancellation in the posterior sensitivity

Let $\alpha_i$ be the unnormalized forward row of the clean sign problem, with $\alpha_0=(1/2,1/2)$. Use sign order $-,+$ and transition $P_a$ with change probability $p=(1-a)/2$ before each emission. Multiplying the initial fair row by this transition leaves it unchanged. The emission factors are $\exp(\pm bY_i-b^2/2)$. Put $d=ae^{-b^2}$. By the same [posterior determinant identity](feature.md#proof-of-the-risk-bound),
$$
 K_i=4d^{n-i}\alpha_{i,-}\alpha_{i,+}.
$$
In particular $K_i$ depends only on observations before $i$ because the two emission factors at $i$ cancel up to their common normalization. Its fixed finite moments are bounded. Its value is at least $e^{-g^2} a^{n-i}$ by the sign symmetry argument for the two prefix masses. Defining $K_0=d^n$ gives
$$
 K_i-K_{i-1}=4 d^{n-i}e^{-b^2}\left[
 (1-a)\alpha_{i-1,-}\alpha_{i-1,+}
 +p(1-p)(\alpha_{i-1,+}-\alpha_{i-1,-})^2\right]. \tag{3}
$$
This follows by multiplying the two predicted endpoint masses. The first term gives a uniform lower bound $c/n$ on this nonnegative increment.

For constant polarity $\mathbb E_Q H_w\gtrsim n$ and $\|H_w\|_2\lesssim n$. For independent fair polarities the expectation over schedules of $(\mathbb E_Q H_w)^2$ and that of $\|H_w\|_2^2$ both have order $n$, by orthogonality. For alternating polarity and even length the magnitude is a sum of half the positive increments. It has expectation bounded below and second norm bounded above by constants. This proves the first three lines of (1).

For the four-step order let $\Delta_i=K_i-K_{i-1}$. The contribution of a group starting at $i-1$ is $\Delta_{i+2}-\Delta_i$, for $i=2,6,\ldots,n-2$. Each difference has second norm $O(n^{-3/2})$, and its conditional expectation given observations through $i-1$ has second norm $O(n^{-2})$. To check these claims, factor $n^{-1}$ from (3). The remaining quadratic form has bounded coefficients varying by $O(n^{-1})$ over two steps. Each of the next two forward matrices is the identity plus $O_{L^4}(n^{-1/2})$, independent of the prefix, with expectation $P_a=I+O(n^{-1})$. Expanding the quadratic form at the previous state gives the bounds using bounded fourth moments of that state. After subtracting the conditional expectations the successive differences are orthogonal since each uses observations through $i+1$ at most. Therefore
$$
 \|H_w\|_2\le C\left(n n^{-2}+\sqrt n\, n^{-3/2}\right)=O(n^{-1}).
$$
This proves the fourth-order upper bound via (2).

## Why no deterministic polarity order can beat the fourth power

The constant component of $H_w$ can be made small by cancelling higher moments of the time index. To get a lower bound for **every** binary order, test against the orthonormal products $Y_jY_l$ with $j<l$. The key is that a specific second difference recovers the schedule from these tests.

Use the four sign pairs in order $--,-+,+-,++$. Define
$$
 A=(P_a\otimes P_a)\operatorname{diag}_{s,t}e^{b^2 st},
 \qquad
 B=A\,\operatorname{diag}_{s,t}\big[b(s+t)\big],
 \qquad \eta=a e^{b^2}.
$$
These are the expected tensor transition and its first moment against the current Gaussian observation, by exponential tilting. Put $\pi=\alpha_0\otimes\alpha_0$. The row $\pi A^j$ has equal outer entries, say $r_j$. They are bounded above and below by positive constants for $0\le j\le n$. For instance the path staying at $++$ contributes at least $(1-p)^{2n}/4$.

The row $u=(-1,0,0,1)$ satisfies $uA=\eta u$. Writing $e=(1,0,0,1)$, we have $\pi A^{j-1} B=2b r_j u$ and $uB=2b\eta e$. Thus for $j<l<i$, direct multiplication gives
$$
 \begin{aligned}
 \mathbb E_Q[Y_jY_l K_i]
 &=4d^{n-i}[\pi A^{j-1} B A^{l-j-1} B A^{i-l}]_{-,+}\\
 &=16 b^2 r_j \eta^{l-j} d^{n-i} c_{i-l},
 \qquad c_t=[e A^t]_{-,+}.
 \end{aligned}
$$
It is zero for $l\ge i$. The powers of $d$ and $\eta$ over these ranges are bounded above and below by fixed positive constants.

Right multiplication by $A$ preserves rows of the form $(x,y,y,x)$. Let $T$ and $D$ be the trace and determinant of this two-dimensional restriction. Both are uniformly bounded. The sequence satisfies $c_0=0$, $c_1=2p(1-p)e^{-b^2}\asymp 1/n$ and $c_{j+2}=T c_{j+1}-D c_j$ by Cayley–Hamilton. Define
$$
 U_l=\sum_{i>l}w_i d^{n-i} c_{i-l}.
$$
With $U_n=U_{n+1}=0$ we obtain the exact inverse
$$
 U_l-T U_{l+1}+D U_{l+2}=c_1 w_{l+1} d^{n-l-1}\qquad (1\le l<n).
$$
Squaring and summing from $\lceil n/2\rceil$ through $n-1$ yields $\sum_{l\ge\lceil n/2\rceil} U_l^2\ge c/n$ since every $|w_i|=1$. Finally Bessel's inequality gives
$$
 \|\Pi_2 H_w\|_2^2
 \ \ge\ \sum_{j<l}\big(16 b^2 r_j\eta^{l-j} U_l\big)^2
 \ \ge\ c\, b^4 n\sum_{l\ge\lceil n/2\rceil} U_l^2
 \ \ge\ c'/n^2.
$$
Together with (2) this gives the desired $\lambda/n^4$ lower bound.

The argument needs positive switching. With $\kappa=0$ a balanced schedule preserves the sufficient sum exactly and $c_1=0$. It also assumes known polarity gains, independent white Gaussian noise and one common additive offset. Adapting a schedule to earlier measurements or changing the gain magnitudes are different design classes. The simple attaining estimator uses the full record for centering before the final filter. The claim concerns terminal prediction.
