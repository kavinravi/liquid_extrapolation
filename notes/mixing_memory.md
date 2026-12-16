# When to trust the simulated trajectory

15 December 2026. Proof draft for the [random shear prediction problem](mixing.md). This shows how an observation-dependent stopping rule recovers the entire transition in risk, including under finite precision. The model can predict zero on some questions. All such answers are scored.

## A forecast with a confidence test

Use the [learned phases](mixing_design.md). Simulate the two angles. If working memory is limited to $B$ bits, reserve $C_0\log m$ bits for a small derivative calculation below. Divide the remaining bits equally between the two angles, rounding to the nearest periodic grid point on input and after each command. With unlimited precision keep the exact simulated angles. Write
$$
 b=\min\{L\log s+\tfrac12\log N,\ B\log(2)/2\}
$$
with $B=+\infty$ in the latter case. When $(b-\lambda m)/\sqrt m\to-\infty$, use the zero predictor. In the remaining cases of the theorem $b$ grows at least linearly for large $m$, so there are enough bits for the derivative calculation. The error from rounding at any one step is at most $m^{C_1}e^{-b}$ for some fixed $C_1$. The phase error also satisfies this bound with probability tending to one after increasing $C_1$ if necessary.

Form each derivative $M_t$ of the **smooth** command at the predicted pre-step angles and estimated phases, before rounding the result. Put $P_{i:j}=M_j\cdots M_{i+1}$ with empty product the identity. Compute an approximation $\widehat H$ of $\log\|P_{0:m}\|_F$ as specified below. At test time return
$$
 \begin{cases}
 \sqrt2\cos(\widehat x_{m,I}+\gamma),&\widehat H<b-m^{1/4},\\
 0,&\text{otherwise}.
 \end{cases}
$$
Only the two angles and a normalized $2\times2$ derivative with a log scale persist between tokens. No true state or prediction error is used to choose the answer.

## A bound for all error injections on the same path

Conditional on training and on the past, including the rounded positions, the next $M_t$ has the same shear law as in the [growth proof](mixing_spectrum.md#1-continuous-derivative-products). This is the reason for the circularly symmetric control distribution. Take a uniform unit vector $v_0$ independent of everything else, used only in this proof. Let
$$
 S_t=\log\|P_{0:t}v_0\|,\qquad v_t=P_{0:t}v_0\,e^{-S_t}.
$$
For some $C<\infty$, with probability tending to one,
$$
 \|P_{i:j}\|\le m^C e^{S_j-S_i}\quad(0\le i\le j\le m),\qquad
 \min_i S_i\ge-C\log m,\qquad
 \max_i S_i\le S_m+C\log m.                                        \tag{1}
$$

Here is an explicit argument for the possible loss when following one direction. The law of $v_i$ on the projective circle gives at most $C' r^\alpha$ to every arc of length $0<r<1$, uniformly in $i$, for some $\alpha>0$. At each step there is probability at least $1/2$ of holding a largest coordinate of the incoming direction. On that choice the outgoing slope in that coordinate chart is a number in $[-1,1]$ plus an independent variable of bounded density supported in $[-A,A]$. It has bounded angular density, uniformly in the start. Further unconditioned transitions can increase a density by at most $s^2$ per step, since each determinant-one matrix has inverse projective derivative at most $s^2$. Look back $h$ steps. Sum over possible times of this smoothing event, dropping any restriction on the later choices. If $i<h$ just propagate the initial uniform density. The probability of the arc is bounded by $2^{-h}+C' r s^{2h}$ in either case. Taking $h$ near $\log(1/r)/(4\log s)$ suffices.

For each $i,j$, condition on the future product $P_{i:j}$, independent of $v_i$. A projection of $v_i$ on its largest right singular direction smaller in magnitude than $m^{-C}$ requires an arc of size $O(m^{-C})$ around the perpendicular. Take $C$ large and sum the probabilities over all segments. This proves the first inequality of (1). For the remaining two, bounded increments and a uniform positive conditional mean imply $\mathbb E_{t-1} \exp(-a(S_t-S_{t-1}))\le\rho<1$ for some small $a>0$. Apply Markov's inequality to every prefix and suffix and sum the resulting geometric bounds. In particular
$$
 S_m\le\log\|P_{0:m}\|_F\le S_m+C\log m+\tfrac12\log2 .
$$

## Storing the derivative in logarithmically many bits

With exact arithmetic the product itself suffices. In bounded memory, represent a matrix by a normalized array and a log scale. At each step multiply the stored array by the derivative, divide by its Frobenius norm and add the logarithm of that norm to the log scale. Round all five numbers to a grid of mesh $m^{-K}$, including at initialization. Array entries stay in $[-2,2]$ and the log scale in $[-C'm,C'm]$ for a fixed $C'$ because $M_t$ and its inverse have norm at most $s$. Take $K$ fixed and large. These grids need only $O(\log m)$ bits. Use the stored log scale for $\widehat H$.

To check accuracy, conceptually reconstruct the stored product $\widetilde P_j$ by multiplying the array by the exponential of its log scale. Relative to the exact update of the previous stored product, the additive matrix error at step $i$ has Frobenius norm at most $C' m^{-K}\|\widetilde P_{i-1}\|_F$. The initial absolute error is $O(m^{-K})$. Expand the difference from $P_{0:j}$ as the sum of these errors multiplied by the subsequent products. With
$$
 U=\max_{0\le j\le m}e^{-S_j}\|\widetilde P_j-P_{0:j}\|_F
$$
the first inequality of (1), the bound on one-step increments and $\|P_{0:j}\|_F\le\sqrt2\,m^C e^{S_j}$ give
$$
 U\le C''m^{C+1-K}(1+m^C+U).
$$
Choose $K>2C+3$. Then $U=o(1)$, and $\widehat H$ differs from $\log\|P_{0:m}\|_F$ by $o(1)$ on (1). This reasoning never bounds a long product by multiplying the worst-case one-step norms. Such an estimate would demand many more bits.

## Tracking the actual error

Use compatible lifts of the trajectories, adding the nearest rounding displacement at each step. Write $d_t=x_t-\widehat x_t$ in these lifts. The exact update can be expanded around the predicted state using the estimated phases. The difference from replacing the true phases is at most $C_A\|\theta-\widehat\theta\|$ at any position, and all second derivatives are bounded. Hence
$$
 d_t=M_t d_{t-1}+r_t,\qquad
 \|r_t\|\le C_A(\|d_{t-1}\|^2+m^{C_1}e^{-b}).
$$
The start error is at most $m^{C_1}e^{-b}$. On (1), expand the recursion, multiply by $e^{-S_j}$ and use the bounds on the minimum and maximum along the path. For $a_j=e^{-S_j}\|d_j\|$ and some fixed power $D$ this gives
$$
 a_j\le m^D\left(e^{-b}+e^{S_m}\max_{0\le i<j}a_i^2\right).
$$
For example, an injected quadratic error at $i+1$ carries the factor $e^{2S_i-S_{i+1}}\le s e^{S_i}$ in addition to the common polynomial. On acceptance $S_m\le b-m^{1/4}+o(1)$. Induction now gives $a_j\le 2m^D e^{-b}$ at every time for large $m$, since $4m^{2D}e^{S_m-b}\to0$. The final angle error on acceptance is $o(1)$, apart from an event of probability tending uniformly to zero.

On rejection, averaging over the independent terminal $\gamma$ costs exactly one. The moments of the loss on all other events are controlled by its pointwise bound of eight. The derivative estimate differs from $S_m$ by $O(\log m)$ with probability tending to one. The [Gaussian limit](mixing_spectrum.md#3-the-two-gaussian-limits) therefore gives rejection probability tending to $1-\Phi(a)$, which proves both nonlinear upper bounds.

## A second obstruction for smooth predictors

Suppose the output as a function of the initial angles is periodic with weak gradient of $L^2$ norm at most $D$ for every test word. The same argument works with this bound in root mean square over the test words and training history. For radius $R$, its high-frequency tail has $L^2$ norm at most $D/R$ by Parseval. By the reverse triangle inequality in joint $L^2$, its risk is at least
$$
 \left(\sqrt{\Pr(\|K_m\|>R)}-D/R\right)_+^2 .
$$
Choosing $R=(1+D)e^{m^{1/4}}$ rules out a fixed advantage for $\log(1+D)\le(\lambda-\epsilon)m$. This applies for example to a sequence of fixed-depth models whose periodic input dependence has only polynomially growing Lipschitz bounds. It requires a bound on the actual sensitivity to the starting point. A head with arbitrary oscillation or a growing number of nonlinear steps needs a separate analysis.
