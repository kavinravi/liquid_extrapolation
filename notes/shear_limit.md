# How far can short calibration records extrapolate?

15 December 2026 UTC. In the [bounded rotation model](shears.md), random test words create independent forecasts. We can also ask how accurately their shared **unknown dynamics** can be learned. For a two-parameter family, the limiting average prediction error is explicit. Training on chosen words of length at most $L$ can give vanishing error on typical test words of length $1.2 L$. With a polynomial number of noisy scalar labels, ordinary fair random words of those same training lengths lose every advantage over guessing zero at any fixed length ratio above one. The advantage comes from a more informative training sequence. It survives allowing arbitrary estimators on the random records.

These are asymptotic statements for this particular controlled flow. They assume exact state evolution, a known functional family with unknown phases, reset experiments, known command words, and a test prefix independent of training. The proof uses a published limit theorem for the Stern sequence. The last section specifies which parts come from earlier work.

## Plant, training and risk

Take the same six real coordinates and two elementary operations as before. The transfer is unchanged. In the return of letter zero replace $y=v$ in the generator by $e^{i\eta_2}v$. In letter one replace $y=z$ by $e^{i\eta_1}z$. The conjugated entry uses the conjugate of this replacement. These are still quadratic vector fields, with the same invariant sphere and durations. The fixed pair $\eta\in(\mathbb R/2\pi\mathbb Z)^2$ is unknown across a whole experiment. The initial rotations $\theta,\psi$ are commanded, never observed as states.

For a column of angles $x=(\theta,\psi)^\top$, a letter acts on its incoming pair by $x\mapsto A_j(x+\eta)-\eta$ modulo $2\pi$. The terms telescope. For word $a$ the terminal real observation is
$$
 f_{a,\eta}(x)=\cos(k_a x+q_a\eta),\qquad
 k_a=(1,1)A_{a_m}\cdots A_{a_1},\quad q_a=k_a-(1,1).
$$
In particular both offsets are identifiable using one-letter experiments. The unknowns occur in every return, and their effect increases with the word.

One training observation is a reset, a choice of $x$ and binary word of at most $L$ letters, and one scalar terminal value plus fresh $N(0,\sigma^2)$ error. Use $N$ such observations, possibly adaptive and randomized. The unknown offsets are common to them all. Measure mean squared error on a **new noiseless** terminal value with uniform independent angles and a fair word of length $m$. Take the infimum over training strategies and predictors of the worst risk over $\eta$. Predicting zero gives $1/2$ for every $\eta$. The budget counts scalar labels. At length at most $L$ the total number of commands is at most $(2+2L)N$.

## The limit

Use natural logarithms, $\varphi=(1+\sqrt5)/2$, $\alpha\simeq .396212$ and $\tau\simeq .148905$ from the [Stern sequence theorem](https://doi.org/10.4171/CMH/460). Write $\Phi$ for the standard normal CDF. For $m\to\infty$, $L\ge1$, fixed $\sigma>0$, assume
$$
 \frac{N}{L\log(L+2)}\to\infty,\qquad
 \frac{L\log\varphi+\log(\sqrt N/\sigma)-\alpha m}{\tau\sqrt m}\to c
$$
including infinite limits. Then
$$
 \boxed{\displaystyle R^*_{m,L,N}\ \longrightarrow\ \tfrac12[1-\Phi(c)].}
$$
The lower bound holds without the first growth assumption. Three consequences are worth separating.

1. At fixed training length, achieving a fixed gain over zero requires exponentially many observations. The transition occurs at $\log N=2\alpha m+O(\sqrt m)$.
2. With polynomially many observations satisfying the assumption, the critical training length is about **.82336 of test length**. Just above this ratio, error tends to zero. Just below, it tends to $1/2$. At exactly the ratio up to $o(\sqrt m)$ the risk tends to $1/4$.
3. This gain requires training on selected words. If the training words are fair random letters without selective rejection, even a polynomial number of runs of length at most $(1-\epsilon)m$ has limiting worst-case risk $1/2$ for any fixed $\epsilon>0$. Training angles can still be chosen by the estimator.

### Optional constraints

For a fixed training transcript let the predicted functions of the prefix, indexed by the test word, lie in an arbitrary common space of at most $r_m$ real functions. Write $\rho=\lim\min(1,r_m/2^m)$. We may also bound their two coordinate Lipschitz constants by $D_m$ and write $c_D=\lim(\log D_m-\alpha m)/(\tau\sqrt m)$. Independently, the two test angles can each be restricted to a uniform read with $b_m$ bits formed before the word arrives. Write $c_b=\lim(b_m\log 2-\alpha m)/(\tau\sqrt m)$. When imposing both conditions on input and sensitivity, the Lipschitz bound applies to the decoder on the angle grid with its physical spacing. Use infinite limits or $\rho=1$ for omitted constraints. With those conventions the limiting risk becomes
$$
 \boxed{\displaystyle \tfrac12\left[1-\min\{\rho,\Phi(c),\Phi(c_b),\Phi(c_D)\}\right].}
$$
For the angle constraint, this is for the stated uniform quantizer. A general memory lower bound and a different sharp worst-case statement are given below. The rank constraint counts the dimension of a space at the cut. Attainment is allowed to use any such space, including one chosen by a computationally expensive algorithm.

## Proof

### Typical and maximal frequencies

By the elementary inverse in the [construction](shears.md), the $2^m$ frequency rows are distinct and positive. They are the pairs of the Calkin–Wilf tree at depth $m$, in reversed command order. The two coordinates grow by replacing one with their sum. The larger divided by the smaller is at most $m+1$ by induction. [Bettin, Drappeau and Spiegelhofer, Theorem 1.1](https://arxiv.org/pdf/1704.05253) give a central limit theorem for the logarithm of the denominator along a fair walk from the root. Thus
$$
 \frac{\log\|k_a\|-\alpha m}{\tau\sqrt m}
 \Rightarrow N(0,1).
$$
The difference in logarithms between denominator and norm is at most $\log(\sqrt 2(m+1))$. The same limit holds for $\|q_a\|$ since subtracting one from each coordinate changes the norm by a bounded factor for $m\ge1$. Euclidean norms are used unless indicated otherwise.

Let $F_0=0,F_1=1$ be Fibonacci numbers. The largest sorted pair at depth $j$ is $(F_{j+2},F_{j+1})$, with either orientation available. Indeed the largest possible new first entry is the sum, and the smaller can be at most the previous larger. Alternating which entry is replaced attains both bounds simultaneously. Set
$$
 B_L^2=(F_{L+2}-1)^2+(F_{L+1}-1)^2.
$$
This is exactly the largest squared offset frequency through length $L$, and $\log B_L=L\log\varphi+O(1)$.

### Information in any transcript

Give $\eta$ the uniform prior on the two-torus and write $Y$ for the transcript, including any independent random seed. For test frequency $q=q_a$ let $\mu(Y)=\mathbb E[e^{iq\eta}\mid Y]$. Integration over the independent uniform prefix gives optimal Bayes error $\frac12(1-\mathbb E|\mu|^2)$ for this word.

Let $v=q^\top/\|q\|$ and let $S$ be the directional derivative along $v$ of the log likelihood. When differentiating at fixed transcript the chosen queries are fixed functions of past observations. The score is a sum of martingale differences. Each conditional second moment is bounded by $B_L^2/\sigma^2$, since the derivative of any noiseless observation in this direction is bounded by $B_L$. Consequently $\mathbb E S^2\le I=N B_L^2/\sigma^2$. This reasoning applies to randomized designs by conditioning on their independent randomness. Gaussian noise and bounded derivatives for each finite experiment justify differentiation under the integral.

On the torus the prior is constant and boundary terms cancel. Integrate by parts with $Y$ fixed to obtain $\mathbb E[S\mid Y]=0$ and
$$
 \mathbb E[(e^{iq\eta}-\mu)S\mid Y]=-i\|q\|\mu .
$$
By Cauchy–Schwarz, with $J(Y)=\mathbb E[S^2\mid Y]$,
$$
 |\mu|^2\le \frac{J(Y)}{J(Y)+\|q\|^2},\qquad
 R^*_{m,L,N}\ge \frac12\,\mathbb E_a\frac{\|q_a\|^2}{\|q_a\|^2+N B_L^2/\sigma^2}.
$$
The second inequality uses concavity in $J$, then the uniform-prior lower bound on worst-case risk. This is a finite bound valid against any strategy. Above the frequency threshold $B_L\sqrt N/\sigma$ by a factor tending to infinity the loss approaches $1/2$. Excluding a band of width $o(\sqrt m)$ but diverging in log frequency, the central limit theorem gives the claimed lower limit.

### An explicit training design

At every length $j=1,\dots,L$ use the two words attaining the Fibonacci pairs, in both orientations. Let $Q_j$ be the symmetric matrix of their two offset rows, with diagonal $F_{j+2}-1$ and off diagonal $F_{j+1}-1$. Then $Q_1=I$, $Q_0=0$ and
$$
 Q_{j+2}=Q_{j+1}+Q_j+\mathbf1\mathbf1^\top .
$$
Its least singular value is $F_j$. To observe a row angle $t=q\eta$ through $\cos t$ set both prefix angles to zero. To observe $\sin t$ put one prefix angle at $\pi/2$ or $3\pi/2$ to achieve $k x=-\pi/2$ modulo $2\pi$. This is always possible since $k$ is primitive and hence has an odd entry. **Only a fixed set of three preparation angles is required.**

Average repeated measurements of both coordinates of each phase vector $(\cos t,\sin t)$ and use the argument of the result. A wrapped error $e$ satisfies $\mathbb E e^2=O(\sigma^2/r)$ at $r$ repeats per coordinate. Indeed on a ball of radius $1/2$ around the true unit vector the argument has bounded derivative, and the complement has exponential probability. A fixed angular tolerance $\pi/8$ fails with probability at most $C\exp(-c_0r/\sigma^2)$ independently of $t$.

Spend at most half the budget evenly over all levels, and use the remaining observations on level $L$. For example take $\lfloor N/(8L)\rfloor$ repetitions per coordinate of each row at every level plus $\lfloor N/8\rfloor$ extra at the final level. With probability tending to one all $2L$ estimated angles have wrapped error below $\pi/8$. Use the first pair as representatives of the offsets, choosing the true representatives consistently within $\pi/8$ of those measurements. Put $t_0=0$. At level $j\ge2$ lift each measured angle by a multiple of $2\pi$ to be closest to
$$
 \hat t_{j-1}+\hat t_{j-2}+\mathbf1\mathbf1^\top\hat t_1 .
$$
Induction shows that the correct lift is selected. The difference between this predictor and the correctly lifted measurement is at most $5\pi/8<\pi$. Each new error is therefore its own measurement error with no accumulation. On that event the estimate $\hat\eta=Q_L^{-1}\hat t_L$ has squared error in expectation on the event bounded by $C\sigma^2/(N F_L^2)$. All bounds are uniform in the offsets.

For a test word, output the fitted cosine when $\|q_a\|\le F_L\sqrt N/\sigma$, and zero otherwise. Below this threshold by a diverging factor, the squared error vanishes by the Lipschitz bound for cosine and the offset estimate. Failure of a lift contributes at most four times its probability. Replacing $B_L$ by $F_L$ changes log threshold by $O(1)$. The same vanishing relative band and central limit theorem prove the upper bound, including infinite limits.

### A random word budget

Changing one bit of a word of length $j$ changes $\log(k_1+k_2)$ by at most $\log(j+2)$. Just before the change the two positive entries have ratio at most $j+1$. Either choice gives a pair coordinatewise at most $j+2$ times the other, and all later matrices preserve the inequalities. Bounded differences therefore give exponentially small tails $\le 2\exp[-2t^2/(j\log^2(j+2))]$ for deviation $t$ from the expectation. The expectation divided by $j$ tends to $\alpha$ by the preceding central limit theorem and boundedness of log growth per letter. Thus among polynomially many fair words of length at most $L\le (1-\epsilon)m$, with probability tending to one the largest log frequency is at most $(\alpha-\delta)m$ for some $\delta>0$. The same follows for all prefixes of polynomially many fair streams, by a union bound. In this argument first fix a bank independent of the offsets and noises. Conditional on the bank, allow any adaptive choices of angles and even selection or repetition within that bank. Apply the finite bound with the bank's actual maximum. The loss tends to $1/2$. This statement would not cover selection from exponentially many randomly generated possibilities.

### Joint constraints

The exact subspace bound follows from orthogonality for each fixed $\eta$ and each realized transcript. For a Lipschitz budget use the [integration by parts estimate](shears.md) on each row above $D_m$ by a diverging factor. It still holds with a constant phase offset. With a uniform grid of $M=2^{b_m}$ bins per angle, use the conditional mean on each bin pair even if the true offsets are revealed. It is the cosine at the bin centers times
$$
 A(k,M)=\operatorname{sinc}(\pi k_1/M)\operatorname{sinc}(\pi k_2/M),
 \qquad\operatorname{sinc}(t)=\sin(t)/t.
$$
For $M\ge4$ the mean squared cosine over the centers is $1/2$ since at least one entry of $k$ is odd. The optimal MSE conditional on the word and known law is exactly $(1-A^2)/2$. For smaller grids the amplitude bound still suffices for the limiting result. When $\|k\|\gg M$, the amplitude tends to zero. If the decoder is Lipschitz only on the grid and $\|k\|\ll M$, extend it by linear interpolation in each coordinate, constant beyond the end centers. This keeps the coordinate Lipschitz bounds. The change in predicted value at a random prefix is $O(D_m/M)$, negligible in the regime $\|k\|\gg D_m$ and $\|k\|\ll M$. Intermediate log-frequency bands cost vanishing probability. The rank bound applies directly to the resulting piecewise constant functions used by a grid decoder. These arguments give the largest of the four lower limits.

For attainment, keep only frequencies with $\|k\|\le\min(M,D_m)$ and $\|q\|\le F_L\sqrt N/\sigma$. If more than $r_m$ words remain, retain the $r_m$ smallest by norm. Use the fitted cosine on each retained row, evaluated at the bin centers when applicable, and predict zero on every other row. The retained set has limiting fraction equal to the minimum in the statement. Its error vanishes outside the same thin transition bands, since rounding costs at most $C\|k\|/M$ in phase. The rank is at most the number of retained rows. This establishes the joint limit without assuming independence between the four obstacles.

## Two bit bounds and a cost caveat

For any message with $B$ bits about the independent uniform prefix, formed before the test word and available to the decoder in place of the angles, fix all other known information, including the true law. For each of the $2^B$ possible messages the decoder specifies a row of answers over all test words. The resulting functions of the prefix lie in the span of the $2^B$ message indicators. For a randomized encoder, condition on the randomness or use the message probability functions. Hence average MSE is at least $(1-2^{B-m})_+/2$. The uniform-grid result shows that just above $(2\alpha/\log 2)m\simeq 1.14323m$ total bits suffice at leading order when training is adequate. These leave a gap for unrestricted compression at average risk.

For a stronger worst-case requirement suppose the known-law decoder must answer **both quadratures** at every length $0,\ldots,m$, with maximum coordinate error $\epsilon\le .1$. A second quarter-turn observation suffices. A single encoded prefix must work for every requested word. Then the least total bits have the sharp form
$$
 B=2\log_2(F_m/\epsilon)+O(1)\quad (m\ge1).
$$
To see this, two prefixes sharing a code have phase difference modulo $2\pi$ bounded by $h=2\arcsin(\sqrt 2\epsilon)\le 3\epsilon$ for all words, by the chord length on the unit circle. Offset terms cancel. Subtract the empty-word phase from those of the one-letter words. The two coordinate differences have representatives each at most $2h$ in absolute value. For $(1,1)$ and both Fibonacci rows at length one their dot products with this difference are at most $6h<\pi$, so the modular constraints are real constraints of size $h$. At successive lengths, each Fibonacci row is the sum of the preceding two with the same orientation. Its dot product has magnitude at most $2h<\pi$ before imposing the new bound. Induction gives magnitude at most $h$ for both rows at length $m$. Their matrix has inverse with maximum absolute row sum $1/F_m$, so each coordinate difference is at most $h/F_m$. A code cell can cover area at most $(2h/F_m)^2$ on the torus, proving necessity by area. A uniform grid with spacing of order $\epsilon/F_{m+2}$ suffices by the maximum row bound. The coefficient on $m$ here is $2\log_2\varphi\simeq 1.38848$.

There is also a constraint on the number of *training observations*, even if their lengths are unbounded. Under the uniform prior, for $m\ge1$ let $g=2^{-m}\sum_a\mathbb E|\mu_a(Y)|^2$. This is twice the Bayes improvement over zero. Define
$$
 V(\eta,Y)=2^{-m}\sum_a \mathrm{Re}(\overline{\mu_a(Y)} e^{iq_a\eta}).
$$
It has joint mean $g$, absolute value at most one, and second moment at most $2^{-m}$ if $\eta,Y$ are sampled independently from their marginals, by orthogonality of the distinct nonzero nonnegative offset frequencies. The event $V>1/m$ therefore has probability at least $g-1/m$ jointly and at most $m^2 2^{-m}$ independently. Applying relative entropy to this binary event gives $I(\eta;Y)\ge g m\log 2-O(\log m)$. Each noisy scalar with signal in $[-1,1]$ has conditional information at most $\frac12\log(1+\sigma^{-2})$ by maximum entropy at fixed variance. Sum by the chain rule, conditioning on independent query randomness. Thus $N=\Omega(m)$ is necessary for fixed positive gain at fixed noise. The explicit design above uses a logarithmic overhead for simultaneous phase unwrapping. It does not establish optimality of that overhead.

## Sources and scope

* The frequency growth constants and normal limit come from [Bettin, Drappeau and Spiegelhofer, *Statistical distribution of the Stern sequence*, Commentarii Mathematici Helvetici 94, 2019](https://doi.org/10.4171/CMH/460). The proof here uses their theorem directly. The elementary Fibonacci maximum and inverse construction are included to pin down indexing.
* Repeated noisy quadrature measurements and phase unwrapping have precedents in [Kimmel, Low and Yoder's robust phase estimation work](https://arxiv.org/abs/1502.02677). The control here is a binary word acting on two continuous offsets, with additive Gaussian terminal noise. The Fibonacci recurrence resolves the integer ambiguities.
* [Marsden et al.](https://proceedings.mlr.press/v267/marsden25a.html) study length generalization in linear dynamical systems under an asymmetric regret criterion. This test uses a controlled nonlinear system and terminal squared error. The minimax calculation concerns identification in the stated family. It is not an optimization guarantee for training an arbitrary neural network.
* High-frequency observations require accurate durations and arithmetic, even when the set of intended durations is finite. Physical time, commands, number of independent resets, labels and measurement precision are different costs. The separation uses exact commanded durations, independent observation noise and private internal states. It does not grant robustness to process noise or to a misspecified law.

## A finite bound for comparing actual designs

For a fixed list of training words, choose $r_j$ repeats at each of the two preparation angles for each row of $Q_j$. Here the rows can be any distinct swapped pair $(u_j,v_j),(v_j,u_j)$ of **offset** frequencies. This includes the Fibonacci construction and fair words paired with their letter complements. Both coordinates together contribute Fisher matrix $r_j Q_j^\top Q_j/\sigma^2$ independent of the offsets, since the squared sine and cosine sum to one. Let
$$
 I_+=\sum_j r_j (u_j+v_j)^2,\qquad I_-=\sum_j r_j (u_j-v_j)^2,\qquad
 d(q)=\frac{\sigma^2}{2}\left[\frac{(q_1+q_2)^2}{I_+}+\frac{(q_1-q_2)^2}{I_-}\right].
$$
Assume both sums are positive. In the integration-by-parts argument use direction $\mathcal I^{-1}q^\top$, where $\mathcal I=\sum_j r_j Q_j^\top Q_j/\sigma^2$. Then $d(q)=q\mathcal I^{-1}q^\top$. The derivative of $e^{iq\eta}$ has magnitude $d(q)$ in that direction, and the expected squared score is $d(q)$. Hence the mean squared error averaged under the uniform prior on offsets, conditional on this test word and averaged over a fresh uniform prefix, is **at least** $\frac12 d(q)/(1+d(q))$. This bound is for the experiment's observations, regardless of optimizer or representation. It is a lower bound on a population risk. A finite Monte Carlo estimate can fall below it.
