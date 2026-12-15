# Three limits on forecasting from an attention read

15 December 2026 UTC. The [memory experiment](keyed_pilot.md) asks for a position after retrieving a continuous command from a small dictionary. The top key can be correct every time and a long forecast can still lose all its correlation with the truth. The calculation here gives a sharp rate for a single release. It separates loss of information in the read, compression after the read, and uncertainty in the learned dynamics. It permits any subsequent predictor, even one capable of perfect trigonometric computation. The [representation bound](phase_readout.md) is a separate obstacle when that last assumption fails.

## Experiment

Use the continuous distribution underlying the memory study, before rounding. Condition on a query and index the four values by their keys. The values $X_i$ are independent uniform on $D=[-.6,-.35]\cup[.35,.6]$. The requested value is $u=X_j$. Give the learner the association $j$. This removes the cost of learning the discrete permutation. The prefix has a single pulse of duration $s$, uniform on $[.8,1.9]$. A final free command at a later token lasts $t$, uniform on $[T,2T]$ with $T\ge1$. All draws are independent. The length of the token sequence stays fixed. $T=32$ gives the primary **release** distribution, with a single displacement. The two-displacement **change** test is different.

Fix a real matrix $A$ with four columns. The only information about the values available for prediction is $AX$. For attention, each row can be one head's fixed weights on the four keys for this query. A general linear combination of heads is allowed. The matrix and its singular values are known and real arithmetic is allowed. The coefficient matrix is independent of $X,s,t$. Define
$$
  \delta = \mathrm{dist}(e_j,\mathrm{row}(A))=\|\Pi_{\ker A}e_j\|_2.
$$
If there is a further memory limit, after receiving $AX$ and $s$ the predictor must store the information about $X$ in at most $M=2^B$ messages, before seeing $t$. Set $M=\infty$ to omit this restriction. The decoder is given $s,t$ and the training transcript, as well as the message. Caches and any other paths carrying value information must count toward this allowance. The experiment excludes unrestricted access to the raw dictionary at the final query.

Use the circular system from the [phase experiment](phase.md), with $\nu(p)=\pi/4+\pi p/2$. The rate $f$ equals $\nu$ except on $I=[.4,.7]$, where it can vary subject to $1\le f'\le2$ and $|f''|\le100$ globally, with $f$ twice continuously differentiable. In training allow $n\ge2$ adaptive bounded commands with resets and Gaussian position noise of SD $0\le\sigma\le1$ as in [the sample size experiment](phase_precision.md). Training uses the actual command amplitudes and finishes before a test query. The bounded duration, amplitude and record length in that experiment remain fixed. The training problem is deliberately favorable.

All pulse energies $u^2$ are below .4. The complex state after the pulse and its squared radius are therefore known functions
$$
 Z_s(u)=u(1-e^{is\nu(u^2)}),\qquad P_s(u)=2u^2(1-\cos(s\nu(u^2))).
$$
Let $F_s(u)=f(P_s(u))$. The target is $Q(u,s,t)=\mathrm{Re}(Z_s(u)e^{itF_s(u)})$. The phase $s\nu(u^2)$ lies in a compact subset of $(0,\pi)$, so $|Z_s(u)|$ and $|F'_s(u)|$ are bounded above and away from zero on $D$. Indeed $P_s(u)$ increases in $|u|$ with derivative
$$
 4|u|(1-\cos(s\nu(u^2)))+2\pi s |u|^3\sin(s\nu(u^2)).
$$
On either sign interval the frequency is strictly monotone. These facts hold uniformly in $s$ and $f$.

## Result

The infimum over training strategies, encoders and decoders of worst-case mean squared position error over the rate class has order
$$
 \boxed{\displaystyle
 R\asymp\min\left\{1,\ T^2\left[\delta^2+M^{-2}+n^{-4}+(\sigma^2/n)^{4/5}\right]\right\}.}
$$
All expectations include the training experiment and the independent query. For a known rate omit the last two terms. Constants are uniform in the matrix, memory size, noise, sample size and horizon. This is an order statement. Even when the lower bound becomes a constant, it does not specify the value of that constant. Below we also give a limit for almost complete loss of phase.

Consequently the required memory at fixed small risk grows as $\log_2 T+O(1)$ bits, and the target coordinate must be within order $1/T$ of the span of the available reads. With fixed nonzero observation noise, sample size of order $T^{5/2}$ is necessary and sufficient if those two requirements are met with suitably small constants. This concerns information passed by a single command. It makes no claim that the number of hidden units in a floating-point network must grow like $\log T$.

### Upper bound

Set $w=\Pi_{\mathrm{row}(A)}e_j$. The value $w^\top X$ is a linear function of $AX$. Its error is at most $1.2\delta$ because $\|X\|_2\le1.2$. Clip to $[-.6,.6]$ and use the center of one of $M$ equal bins, incurring at most $.6/M$ additional error. Evaluating the true waveform at this estimated command costs at most $CT(\delta+1/M)$ in absolute error, by a derivative bound on the entire interval. This remains true if the estimate falls in the gap around zero.

On $I$ estimate the rate by the evenly spaced resets and clipped inverse of the sample means in the [constructive upper bound](phase_precision.md#a-constructive-upper-bound). The same bound applies to this smaller interval. Outside $I$ use $\nu$. The command estimate used above is independent of this training data, so its induced energy incurs the same uniform pointwise rate MSE, at most $C(n^{-4}+(\sigma^2/n)^{4/5})$. Propagation over the last hold costs a factor of at most $CT^2$ in squared error. Use the bounded zero predictor for the constant upper bound.

### Distinguishing two commands by their waveforms

On $[.35,.6]$ and at fixed $s$, use the normalized $L^2$ norm in $t$ over $[T,2T]$. Uniformly for the base law $f=\nu$,
$$
 \|Q(u,s,\cdot)-Q(v,s,\cdot)\|^2
 \ \ge\ c\min\{1,T^2|u-v|^2\}. \tag{1}
$$
Here are details to handle the small separation and long time limits together. Write $Q=A_0(u)\cos(F_s(u)t+\phi(u))$ with $A_0$ bounded away from zero and both amplitude and phase uniformly smooth on the interval.

* For $T$ sufficiently large and $T|u-v|$ sufficiently small, fix the amplitude at $A_0(u)$ in both expressions. The change in phase lies in magnitude between $c T|u-v|$ and $C T|u-v|$ and stays below $\pi$, by monotonicity and the bound on $\phi'$. In the cosine difference identity the sine of half the phase difference is bounded below in magnitude by $c' T|u-v|$. The other sine has time-averaged square bounded below because its frequency is bounded away from zero. The removed amplitude difference has norm at most $C|u-v|$ and is absorbed for large $T$.
* For $T|u-v|$ bounded below and $T$ large, the two squared norms are $A_0^2/2$ up to $O(1/T)$. The absolute cross term in the expansion of squared distance is at most $A_0(u)A_0(v)|\mathrm{sinc}((F_s(u)-F_s(v))T/2)|+O(1/T)$ with $\mathrm{sinc}(x)=\sin(x)/x$. The sinc is uniformly less than one in magnitude away from zero.
* For $T$ in the remaining compact interval, divide the squared distance by $|u-v|^2$ and extend continuously at equality by the squared derivative norm. Different positive frequencies give different functions on every open interval. At equality the derivative cannot vanish identically because it contains a nonzero term linear in time times a sinusoid. The continuous ratio has a strictly positive minimum over the compact domain including $s$.

### Loss in a linear read

For $\delta>0$ take $v=\Pi_{\ker A}e_j/\delta$, so $v_j=\delta$. Restrict $X$ to the cube $[.4,.5]^4$ and pair it with $X'=X+.05v$. Both points have the same density and identical reads. They induce requested values separated by $.05\delta$. Every predictor has the same output on a pair, at each fixed $s,t$ and fixed randomness. Summing the two squared errors costs at least half the squared distance between the targets. The two cubes overlap at most twice in this integral. Apply (1) and use the constant positive volume of the first cube. The risk is at least $c\min(1,T^2\delta^2)$ even without a storage constraint or rate uncertainty. When $\delta=0$ this term vanishes.

### Loss after compression

Even if the entire command is known before compression, at fixed training transcript, $s$ and random coins the decoder has at most $M$ possible functions of $t$. By (1), a ball of sufficiently small radius $\epsilon$ about any one function covers positive commands of diameter at most $C\epsilon/T$. Choose $\epsilon=c_0\min(1,T/M)$. For small enough $c_0$, at least half the positive interval remains outside all $M$ balls. This proves the storage term by integration. Fixing all random coins before sampling $t$ is legitimate for stochastic decision rules via a shared random tape independent of the test query.

### Uncertainty about the motion law

Grant the full dictionary and arbitrary storage. On the subinterval $1.5\le s\le1.8$, as $u$ increases from .35 to .6, $P_s$ covers all of $I$ with derivative bounded above and below. At the lower endpoint $P_s(.35)<.4$, at the upper endpoint $P_s(.6)>.7$. Thus the distribution of energies has density bounded below across $I$. Perturb the base law by positive smooth bumps on disjoint cells inside $I$ as in the [energy-band argument](phase_precision.md#a-separate-uncertainty-in-each-band-of-energy). A sufficiently small constant in the bump height ensures the tighter derivative bounds here. The first pulse is unchanged. At a fixed affected energy the two frequencies differ by at most $c_0/T$. The cosine difference identity on $[T,2T]$, with the common initial phase and amplitude bounded below, gives separation in squared norm at least $cT^2$ times squared rate difference. The same coupling and divergence bounds for adaptive training transcripts therefore give the two sample terms. The maximum of the separate lower bounds controls their sum up to a constant.

## When zero becomes optimal

For $\delta>0$ let $v$ be as above. Give the predictor the entire component of $X$ perpendicular to $v$, denoted by $Y$. This includes at least the information in $AX$. Condition on $s$ and the true law. At almost every $Y=y$ in its support the missing coordinate $r$ along $v$ is uniform on the line section $J_y=\{r:y+rv\in D^4\}$ of length $L_y$. The projected density there is $L_y/|D|^4$. The complex conditional mean before taking a real part is
$$
  m_y(t)=L_y^{-1}\int_{J_y} Z_s(y_j+\delta r)\exp(itF_s(y_j+\delta r))\,dr .
$$
On each of the positive and negative halves, change variable to frequency. The Jacobian in magnitude is at least $c\delta$ and the multiplicity is at most two. The resulting frequency density, including the complex amplitude, has squared integral at most $C/(\delta L_y)$. This follows by squaring the two contributions, bounding the square of the sum by twice the sum of squares, and changing variables back. Plancherel then bounds $\int_{\mathbb R}|m_y(t)|^2dt$ by the same order. Average over $[T,2T]$ and the projected density. The length cancels, and the projected volume is uniformly bounded because it lies inside a three-dimensional ball of radius 1.2. Thus
$$
 0\le \mathbb E Q^2 - \inf_{\hat Q(AX,s,t)} \mathbb E(Q-\hat Q)^2
 \le C/(T\delta).
$$
The left difference is the power of the conditional mean. This argument is uniform even over a sequence of different read matrices. As $T\delta$ grows unbounded, all the achievable improvement over zero disappears. The zero predictor has limiting MSE $\mathbb E|Z_s(u)|^2/2>0$.

A finite message budget gives a second version. At fixed $s$ the unnormalized density $g_i$ of $u$ for message $i$ satisfies $0\le g_i\le 1/|D|$, with integral equal to its probability $p_i$. Repeating the frequency argument with density $g_i/p_i$ bounds time-integrated conditional mean power by $C/p_i$. Sum with weights $p_i$ over nonempty messages. The possible gain over zero is at most $CM/T$. This holds even for an unrestricted value encoder.

## What this says about softmax

For one nonnegative row with total mass one and off-target mass $\eta$, write its off-target subvector as $b$. Then
$$
 \delta=\frac{\|b\|}{\sqrt{(1-\eta)^2+\|b\|^2}}\asymp\eta.
$$
Here the dimension is fixed. With a correct top key and gap $g$ to the second-largest logit, $e^{-g}\le\eta/(1-\eta)\le3e^{-g}$. For a known law and unrestricted storage the ideal MSE therefore scales as $\min(1,T^2e^{-2g})$. A fixed gap can give perfect top-key accuracy at every horizon. For small position error it must grow at least logarithmically with horizon. A constant rate lacks the required frequency variation and is a useful control.

With two available heads, take rows $a=(1-\lambda)e_j+\lambda\mathbf{1}/4$ and $b=\mathbf{1}/4$ for $0<\lambda<1$. Both are softmax distributions at finite logits, using their logarithms. The combination $(a-\lambda b)/(1-\lambda)=e_j$ is exact. Thus two heads suffice in real arithmetic for arbitrary horizons in this dictionary when their outputs can be combined with signs. A single head with an exact projection also suffices. If the weights themselves encode the values, the row-space hypothesis fails. Additional reads, side channels, repeated queries and finite precision need their own accounting. A nearly singular pair of rows can incur substantial numerical error.

The distribution in this proof has a density. Values in a finite alphabet can in principle be encoded injectively by one real number. In particular, the proof does not establish an information floor on the exact finite list of binary32 test examples. It also does not force an empirically trained decoder to achieve the infimum.

For context, [Martins and Astudillo](https://proceedings.mlr.press/v48/martins16.html) give the sparse attention operator, [Simulating Hard Attention Using Soft Attention](https://arxiv.org/abs/2412.09925) studies logit gaps and temperature in computational simulation, and [Differential Transformer](https://arxiv.org/abs/2410.05258) uses a difference of softmax maps. The [sparsity work of Golowich and coauthors](https://proceedings.mlr.press/v267/golowich25a.html) treats dependence on varying numbers of tokens. The bound above holds for fixed input length while one physical duration grows. The two-head identity alone is elementary and makes no priority claim.

## The transition at a finite scaled horizon

Write a single normalized soft read after dividing by the true coefficient as $y=u+\rho W$, where $W$ is a fixed convex combination of the three distractors independent of $u,s,t$. The ratio $\rho=\eta/(1-\eta)$ is known. Let $\psi(a)=\mathbb E e^{iaW}$. For $T\to\infty$ with $T\rho\to c<\infty$, unrestricted storage and known motion law, the Bayes MSE tends to
$$
 \frac12\mathbb E_{u,s,\tau}\left[ |Z_s(u)|^2
    (1-|\psi(c\tau F_s'(u))|^2)\right],\qquad \tau\sim\mathrm{Unif}[1,2].
$$

Indeed, away from a strip of width $.6\rho$ at each end of each component of $D$, the conditional law of $W$ given $y$ is unchanged, since $u=y-\rho W$ has constant prior density there. The strip and the values just outside $D$ have probability $O(\rho)$. On the interior expand $Z_s(y-\rho W)$ and $F_s(y-\rho W)$ about $y$. The conditional complex mean is $Z_s(y)e^{it F_s(y)}\psi(-t\rho F'_s(y))$ up to uniform error $O(\rho+T\rho^2)$. Taking the square of its real part gives half the squared magnitude and an oscillatory term. Integrating the latter over $\tau$ makes it $O(1/T)$ by integration by parts, since $F_s(y)$ is bounded away from zero and $\psi$ has bounded derivative. The interior density of $y$ is $1/|D|$. Apply bounded convergence, then subtract from the limiting zero-predictor MSE. For an equal average of three distractors, $\psi(a)=[\cos(.475a/3)\mathrm{sinc}(.125a/3)]^3$. Thus the limit is computable without fitting a decoder.
