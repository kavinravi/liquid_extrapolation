# How much short training data buys a long prediction?

14 December 2026 UTC. The [representation bound](phase.md) assumes the law is known. A two-state rotation can still fail if its fitted rate is slightly wrong. Here is a statistical counterpart for the same system. In this experiment, under fixed nonzero observation noise, increasing the prediction horizon by ten at fixed small risk requires sample size to grow by order $10^{5/2}$ for a twice differentiable law and $10^2$ for a one-parameter law. These are asymptotic orders. Constants include the available training duration.

## An experiment with resets

Start each training record at $z=0$. One command $(u,h)$ gives
$$
z^+=u+(z-u)e^{i h f(|z-u|^2)}.
$$
After it observe $\mathrm{Re}\,z^++\epsilon$ with independent $N(0,\sigma^2)$ noise. Assume $|u|\le U$, $0\le h\le H$, $U,H\ge1$, with at most $K$ consecutive commands before a reset. These constants do not grow. Allow arbitrary randomized and adaptive choices using the preceding data, including decisions about resets. Give the learner $n$ commands in all. The training policy must be chosen before seeing the particular test query. Assume known $0\le\sigma\le1$.

Set $a=1/4,b=3/4$, $\nu(P)=\pi/4+\pi P/2$. On $[a,b]$ assume $1\le f\le 2.2$, $f(a)=\nu(a)$, and on $[0,4K^2 U^2]$ take $f$ twice continuously differentiable with $|f'|\le 3,\ |f''|\le 100$. This interval contains every squared radius, since a change of center can add at most $2U$ to the radius. The lower bound even permits imposing $f=\nu$ outside $[a,b]$.

After training, draw $E$ uniformly in $[a,b]$ and $t$ independently uniformly on $[0,T]$, $T\ge 1$. From rest give center $1/2$ for $s(E)=\arccos(1-2E)/\nu(a)$, then center zero for $t$. Ask for the noiseless last position. The same commands work under every candidate law. At release, $z=E-i\sqrt{E(1-E)}$. Hence the target is
$$Q_f(E,t)=\sqrt E\cos(tf(E)-\arccos\sqrt E).$$
Omitting the extra rotation to the positive axis in the rank experiment avoids using an unknown rate in test design. The first duration identifies $E$. No positions are supplied at test.

## Claim

Write $R$ for the infimum over all training strategies and predictors of worst-case expected squared error, averaging training randomness, noise and these two test draws. Uniformly for $n\ge2$,
$$
R\asymp\min\{1,T^2[n^{-4}+(\sigma^2/n)^{4/5}]\}.
$$
For $f(P)=\nu(a)+\lambda(P-a)$ with $1\le\lambda\le 2$ on the reachable interval, the answer is instead
$$
R_{\rm line}\asymp\min\{1,T^2\sigma^2/n\}.
$$
In particular its noiseless risk is zero in exact arithmetic. All constants may depend on $U,H,K$. The rates concern the stated classes and the common duration bound. Many short samples along one trajectory without resets, longer interrogation times and information supplied at test pose different problems.

### A constructive upper bound

Choose $m$ equally spaced points including both ends of $[a,b]$. Distribute the $n$ samples as evenly as possible among them. At each $P$ reset and use $u=\sqrt P$ for duration one. The mean response is $\sqrt P(1-\cos f(P))$. Divide the sample mean by $\sqrt P$, subtract from one, clip to $[\cos(2.2),\cos(1)]$ and take arccos. Both the division and inverse are uniformly Lipschitz. Thus each rate estimate has MSE at most $C\sigma^2 m/n$. Linearly interpolate the estimated rates. Interpolation of the true values has error at most $C/m^2$ by Taylor's theorem. Convexity then gives a uniform pointwise rate MSE at most $C(m^{-4}+\sigma^2m/n)$, even at the endpoints. Use $m=\min(n,\max(2,\lceil(n/\sigma^2)^{1/5}\rceil))$, taking $n$ at zero noise. The position error is bounded by both $\sqrt b\,t$ times the frequency error and $2\sqrt b$. This gives the first upper bound. For a straight line estimate just $f(b)$ from all $n$ samples and interpolate from the known left value.

### Separation in position

Uniformly for $w,w'\in[1,2.2]$ with $|w-w'|T\le1$ and any phase $\phi$,
$$
\frac{1}{T}\int_0^T(\cos(wt-\phi)-\cos(w't-\phi))^2 dt
\ \ge\ cT^2(w-w')^2.
$$
Use the cosine difference formula. The factor $|\sin((w-w')t/2)|$ is at least $|w-w'|t/\pi$. On $[T/2,T]$ the average squared sine with frequency $(w+w')/2$ is bounded below by a positive constant. Indeed the minimum over phase for an interval of angular length $L$ is $(1-|\sin L|/L)/2$, and $L\ge1/2$. Multiplying by $E\ge a$ costs only a constant. This step is why squared frequency error matters quadratically at long times even for bounded observations.

### How much can a training command reveal?

Consider two competing laws agreeing off an interval $I$ and differing by at most $d$ there. Give both the same command history and resets. Write $P_j$ for the squared radius at entry to step $j$ under the first law. Within a record
$$
|z_j-z'_j|\le L |z_{j-1}-z'_{j-1}| + 2KUH\, d\,\mathbf 1_{\{P_j\in I\}} .
$$
Compare first at the same state and then change the state using the second law. The bound on its derivative gives a common $L$ on this compact reachable set. Squaring, summing over at most $K$ steps per record and using a fresh initial state after each reset bounds the sum of squared mean differences by $C d^2 N_I$, where $N_I$ counts entries to $I$ under the first law over the whole experiment.

For positive noise, the KL divergence of the complete training transcript from the first law to the second is therefore at most $C d^2 \mathbb E_1 N_I/\sigma^2$. To see the effect of adaptivity, factor its likelihood sequentially. Given the same history the policy kernel is identical. Only the normal means differ, yielding squared mean difference divided by $2\sigma^2$ in conditional KL. The comparison uses the same past observations and actions in those conditional means. For any noise including zero, coupling policy coins and noise identically keeps transcripts equal up to first entry, so total variation is at most $\Pr_1(N_I>0)$.

For the straight-line class, perturb an interior slope by $c_0\min(1/T,\sigma/\sqrt n)$ at positive noise. On the entire reachable set the laws differ by at most a constant times this. Take $I$ as the full interval. With $c_0$ sufficiently small, KL is at most $1/2$ and total variation is at most $1/2$ by Pinsker's inequality. Their target squared distance averaged over the test distribution is at least $c\min(1,T^2\sigma^2/n)$ by separation on the right half. Any predictor, by choosing the nearer target in test $L^2$, would give a test with risk in squared loss at least one quarter of the separation squared on a wrong decision. The two error probabilities sum to at least one minus total variation. This proves the line lower bound.

### A separate uncertainty in each band of energy

Partition a fixed interior subinterval of $[a,b]$ into $m$ disjoint cells of length $\ell\asymp 1/m$. On each cell put a copy of a nonnegative smooth bump supported in its interior with maximum one and value at least $1/2$ on a fixed fraction of the cell. Independently multiply each copy by zero or $d=c_0\min(\ell^2,1/T)$ and add them to $\nu$. Choose $c_0$ small enough for the two derivative bounds and the range constraints. All laws even have strictly positive slope. Two laws differing in one bit have squared position distance on that cell, using the original probability measure, at least $c\,\ell T^2 d^2$ by the separation bound.

For each possible transcript, decode one bit per cell from the nearer of its two target functions there. This comparison is independent of the other bits because the release state is common. Averaging over a uniform bit string and bit index, pair each string with its neighbor obtained by flipping that bit. If the average total variation of these pairs is at most $1/2$, the expected number of bit errors is at least $m/4$. Since an error on a cell costs at least one quarter of its squared separation, the average squared loss is then at least $c T^2 d^2$.

* Set $m=2n$. Under each string, $\sum_I N_I\le n$. The coupling bound gives mean total variation at most $n/m$. This proves the $n^{-4}$ contribution even with noiseless, adaptively chosen observations.
* At positive noise set $m=\lceil(n/\sigma^2)^{1/5}\rceil$. The mean directed KL over strings and flipped bits is at most $C d^2 n/(m\sigma^2)\le C' c_0^2$. By Pinsker and concavity of the square root, the required average variation bound holds for sufficiently small $c_0$. This gives the $(\sigma^2/n)^{4/5}$ contribution.

Taking the larger lower bound proves the claim up to constants. If training avoids a fixed interior interval under the base law, the same argument with a single bump in that interval gives a positive limiting worst-case risk regardless of $n$. Avoidance concerns **all entry radii**, including those reached after the first command. A hole in just the first-command histogram would be insufficient.

## Interpretation and scope

The exponent $4/5$ for squared error is the familiar one for smooth regression of order two in one dimension. See [Stone, Annals of Statistics 1982](https://websites.umich.edu/jizhu/jizhu/wuke/Stone-AoS82.pdf). Recovering a general ODE vector field from noisy solutions poses an additional differentiation problem, as in [Schötz and Siebel](https://arxiv.org/abs/2407.14993). Here a single well-conditioned hold converts a scalar frequency to a directly estimable mean. The result uses that structure, the explicit propagation estimate and the separation of waveforms. It makes no claim about general vector-field estimation or the statistical optimality of a network trained by gradient descent.

The upper bound asks only for an estimate of the rate at a passively prepared energy. If displacement changes again, the estimate can also feed back into the next radius and amplify earlier error. The [multiple-hold calculation](phase_scans.md) is a warning against using the release result as a bound for arbitrarily many changes.
