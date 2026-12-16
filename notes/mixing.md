# How far can a noisy experiment predict a smooth random flow?

15 December 2026. Research draft. [Growth and Fourier proof](mixing_spectrum.md) · [Choosing the training sequences](mixing_design.md) · [Finite memory and stability](mixing_memory.md) · [Earlier integer example](shear_limit.md)

A two-coordinate nonlinear recurrence can predict the exact state at every time if its calibration is known and arithmetic is exact. In this example the motion is smooth, reversible and area preserving. There is no special choice of test sequence. Yet an input-driven affine recurrence with a linear head needs exponentially many coordinates for a fixed average gain over zero. The minimum number of bits for a general streaming recurrence is only linear. Both costs have a transition on the **same** scale as the number of noisy training labels. The transition also says when deliberately choosing a new experiment using the previous answers is worth doing.

This is an example with a worked-out statistical model. It does not establish a universal benefit of a particular Transformer sublayer. The nonlinear recurrence here knows the form of the physics. A learner has to infer its four phases from observations.

## A switched system with two angles

Take $X$ uniform on the two-torus of period $2\pi$. One token holds one angle $x_i$ fixed and moves the other, $x_j$, for one unit of time. With channel $c\in\{0,1\}$ and coefficients $u,v$ it acts by
$$
 x_j\leftarrow x_j+u\sin(x_i+\theta_{ic})+v\cos(x_i+\theta_{ic})\pmod{2\pi}.
$$
This is the exact solution of a continuous differential equation with that right side. Time scales both coefficients. All angles and the four unknown phases $\theta$ are in radians. The allowed control disk has $u^2+v^2\le A^2$, with fixed $A>2$.

Test on $m$ independent tokens. At each token choose $i$ and $c$ by independent fair coins, then draw $(u,v)$ as the first two coordinates of a uniform point of the radius-$A$ sphere in **six** real dimensions. All commands and the initial angles are supplied to the predictor. Only after the last token, choose an independent uniform coordinate $I$ and angle $\gamma$ and ask for
$$
 f_{\theta,w}(X)=\sqrt2\cos((F_w^\theta(X))_I+\gamma),
$$
where $F_w^\theta$ denotes the resulting trajectory map and we include the final question in $w$. The loss is mean squared error over the fresh test experiment. Zero has loss one.

Training uses $N$ resets with the same unknown phases. For each we can choose the initial angles, any at most $L\ge1$ tokens with controls in the disk, and any coordinate and angle for the final reading. There is one scalar plus independent Gaussian noise of fixed standard deviation $\sigma>0$. A design can randomize and can use earlier measurements. Training ends before the test draw. Minimize the worst expected error over the unknown phases. Calibration, test memory and ordinary arithmetic have different costs.

## A common transition for three prediction budgets

Write
$$
 s=\frac{\sqrt{A^2+4}+A}{2}.
$$
This is the largest one-step derivative norm. The [growth calculation](mixing_spectrum.md) defines $0<\lambda<\log s$ and $\nu>0$, the mean growth per token and asymptotic standard deviation of the logarithm of a random tangent length. Use natural logarithms. Take $m\to\infty$ and $N/(L\log(L+2))\to\infty$. Consider three model classes.

| Prediction class | Effective log precision $b$ |
| --- | --- |
| Arbitrary predictor | $L\log s+\tfrac12\log N$ |
| Input-driven affine state with $r$ real coordinates and affine output | $\min(L\log s+\tfrac12\log N,\ \tfrac12\log r)$ |
| Arbitrary streaming recurrence with $B$ working bits | $\min(L\log s+\tfrac12\log N,\ B(\log 2)/2)$ |

In the second class, initialize by any encoder of the initial position. Later maps of the state are affine with coefficients from the current command. The final query can set the affine output. Even allowing the entire command sequence in advance to set these coefficients preserves the lower bound, provided the initial encoder is chosen before those commands. The third class allows at most $2^B$ states between tokens, from the encoding of the start through the arrival of the final query. It charges for working state and excludes fixed learned parameters and temporary arithmetic within one transition.

**Theorem.** If $(b-\lambda m)/(\nu\sqrt m)\to a$, including infinite limits, the minimax test MSE in each row tends to
$$
 \boxed{1-\Phi(a)}
$$
for $\Phi$ the standard Gaussian distribution function. The bounds on the minimum possible loss hold without the growth assumption on $N$. That assumption is used by the adaptive training procedure. With fixed $L$, independent single-token observations already suffice if they include a suitable calibration design. In the unrestricted class a fixed number of real coordinates suffices, including the calculation of when to attenuate the forecast. For the affine row we count the size of the state. Transition matrices may require much more work or storage.

**Adaptation.** For some $\kappa=\kappa(A)>0$, every fixed training design, even randomized and with unrestricted prediction, has limiting worst-case loss at least one whenever
$$
 \frac{L(\log s-\kappa)+\tfrac12\log N-\lambda m}{\sqrt m}\longrightarrow-\infty .
$$
We can take $\kappa$ small enough that $\log s-\kappa>\lambda$. In particular at a polynomial budget such as $N=m^2$, a nonempty interval of training-to-test length ratios permits vanishing loss adaptively and forces the best fixed design to lose all gain over zero. The training alphabet and allowable times are the same. This is a strict separation. We do not know the optimal fixed-design ratio.

## Why compare these quantities?

At fixed training length, keeping any specified asymptotic advantage in the interior of the transition requires about $2\lambda m$ natural log units of labels, the same log width for the linear model, or $2\lambda m/\log 2$ working bits. Their second-order costs are explicit. For a limiting MSE of .1, take $b=\lambda m+\nu\sqrt m\,\Phi^{-1}(.9)+o(\sqrt m)$. Giving the system exact initial coordinates cannot supply missing training information. Giving it the exact calibrated law cannot supply missing memory.

There is a separate constraint on ordinary neural decoders. Even arbitrary fixed features of the starting point followed by a family of outputs of VC subgraph dimension $o(m)$ as the suffix varies cannot sustain an improvement over one. Indeed clip to the response range and take a fixed RMS cover over initial angles. The [packing argument](phase_readout.md#proof) gives $\exp(o(m))$ elements for any fixed tolerance. Replacing each output by its nearest element makes the predictions lie in a subspace of that dimension. Use the subspace bound below and send the tolerance to zero. In particular, bounded-size ordinary neural decoders applied to a fixed-width affine state satisfy this condition for the operations in that argument. Unrestricted nonlinear readout is a different question.

## From growth to risk

The [Fourier calculation](mixing_spectrum.md) gives a random walk $K_t$ on nonzero integer frequencies with three properties.

1. The averaged second moment of the test functions in the orthonormal complex Fourier basis is diagonal with entries $\Pr(K_m=k)$. The total mass is one. The same law works at every fixed parameter.
2. The logarithms of $\|K_m\|$ and $\max_{0\le t\le m}\|K_t\|$, each centered by $\lambda m$ and divided by $\nu\sqrt m$, converge in law to a standard Gaussian.
3. For any $r\ge1$, any weights in $[0,1]$ summing to at most $r$ capture at most $o(1)$ mass outside the radius $\sqrt r\,e^{m^{1/4}}$, uniformly in $r$.

**Subspace lower bound.** Conditional on the learned weights, give the predictor the best projection of every true test function onto the span of its starting features. Averaged explained power is the weighted frequency mass with weights given by the diagonal of the orthogonal projection and sum at most the dimension. This holds even for the intersection of a span of measurable functions with $L^2$ if some features were not square integrable. The affine row has at most $r+1$ dimensions including the intercept. The streaming row has at most $2^B$ indicator functions from the initial encoding, even granting arbitrary lookup after the future commands have been seen. Condition on any independent random tape. Properties 2 and 3 give the respective lower bounds. Infinite risk needs no separate treatment.

**Noisy training lower bound.** Restrict to $\theta_{ic}=\eta_i$ and take $\eta$ uniform on the torus. Then
$$
 F_w^\theta(X)=F_w^0(X+\eta)-\eta .
$$
Write $\mu_\ell$ for the posterior mean of $\exp(i\ell\cdot\eta)$ given the training transcript. For the complex terminal wave $\exp(i(F_w^0(X))_I)$ the coefficient at $k$ is multiplied by $\mu_{k-e_I}$ on averaging over the posterior. The independent uniform query angle makes its complex squared norm exactly the real explained power. A fixed finite set of phases for the query giving the same second moments works as well.

The expected squared length of the score of the full transcript likelihood as a function of $\eta$ is at most $C N s^{2L}$. Conditional on previous answers each new score is centered and contributes at most $C s^{2L}$, by the derivative bound and fixed noise variance. Fix the random tape and differentiate with the observed history held fixed. This also covers discontinuous adaptive choices of experiment. Integrating the posterior density by parts on the torus in direction $\ell/\|\ell\|$ and applying conditional Jensen gives
$$
 \mathbb E|\mu_\ell|^2\le\min(1,C N s^{2L}/\|\ell\|^2),\qquad \ell\ne0.
$$
Every frequency beyond $s^L\sqrt N \,e^{m^{1/4}}$ therefore contributes a vanishing fraction of its power. The complex wave has the same radius law as the real query by symmetry. This proves the training lower bound. For fixed training replace $s^L$ throughout by $(s e^{-\kappa})^L$ using the [integrated derivative estimate](mixing_design.md#why-a-fixed-list-loses-an-exponential-factor). The maximum of separate lower bounds gives the minimum of effective precisions in the table.

The same training lower bound holds if all four phases are independent and uniform and one asks for **average** risk. Reveal both differences $\theta_{i1}-\theta_{i0}$ first. Conditional on them there is again a uniform common translation in both coordinates. All the bounds are uniform in the revealed relative phases.

**Affine construction.** From the [training procedure](mixing_design.md) we can obtain a phase error $O_p(1/(s^L\sqrt N))$ uniformly over the parameters. Assume $a>-\infty$, since zero works at the other endpoint. Retain the Fourier ball of radius $R=\lfloor e^{b-m^{1/4}}\rfloor$. With conjugate pairing, this requires at most $r$ real coordinates for large $m$ in the affine row. Initialize at the corresponding Fourier features. Each step right-multiplies the feature row by the compression of the fitted composition operator $f\mapsto f\circ F$ to that ball. The final sensor combines the first waves using the question. All these matrices have norm at most one by preservation of area.

With true parameters, averaged squared error is exactly $\Pr(\max_{0\le t\le m}\|K_t\|>R)$. To see this, propagate the true and truncated terminal functions backwards. The diagonal second moment for the truncated function follows the transition law killed on leaving the ball. Its cross moment with the full function is the very same matrix, by the common random control and projection on the truncated side. Both start from the same terminal wave. Subtracting twice this cross term proves the identity. It avoids multiplying a final-frequency tail probability by the sequence length.

Replacing a true transition with an estimated one on the ball costs operator norm at most $C R\|\widehat\theta-\theta\|$. Differentiate along a shortest phase interpolation and use the $L^2$ derivative bound $R$ for a unit bandlimited function and area preservation of the intermediate shear. Telescoping the $m$ contractions gives $o_p(1)$ additional $L^2$ error. The error is bounded by two, so convergence also holds in mean square. This proves the affine upper bound. [A nonlinear construction](mixing_memory.md) proves both remaining rows without storing these matrices.

## Boundaries

The model permits a choice of reset and exact commanded amplitudes in training. The relative accuracy of timing, calibration and arithmetic matters. The finite-state result includes rounding the state after every step. It does not charge for carrying out temporary trigonometry, the known law, or precomputed tables. The complexity lower bounds concern an information cut between the initial position and subsequent commands. An attention layer that explicitly retrieves the starting angles on every token bypasses this particular cut.

[Exact finite-length risk and ensemble size](mixing_risk.md) · [Context and related results](mixing_related.md) · [Architecture protocol](mixing_pilot.md) · [Training design experiment](mixing_active.md)
