# How long can a fixed bank of oscillators keep phase?

14 December 2026 UTC. This question grew out of the [Duffing comparison](clock_replication.md). An invertible change of coordinates helped there. Can a smooth warping of a fixed set of rotations suffice when the period itself depends on state?

**The distinction.** Hold the number of commands fixed. Change how long the last command lasts. For one noiseless system with scalar observations, we can compute the optimal error of a particular low-rank predictor exactly. At any fixed useful accuracy the necessary number of real coordinates grows linearly in the duration range for affine state and linear observation. For an observation polynomial of fixed degree $p$ the rate changes to the $p$-th root. Two coordinates suffice if phase velocity can use current energy. A second input scan can also succeed here. The price every accurate predictor must pay is growing sensitivity to a small change in the **earlier duration**. These are representation results. A trained cell can learn the wrong frequency, miss amplitude dependence or drift over time.

## Controlled system and the cut through history

Write $z=q+iv$, initialize $z=0$, and report $q$. The second component is a quadrature whose physical units may differ from those of velocity. Under a real constant input $u$ set
$$
\dot z=i(\omega+\lambda |z-u|^2)(z-u),
\qquad \omega=\pi/4,\quad \lambda=\pi/2 .
$$
Each hold preserves $|z-u|$. At its end
$$
z^+=u+\exp(i h(\omega+\lambda |z-u|^2))(z-u)
$$
for any duration $h\ge0$. The trajectory is continuous through a change of center. On each hold this is a Hamiltonian rotation, with Hamiltonian $\omega |z-u|^2/2+\lambda |z-u|^4/4$ for the convention $(\dot q,\dot v)=(-H_v,H_q)$. In the notation below **energy** means squared radius about zero.

Let $a=1/4$, $b=3/4$, $\Delta=b-a$. For $E\in[a,b]$ hold $u=1/2$ for
$$
s(E)=\frac{\arccos(1-2E)}{\omega+\lambda/4}.
$$
The state is $E-i\sqrt{E(1-E)}$ and has energy $E$. Now set $u=0$ for
$\tau(E)=\arccos\sqrt E/\nu(E)$ where $\nu(E)=\omega+\lambda E$. This prepares the positive real state $\sqrt E$. Both preparation times are smooth with bounded derivative on this interval, independent of the horizon. Give a **third** token $u=0$ for a variable duration $t$. The last observation is
$$
Q(E,t)=\sqrt E\cos(\nu(E)t).
$$
The model receives just $(u,h)$ at every step. The symbols $E$, $s(E)$ and $\tau(E)$ specify test inputs. No energy or measurement channel is needed. Both preparation and test use the same physical law. No time reset or hidden reset occurs between holds two and three.

Cut the prediction immediately before the last token. Allow any summary $h(E)\in\mathbb R^d$ before the cut. Suppose, for each common suffix, that the last output is a degree-at-most-$p$ polynomial of **that summary**, with coefficients arbitrary functions of the suffix. Count every channel carrying prefix information used this way. In particular, any suffix of jointly affine updates with common coefficients and a linear observation has $p=1$. Input-dependent affine dynamics with context computed from the command values and positions alone qualify on this grid. The command sequence is always $(1/2,0,0)$. Any common subdivision of the last interval is allowed, including a subdivision chosen as a function of $t$. An affine scan followed by a polynomial readout qualifies as well. Its rank budget is
$$
R(d,p)={d+p\choose p}.
$$
Indeed, evaluate all monomials of total degree at most $p$ on the summary. Every column is in their span. In particular the affine offset can add one. A nonlinear decoder, normalization of the state, or access to prefix *durations* while choosing the last generator requires a different argument. A context using total elapsed time at the cut is one such path around the hypothesis.

## Exact finite experiment

For even $m\ge2$, take $N=4m$, $E_i=a+i/(2m)$ for $0\le i<m$, and $t_j=j+1/2$ for $0\le j<N$. The rows are distinct cosine modes with indices $3m/2+i$ of a type-II discrete cosine transform of length $N$. All are strictly between zero and $N$. Summing the cosine product by the sum and difference identities gives
$$
QQ^\top=\frac{N}{2}\operatorname{diag}(E_i).
$$
Thus the minimum **mean squared** error among real rank-$r$ matrices is
$$
D_m(r)=\frac{1}{2m}\sum_{i=0}^{(m-r)_+-1}E_i
=\frac{k}{8m}+\frac{k(k-1)}{8m^2},\qquad k=(m-r)_+.
$$
One direct proof projects onto a row subspace of dimension $r$. The squared projection lengths of the normalized target rows are between zero and one and sum to at most $r$. The best choice spends them on the largest energies. The row truncation attains the bound. Apply it at $r=R(d,p)$ to lower-bound a predictor. This is exact for rank. Treating the affine offset as an arbitrary extra channel can slightly understate the error. With completely arbitrary initialization and common affine suffix decoder there is also an **exact affine** answer. Subtract the mean row first, then project onto $d$ directions. Indeed, the best offset perpendicular to any chosen linear subspace is the perpendicular component of the mean. Put $P=I-\mathbf 1\mathbf 1^\top/m$. If $\eta_1\le\cdots\le\eta_{m-1}$ are the nonzero eigenvalues of $P\operatorname{diag}(E_i)P$, the optimum is
$$
\frac{1}{2m}\sum_{i=1}^{(m-1-d)_+}\eta_i,
$$
between $D_m(d+1)$ and $D_m(d)$. This assumes the summary and suffix functions can be set arbitrarily on the grid. Restricting them to a particular network can only increase the minimum. In exact arithmetic the unconditional lower bound on RMSE is $\sqrt{D_m(R(d,p))}$. If saved targets differ from this ideal matrix by RMS $\xi$, subtract $\xi$ by the triangle inequality. The rank premise itself also needs care in finite arithmetic.

## Continuous test with the same leading constant

Is this an artifact of the sample spacing? Take $E$ and $t$ independent uniform on $[a,b]$ and $[0,T]$. If $r/T\to\rho\ge0$, the optimal squared error over measurable functions of separation rank at most $r$ tends to
$$
D(\rho)=\frac{1}{2\Delta}\int_a^{\max(a,b-\pi\rho/\lambda)}E\,dE .
$$
In particular a rank $o(T)$ predictor asymptotically loses the entire signal, of squared norm $(a+b)/4=1/4$. For linear observation this gives the sharp leading constant for real summary dimension, provided arbitrary prefix encoding is available. Since $\lambda\Delta=\pi/4$, the transition to vanishing risk is at $r/T=1/4$, agreeing with the finite experiment.

**Lower bound.** A rank-$r$ predictor uses a subspace of at most $r$ functions of time. It can do no better than orthogonal projection $P$ in ordinary $L^2[0,T]$ onto that subspace. Extend its orthonormal basis by zero to the positive half-line. For $\nu>0$ put
$$
B(\nu)=\frac{2}{T}\|P\cos(\nu\cdot)\|_2^2.
$$
Projection cannot increase the norm, so
$B(\nu)\le 1+\sin(2\nu T)/(2\nu T)$.
The cosine transform identity, obtained by applying Fourier Plancherel to the even extension of each basis function, gives $\int_0^\infty B(\nu)\,d\nu\le\pi r/T$. In our band the first bound is at most $1+c$, $c=1/(2\nu(a)T)$. The captured mean square is
$$
\frac{1}{2\Delta}\int_a^b E\,B(\nu(E))\,dE
\le\frac{1+c}{2\Delta}\int_{b-\ell}^b E\,dE,\qquad
\ell=\min\left(\Delta,\frac{\pi r}{(1+c)\lambda T}\right).
$$
To see this, replace $B$ on the band by a function equal to $1+c$ on the last $\ell$ energy units and zero elsewhere. Its integral is at least as large and its difference from $B$ changes sign from negative to positive. Multiplying by $E-(b-\ell)$ makes this difference nonnegative. Total signal power lies within $(1\pm c)(a+b)/4$. Subtraction proves the lower bound, including an explicit finite-$T$ version.

**Upper bound.** A suffix of independent linear rotations is enough. Choose any $0<\ell<\min(\Delta,\pi\rho/\lambda)$ and project the rows with $E\in[b-\ell,b]$ onto both sine and cosine at frequencies $2\pi k/T$ covering that band and a margin of $\lceil\sqrt T\rceil$ bins on both ends. Set the other rows to zero. This uses at most $T\lambda\ell/\pi+O(\sqrt T)$ real directions. The complex Fourier coefficient of $e^{i\nu t}$ at integer bin $k$ has magnitude bounded by $\min(1,1/(\pi|k-\nu T/(2\pi)|))$ with value one at coincidence. Summing squares in the tails gives uniform mean square $O(T^{-1/2})$ on retained rows by Parseval, including the negative frequencies for a real cosine. Initialize a pair at its sine and cosine coefficients and read a linear combination after rotation. Send $\ell$ to its upper limit. At $\rho=0$ the zero predictor suffices. For continuous encoders one can taper the retained strip over an arbitrarily narrow energy interval. Arbitrary encoders have real computational cost. No training claim follows from this construction.

## How the readout changes the answer

Take any fixed polynomial degree $p\ge 1$ and fixed RMSE tolerance strictly between zero and $1/2$. The lower bound gives $d=\Omega_p(T^{1/p})$. This exponent is **attainable**, even with rotations of fixed frequencies through the last token.

* For the finite grid, let $B=\lceil m^{1/p}\rceil$ and write $i=\sum_{\ell=0}^{p-1} d_\ell B^\ell$. For each digit position initialize a bank of $B$ complex entries, only the selected digit active. Give that entry amplitude 1, apart from one position carrying $\sqrt{E_i}$. Rotate digit $j$ in bank $\ell$ at rate $\pi j B^\ell/N$, adding $\nu(a)$ in the first bank only. Take the real part of the product of the $p$ bank sums. The frequencies add exactly to $\nu(E_i)$. This gives zero final error using $2pB$ real coordinates. Unused digits may be omitted. These encodings need only match on the finite grid.
* For the continuous test, use an equally spaced grid of $M$ energies including both endpoints. Approximate the target by a continuous piecewise-linear interpolation of its nearest two **unit-amplitude cosines** multiplied by the exact amplitude $\sqrt E$. Its uniform error is bounded by $\sqrt b(\lambda T\Delta/(M-1))^2/8$ from the second derivative. Separate the grid into even and odd indices. In each parity at most one tent weight is positive at any given $E$. In each of its $p$ banks initialize the selected digit with the $p$-th root of that tent weight times $E^{1/(2p)}$. Equivalently sum these contributions over all grid indices of the same parity using that digit. These prefix maps are continuous even at digit carries. Use the same rotations as in the discrete case with frequency increment $\lambda\Delta/(M-1)$. Add the two real products. No cross terms survive within a parity. At fixed accuracy $M=O(T)$, so $4p\lceil M^{1/p}\rceil$ channels suffice.

The upper bounds assume the summary may be initialized by an arbitrary function of the prefix. Even an input-only affine write can do this from $s$ alone on the test family, by pre-rotating its amplitudes through $-\tau(E(s))$ before the first zero. That encoder knows the preparation protocol. Only the final response is scored in this argument. Growing its sharpness with $T$ is essential. The construction tests the interpretation of an ablation. A quadratic decoder already changes the state-width exponent. An unrestricted context or readout is outside the polynomial result.

## A constraint even for fully nonlinear readouts

Suppose the predictor as a function of $E$ has Lipschitz constant $L_T$ uniform over the queried times. On the finite grid, adjacent normalized rows (time norm divided by $\sqrt N$) are at least $\sqrt a$ apart. The corresponding predictions are at most $L_T/(2m)$ apart. Pair disjoint neighbors and apply the triangle inequality, then bound the mean row error by the RMS error $\epsilon$. This gives
$$
L_T\ge 2m\,(\sqrt a-2\epsilon)_+ .
$$

For the continuous test, $L_T=o(T)$ forces the best possible limiting MSE to be at least $1/4$, even with arbitrarily many features. First clip predictions to $[-\sqrt b,\sqrt b]$, which can only help. Denote the clipped predictor by $F$. Integrate the product $\sqrt E F(E,t)\cos(\nu(E)t)$ by parts in $E$. Boundary terms and the derivative of the amplitude together cost at most $2b$. The derivative of $F$ costs at most $\sqrt b\,\Delta L_T$. Thus the absolute correlation averaged over $E$ is bounded by
$$
\min\left(b,\frac{2b+\sqrt b\,\Delta L_T}{t\lambda\Delta}\right).
$$
For $t=T x$ and each fixed $x>0$ the bound tends to zero, so its average vanishes by dominated convergence. Expand the squared error and discard the nonnegative predicted power. Conversely the exact two-coordinate evolution has sensitivity at most $1/(2\sqrt a)+\sqrt b\lambda T$ on this test.

For example, a fixed Lipschitz encoder followed by a single bounded linear rotation group in warped coordinates and a fixed Lipschitz inverse and readout has a bounded product of constants. It cannot track the family indefinitely. Even for continuous maps on a common compact set the same vanishing correlation follows under uniform equicontinuity in $E$. Approximate all clipped functions by linear interpolation on one fixed fine mesh at uniform cost $\delta$. The resulting common Lipschitz bound is finite for each $\delta$. Apply the argument, then take $\delta\downarrow0$. Uniform bounds exclude a network whose gain rises with the training horizon, an undamped nonnormal shear with growing norm, and a network that multiplies its stored frequency by elapsed time. Bounded *states* by themselves suffice for none of these conclusions.

## A bypass using two scans and a limitation of the test

After the first hold a first scan can store $E=2u q_1=2u^2(1-\cos((\omega+\lambda u^2)s))$ on all histories of the form $u,0,0,\ldots$. Just assign this scalar on the initial nonzero command and carry it unchanged on zero commands. The first scan can also emit the initial two coordinates directly. In a second scan initialize those coordinates and use the stored $E$ for the frequency of every subsequent rotation. Both scans are affine in their own history given their inputs. The second scan depends on the first. This matching solution works on **every** subsequent zero-hold partition. Equivalently a duration-aware context could read the initial command and time to set a generator. A single successful prediction on these histories does not require generic nonlinear recurrence. Moving the center a second time makes the required energy depend on phase. That challenges this particular construction, without proving impossibility for other two-scan designs.

An amplitude-independent oscillator ($\lambda=0$) has no frequency band. Two real coordinates with affine rotations are enough. Fixed damping presents another limit. If $\dot z=(-\alpha+i(\omega+\lambda |z|^2))z$ during the last hold, $|z|$ decays by $e^{-\alpha t}$. The additional phase is $\lambda E(1-e^{-2\alpha t})/(2\alpha)$, uniformly bounded for $\alpha>0$. For finite initial energy, even zero output has average squared error at most $E/(2\alpha T)$. A late-time RMSE advantage on a damped process needs an amplitude reference.

## Precedent and scope

* [Lusch, Kutz and Brunton, Nature Communications, 2018](https://www.nature.com/articles/s41467-018-07210-0) use an auxiliary network to parameterize frequencies for continuous spectra, including the amplitude-dependent pendulum. Their [paper, pp. 3–5](https://arxiv.org/pdf/1712.09707#page=3) and [implementation](https://github.com/BethanyL/DeepKoopman/blob/master/networkarch.py) already contain learned state-conditioned rotation and scaling. Our [earlier polar model](structured.md) also uses amplitude in its angular velocity. Neither the idea nor the algebra of rotating a pair is a novelty claim.
* [Kvalheim and Arathoon, 2026, Theorem 1](https://link.springer.com/article/10.1007/s00029-026-01136-y) characterize smooth finite-dimensional linearization by embeddings on compact invariant manifolds using torus actions. We study finite-time scalar input-output approximation and do not assume state reconstruction.
* [Landau and Pollak, 1962](https://onlinelibrary.wiley.com/doi/abs/10.1002/j.1538-7305.1962.tb03279.x) quantify degrees of freedom under simultaneous time and bandwidth constraints. [Levine et al.](https://arxiv.org/abs/1710.09431) use separation rank between early and late parts of recurrent inputs. Both ideas have substantial precedent. The calculation here specifies reachable controls, a weighted finite grid, its continuous counterpart, and readout and sensitivity requirements. It does not bound all selective SSMs or Transformers. It says nothing about optimization, finite sample identification or real oscillators without testing those separately.

For an extension to attention, ordinary nonlinear readouts and time encodings see the [row complexity argument](phase_readout.md).

## Numerical check

[Code](../scripts/phase_rank.py) · [Errors](../results/sweeps/phase_rank/scores.csv) · [All squared singular values](../results/sweeps/phase_rank/spectrum.csv) · [Explicit constructions](../results/sweeps/phase_rank/construction.csv)

Checked $m=4,8,\ldots,512$ by powers of two. At $m=128$ the width-32 affine lower bound from rank is .401128 and the optimum with arbitrary encoding and affine decoding is .401918. Generating the same holds with binary32 inputs, then computing the responses in binary64 and rounding the outputs, changes the ideal grid by .00000433 RMS. The rank bound loses at most this amount **if** the exact rank premise on predictions still holds. Even tiny rounding errors in a recurrent calculation can change algebraic rank.

For the continuous test integrate time exactly using the product of two cosines. With $\operatorname{sinc}(x)=\sin(x)/x$ the mean product is
$$\tfrac12[\operatorname{sinc}((\nu-\mu)T)+\operatorname{sinc}((\nu+\mu)T)].$$
Use Gauss–Legendre quadrature in energy with $2m+40$ and $2m+96$ points. Computed common eigenvalues agreed to $10^{-11}$ absolute tolerance, with extra positive spectral mass below $10^{-11}$. At $T=512$ rank 32 gives .405599 RMSE versus the analytic lower bound .404782. This agreement is a numerical check. The proof does not rely on convergence of quadrature.

On the 128 by 512 grid the digit construction used 256, 48, 36 and 32 real coordinates at degrees one through four, giving maximum discrepancies below $2\times10^{-13}$. The degree-four solution is a useful counterexample to extending the width-32 lower bound without regard to the readout. It uses a different prefix map. In the continuous interpolation check, $8m+1$ nodes guarantee worst-case error below .0167. Across 67 by 311 additional random pairs per grid and degree the maximum at $T=512$ was .01481, rounded up. No fit was used for these measurements.
