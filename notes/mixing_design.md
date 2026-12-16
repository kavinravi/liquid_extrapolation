# Steering a short experiment to calibrate a longer one

15 December 2026. Proof draft for the [random shear prediction problem](mixing.md). There are two channels and two unknown phases per channel. The learner may reset both angles. Only one scalar response is observed at the end of each experiment, with independent Gaussian noise. Arithmetic and commanded amplitudes in this argument are exact.

## Local amplification

Use just one channel. Write the estimation error as $\Delta=\theta-\widehat\theta$, represented by the nearest torus displacement. Start at zero. Whenever the command holds axis $i$, choose
$$
 (u,v)=(A\cos\widehat\theta_i,-A\sin\widehat\theta_i).
$$
In coordinates shifted by $\Delta$ the commands become the shears of amplitude $A$ with both phases zero. The zero vector is fixed under each such shear.

Use two experiments of length $\ell$. The first moves coordinate one, then two, alternating. The second interchanges the coordinates. Ask for $\sqrt 2$ times the sine of the last moved coordinate each time. This is allowed by taking $\gamma=-\pi/2$. Denote the vector of noiseless responses by $H_\ell(\Delta)$. In the first experiment the physical position in the original coordinates is $F^0_\ell(\Delta)-\Delta$, where $F^0_\ell$ composes the alternating unshifted shears. Define
$$
 F_0=0,\quad F_1=1,\quad F_{\ell+1}=A F_\ell+F_{\ell-1},
 \qquad F_\ell=\frac{s^\ell-(-1/s)^\ell}{s+1/s},
 \qquad s=\frac{\sqrt{A^2+4}+A}{2}.
$$
At zero the first derivative row of $H_\ell$ is $\sqrt2$ times
$$
 (F_\ell,F_{\ell+1})-
 \begin{cases}(1,0)&\ell\ {\rm odd},\\(0,1)&\ell\ {\rm even}.\end{cases}
$$
The other row is its reverse. The formula follows by adding $A$ times the held coordinate to the moving coordinate in the linearization. The smallest singular value is bounded below by $c_A s^\ell$ for all sufficiently large $\ell\ge \ell_0$, since $s>1$. The upper bound is $C_A s^\ell$.

The derivative of any one step has norm at most $s$ and its second derivative has norm at most $A$. For any word of length $\ell$, differentiating a composition twice bounds its second derivative by $A\sum_{t=0}^{\ell-1}s^{\ell-1-t}s^{2t}\le C_A s^{2\ell}$. The same bound, with another constant, holds for $H_\ell$. Thus, on $\|\Delta\|\le r_\ell=c s^{-\ell}$, the derivative of $H_\ell$ stays within $c_A s^\ell/2$ of its derivative at zero if the fixed $c>0$ is small enough. By integrating along a chord,
$$
 c'_A s^\ell\|\Delta-\Delta'\|
 \le \|H_\ell(\Delta)-H_\ell(\Delta')\|
 \le C'_A s^\ell\|\Delta-\Delta'\| .
$$
The physical position stays in a small neighborhood of the origin throughout this experiment. A lift from the torus is unambiguous.

## Choosing the next center

First take one-step readings for each phase, holding its axis with $(u,v)=(1,0)$ or $(0,1)$ and starting at zero. Observe $\sqrt2$ times the sine of the moved coordinate. Divide the two sample means by $\sqrt2$, clip to $[-\sin(1),\sin(1)]$ and apply the inverse sine. This estimates $(\sin\theta_i,\cos\theta_i)$ with error bounded by a constant times the measurement errors. Take the angle, defining an arbitrary estimate if both entries vanish. An error larger than any small fixed tolerance has probability at most $C\exp(-c'n)$ with $n$ repeats per query. All constants are independent of the unknown phases. If $L$ is bounded, just this step gives the required rate with a different fixed constant.

For $L\ge\ell_0$ devote at most half the labels to initialization and all intermediate lengths $\ell_0,\ldots,L-1$, sharing this budget evenly up to rounding among scalar queries. The number of repeats per query is at least a fixed multiple of $N/(L+1)$ for large $N$. With probability tending to one both channel estimates start within $r_{\ell_0}$. Given a center within $r_\ell$, take the two sample means above and find the nearest response $H_\ell(d)$ with $\|d\|\le r_\ell$. A minimizer exists by compactness. Add $d$ to the center. The new error is bounded by $2\|\text{mean noise}\|/(c'_A s^\ell)$, because the true error was feasible. Thus leaving the next ball has conditional probability at most $C\exp(-c'' N/(L+1))$.

A union bound over the two channels and all intermediate lengths tends to zero under $N/(L\log(L+2))\to\infty$. At length $L$ split the remaining budget evenly among the four final scalar queries. Consequently
$$
 \|\widehat\theta-\theta\|=O_p(s^{-L}/\sqrt N)
$$
uniformly in the four phases. No observation is repeated from an earlier center at a later length. The argument amplifies the *residual* error at each stage. A large derivative at an isolated phase would by itself give no such global guarantee.

## Why a fixed list loses an exponential factor

We show that some $\kappa>0$ depending only on $A$ satisfies
$$
 \int_{\mathbb T^2}\|DF_w(x)\|^2\,dx
 \le C (s e^{-\kappa})^{2\ell}                                      \tag{1}
$$
for every deterministic word of length $\ell$, including arbitrary prescribed phases and controls in the disk. Here and below $dx$ is probability measure. A fixed training list can use many different words, resets and query angles. Each has to satisfy (1). The proof uses the special form of these shears and an elementary bound on lengths of curves. It supplies no practically sharp value for $\kappa$.

### How many paths nearly maximize stretching?

Call a trajectory exceptional if $\|DF_w(x)\|\ge s^{(1-\epsilon)\ell}$. At a good time the one-step derivative has norm at least $s e^{-\delta}$. Otherwise the time is bad. At most $\epsilon\ell\log(s)/\delta$ times are bad on an exceptional trajectory. Two consecutive commands holding the same axis have combined derivative norm at most $s(2A)<s(A)^2$, where $s(a)=(\sqrt{a^2+4}+a)/2$. Select disjoint such pairs greedily, obtaining at least half their total number. Submultiplicativity shows that the number of consecutive pairs with the same axis is at most $2\epsilon\ell\log(s)/\log(s^2/s(2A))$ whenever an exceptional trajectory exists.

At any good time the absolute derivative of the displacement is at least $A-C_A\delta$, by the formula for the norm of a shear. Thus the held angle is within $C_A\sqrt\delta$ of one of two prescribed derivative extrema, separated by $\pi$. The displacement itself has magnitude at most $C_A\sqrt\delta$, since the sum of its square and the squared derivative is $u^2+v^2\le A^2$. A zero-amplitude command cannot be good for small $\delta$.

Index positions just *before* each command from $0$ to $\ell-1$ and include the final position at time $\ell$. Whenever consecutive commands are good and alternate axes, both current angles are constrained. One is near a prescribed extremum now and the other near a prescribed extremum at the next time, with an intervening movement of at most $C_A\sqrt\delta$. The position is thus in one of four small boxes. Fix a small size $h$, then choose $\delta$ sufficiently small that all boxes have diameter at most $h$. Along a consecutive run of such constraints, specifying the first box determines all the others if the trajectory exists. A displacement of size $O_A(\sqrt\delta)$ from a box can meet at most one of the next boxes, whose centers differ by at least $\pi$ in one angle.

At most $\beta\ell+2$ positions remain unconstrained, where $\beta=C_{A,\delta}\epsilon$. Cover them by a fixed grid of at most $C h^{-2}$ closed boxes of diameter at most $h$. Each run of constraints has at most four initial choices. Therefore all exceptional paths are covered by itineraries of one box at each time, whose number is at most
$$
 \exp\!\left(\big[H(\beta)+\beta\log(C' h^{-2})+o(1)\big]\ell\right),
 \qquad H(p)=-p\log p-(1-p)\log(1-p)
$$
for fixed $\beta<1/2$. This follows by summing the binomial coefficients for the possible unconstrained positions. For any fixed small $h$, the exponent can be taken arbitrarily small by taking $\delta$ as above and then $\epsilon$ sufficiently small.

### A length bound for one itinerary

Choose a large fixed block length $b$. We bound the integral of $\|DF_w e_i\|$ over the starts in any one itinerary, for either coordinate direction. Start on a horizontal or vertical circle, splitting into $O(1/h)$ intervals parametrized on $[0,1]$. For each curve keep the bounds $\|y'\|_\infty,\|y''\|_\infty\le C_0 h$ with an absolute $C_0\ge4$. They hold initially. We can ignore intermediate box restrictions inside each block, imposing only the restriction at the block end.

Compose such a curve with the next $b$ maps. Its length is at most $s^b C_0 h$, and its second derivative is bounded by
$$
 s^b C_0 h+C_A s^{2b}(C_0 h)^2\le 2s^b C_0 h
$$
if $h$ is sufficiently small after fixing $b$. Take $s^b C_0 h<1$ as well. The lifted curve can meet at most one periodic copy of the required end box. Subdivide the parameter into $\lceil\sqrt{2C_0}\,s^{b/2}\rceil$ equal pieces. On each piece rescaled to $[0,1]$ the second derivative is bounded by $h$. Keep the interval from the first to the last hit of the closed box within that piece, if any. Singletons have zero length. Rescale again to $[0,1]$. The secant has norm at most $h$, so the derivative everywhere is at most $2h$ by the second derivative bound. This restores both bounds. The retained intervals may contain points outside the itinerary, which only enlarges an upper bound. Their interiors are disjoint in the original parameter.

Take $b$ large enough that the number of pieces per block is at most $s^{.65b}$. A final partial block costs a bounded factor. Summing the final lengths on the retained pieces bounds the integral along the original circle by $C s^{.65\ell}$. Integrate over the transverse starting coordinate and add the two bounds to control the integral of the operator norm over that itinerary.

### Averaging over the unknown phases

Take $h$ as in the curve argument, then choose $\delta,\epsilon$ with $\epsilon<.05$ so that the itinerary count is at most $C s^{.1\ell}$. On the exceptional set the integral of the derivative norm is at most $C s^{.75\ell}$. Its measure is at most $C s^{-(.25-\epsilon)\ell}$. Bound the squared norm there by $s^{2\ell}$ and off it by $s^{2(1-\epsilon)\ell}$. This proves (1) for some $\kappa>0$, which may be reduced to keep $\log s-\kappa>\lambda$.

Under the common translation prior in the [training lower bound](mixing.md#from-growth-to-risk), the gradient of a terminal scalar with respect to the unknown translation has norm at most $\sqrt2(\|DF_w(X+\eta)\|+1)$. For any fixed design, condition on its independent random tape. Averaging over $\eta$ makes $X+\eta$ uniform for each chosen reset. Thus (1) bounds the total expected squared score by $C N(s e^{-\kappa})^{2L}$. The argument still works with arbitrary fixed relative phases between the channels. An adaptive list can correlate its next derivative maxima with the posterior. The averaging step above would then fail, as the constructive procedure illustrates.
