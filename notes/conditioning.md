# Exact clock identification can be arbitrarily ill-conditioned

The [endpoint result](transport.md) is about exact maps. The [scalar-output result](realization.md) adds rank and excitation assumptions. Here are two different ways in which replacing exact observations with accurate predictions can go wrong. Use ticks in units of 1/32 of the nominal time. Training commands last 31 or 33 ticks. A new command lasts 48 ticks, or 1.5 nominal intervals. Each drive lies in [−1,1].

## One extra fitted coordinate

Suppose a good predictor has one redundant scalar coordinate $z$ with additive output $z$ and zero initial value. For $0<q<1$, let $z$ relax toward $qu$ under a constant drive $u$. Give the two fitted maps retentions $q$ and $q^2$ for 31 and 33 ticks respectively. These are both strict contractions, they commute for a fixed drive, and the scalar always stays in [−q,q] on the training grid, including for arbitrarily long words. The complete prediction changes by at most $q$ there. With a first-coordinate readout, mixing the visible coordinate with this scalar by one fixed similarity transform gives the same example.

But the signed rule for 48 ticks uses nine forward 31-tick updates and seven inverse 33-tick updates. Its retention is $q^9(q^2)^{-7}=q^{-5}$. One unit drive from zero adds $q(1-q^{-5})$ to the prediction. **Training error goes to zero and the absolute test error goes to infinity.** The effect is independent of interleaving in this example. Even checking that the two positive routes to $31\cdot33$ agree approximately is insufficient. Their discrepancy in retention is $|q^{33}-q^{62}|$, which tends to zero. The example violates the exact common-clock relation. It addresses the fitted class of unconstrained discrete transitions.

## Two genuine continuous systems

An instability remains under a common continuous clock when the state is hidden. Compare the identically zero response to a four-dimensional linear system consisting of two independent planar modes. Let $0<q<1$, with damping $q^t$ per mode after $t$ ticks. Let both modes rotate around $(Bu,0)$ and expose only the difference of their first coordinates. Take

$$
\omega_1=\pi(1/31+1/33),\qquad \omega_2=\pi(1/31-1/33).
$$

Each mode contracts Euclidean distance, is invertible for finite $t$, and is a genuine flow for every fixed command. With unit drive from zero the visible response up to sign is

$$
g(t)=B q^t[\cos(\omega_1t)-\cos(\omega_2t)]
=-2 B q^t\sin(\pi t/31)\sin(\pi t/33).
$$

Thus $g$ vanishes at 0, 31 and 33, and at all integer multiples of either sample length. By superposition, each command change adds its drive difference times $g$ evaluated at the elapsed time since that change. At any endpoint of any training word, each nonzero term is at least **64** ticks old. The only smaller positive sums are 31, 33 and 62. Each drive difference has magnitude at most two. Ages differ by at least 31. Hence the entire visible response is bounded by $4 B q^{64}/(1-q^{31})$ uniformly in the length and choice of training word.

At 48 ticks the response to a unit drive is $c B q^{48}$ in magnitude, with $c=2|\sin(48\pi/31)\sin(48\pi/33)|>0$. This gives two useful regimes.

* With $B=1$ even the ratio of that test discrepancy to the worst training discrepancy grows without bound. The class has bounded centers, but no uniform linear error bound. In fact no uniform Hölder exponent strictly larger than $48/64$ works on this family.
* With $B=q^{-55}$ the worst training discrepancy vanishes and the 48-tick discrepancy diverges. This second limit allows unbounded hidden forcing and damping rates. It does not establish divergence under a uniform physical bound on both.

Given adversarial measurement tolerance half of the first discrepancy bound, the midpoint training observations are compatible with both systems. Any common prediction must miss one of them by at least half the test discrepancy. This is a deterministic robustness limitation. It is separate from distributional claims about mean errors of fitted networks. The same four hidden coordinates can be appended to any other system with additive readout.

The [numerical checks](../tests/test_balancing.py) exercise both constructions. In particular, contraction and exact composition alone cannot replace quantitative assumptions about what is visible, how strong the input is and how quickly the hidden state decays.
