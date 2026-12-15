# Testing which feature maps learn nonlinear evidence

15 December 2026 UTC. On the [one-seed development test](harmonic_pilot.md), the trigonometric table obtained .054 Weak error on Wave versus .290 for the original Stein table. Multiplying the first Stein layer by six and shrinking the readout brought the error to .076. On Radial, trigonometric features at .089 trailed the original Stein table at .025. Test all 16 arms on fresh training and evaluation banks. Add two new systems with identical switching, duration, noise scaling and gain settings. Under pure noise, the Local score has a positive projection on $uv$ and the polynomial score has zero projection.

## New systems

In each, with $a=g_j\sqrt h$, use the conditional density relative to pure noise
$$
 1+\theta\tanh(a\psi(u,v)).
$$
The score is odd in either individual coordinate. Hence each marginal is pure noise even conditional on the hidden sign, and the density integrates to one. The half log likelihood ratio is exactly $a\psi(u,v)$. Sample the absolute first coordinate and the second under pure noise and choose the sign of the first with the corresponding logistic probability.

* **Local.** Independent standard Gaussian coordinates under pure noise. Set $\psi=5^{3/2}uv\,e^{-u^2-v^2}$. Its squared norm is one since $\mathbb E[U^2 e^{-2U^2}]=5^{-3/2}$ for a standard normal. Large absolute observations are weak evidence here.
* **Poly.** Independent uniform coordinates in the square. Use $\psi=7P_3(u)P_3(v)$ for the Legendre polynomial $P_3(t)=(5t^3-3t)/2$. Its squared norm is one by orthogonality, and it is orthogonal to each polynomial of total degree below six.

Retain Wave and Radial as the two development laws. Use fresh random streams for Local and Poly. All these systems share the same sign dynamics. Assess the ability to **fit** a new observation law given training data from that law. This design does not test zero-shot transfer between laws.

## Comparisons and scope

Keep the pilot models, training, centering and numerical settings. The Poly task uses the uniform Stein operator and characteristic function. This choice is supplied, as it is on Wave. For [16 seeds](../configs/harmonic_replication.json) use NumPy default_rng(1801489), repeatedly drawing 16 distinct numbers without replacement from 28100 through 29099 until the same allocation criteria as in the [previous replication](feature_replication.md) hold. The first satisfactory draw is 7,619. No training or evaluation scores enter the balancing. Use all 1,024 fits, verify inputs and training labels, replay every checkpoint, score the sign loss and posterior error on each test and check centered score statistics with 192 and 144 Hermite nodes per axis or 128 and 96 Legendre nodes per axis. The quadrature check is descriptive. Preserve the fitted observation maps and the same post-training centering check for Raw and for any free intercept.

Use 30 directed pairs per system.

1. Trigonometric Feedback table (Cosine) against all other arms (15).
2. Large Stein table against the original Stein table, Large Raw and the large free-intercept version (3).
3. Original Stein table against original Raw table, free-intercept version and original late Stein (3).
4. Late Cosine against late Large Stein, late Stein and late Raw (3).
5. Late Large Stein against late Stein and late Raw (2).
6. Large Raw table against original Raw table. Large free Stein against original free Stein (2).
7. Fixed Cosine table against linear Cosine table and original Stein table (2).

Use the [same criteria as in the measurement timing comparison](innovation_replication.md#planned-comparisons) for a Weak win and a larger advantage than on ID. Adjust jointly with Holm for 240 tests including the differences of benefits. Require first attempts and both models meeting ID for all 16 seeds, with probability one for ineligible tests. Use terminal posterior RMSE paired by seed. Also report ID qualification and terminal ID RMSE for all arms. Failure to learn Poly or Local is an adverse result. Wave and Radial test replication on familiar laws and will be reported separately.

## Resource accounting

This is the second stage of the four GPU-worker hours allocated to the [raw-observation follow-up](feature_replication.md#resources). The first stage occupied 4,293 GPU-worker seconds for fit spans and at most 588 for replay, with additional preflight and startup. Allow a further 28 minutes per card to fit and seven for replay with a preflight before launch. Use the same hardware and competition checks. Stay within the earlier combined ceilings of 15 GiB additional scratch and 10 GiB compressed. All local work has GPUs hidden.
