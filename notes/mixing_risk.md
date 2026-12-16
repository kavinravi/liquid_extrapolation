# The exact cost of uncertainty, length by length

15 December 2026. Continuation of [How far can a noisy experiment predict a smooth random flow?](mixing.md) · [Integer walk](mixing_spectrum.md) · [Practical uncertainty estimates](mixing_identification.md)

The limiting law does not by itself tell us what to expect at 48 commands, how much a finite ensemble costs, or whether its members should be independent. The random shear example gives a finite-length answer. In this section expectation over the fresh test word includes the starting point and terminal question. All claims concern the ideal continuous test law, before rounding.

## An exact kernel in four dimensions

Run the integer walk backwards from $K_0=e_I$. Also keep a vector $D$ of four integer counters starting at zero. Each time the frequency changes by $b$ on axis $i$, add $b$ to the counter for that axis and the current channel $c$. Thus
$$
 K_{m,i}=1_{\{I=i\}}+D_{i0}+D_{i1}.
$$
The *same* counters describe the correlation of predictions at any two parameter values. Specifically
$$
 k_m(\delta)=\mathbb E[f_{\theta,w}(X)f_{\theta+\delta,w}(X)]
 =\mathbb E\cos(D\cdot\delta).                                           \tag{1}
$$
For a complex wave, shifting the shear phase by $\delta_{ic}$ multiplies its Fourier coefficient for shift $b$ by $\exp(i b\delta_{ic})$. Averaging the common random control in the cross moment forces equal shifts on both sides of the product, just as in the power calculation. Multiplying these factors through the word proves (1) after taking the real part and integrating the terminal question. The walk probabilities are independent of the phases. Real queries can equivalently use the equal mixture of $(K,D)$ and $(-K,-D)$.

There is a much cheaper way to simulate (1) when frequencies become huge. In physical space start with $d_0=(0,0)$ and use iid copies of the scalar $Z$ in the [derivative calculation](mixing_spectrum.md#1-continuous-derivative-products) with independent axis and channel coins. The recursion
$$
 d_{t+1,j}=d_{t,j}+2\sin((d_{t,i}+\delta_{ic})/2)Z_t,
 \qquad d_{t+1,i}=d_{t,i}
$$
gives
$$
 k_m(\delta)=\tfrac12\mathbb E[\cos d_{m,1}+\cos d_{m,2}].                  \tag{2}
$$
Subtract two trajectories started together with a common word. The difference of the two shear displacements equals twice the sine of half their phase difference times the projection of $(u,v)$ along a unit vector determined by their midpoint. Conditional on both positions this projection has exactly the $Z$ law, independent of the past. The query average gives (2). No subtraction of nearly equal angles is required. The recursion can be used without reducing modulo $2\pi$. If reduced, a change of representative by $2\pi$ flips a sine sign, harmless for a symmetric $Z$.

## Conditional forecast risk

Let $\Pi$ be the actual conditional distribution of the phases given all training information. Let $Q$ be any proposed distribution independent of the test example, possibly a point or a signed combination of atoms. Denote its Fourier transform by $q(D)$ and the true posterior transform by $p(D)$. For prediction by the average under $Q$, conditional integrated MSE is exactly
$$
 1-\mathbb E_D|p(D)|^2+\mathbb E_D|q(D)-p(D)|^2 .                        \tag{3}
$$
Expand the square and apply (1) to every cross term. The first two terms give Bayes risk $R_*$ even among arbitrary predictors, since posterior averaging is the conditional mean. The last term describes precisely which errors in the inferred distribution matter for prediction. For a fixed true phase take $\Pi$ to be a point mass. For a point estimate with error $\delta$, MSE becomes $2-2k_m(\delta)$.

The prior-uniform Bayes optimum, minimized also over training designs, equals the minimax risk with randomization in each class of the main theorem. To see the group action, independently translate each of the four unknown phases. Rotate each commanded pair $(u,v)$ by the opposite transformation so its physical displacement stays unchanged. The disk constraint and the test distribution are preserved. The same rotation is applied at every appearance of that type. Training can implement it without access to any future observations. The predictor can undo the corresponding control rotation at test time with no extra streaming state. Randomize this translation uniformly once before training and keep it as fixed learned information. This turns the uniform-prior risk of any procedure into its risk at every parameter. Taking infima proves equality. The argument also preserves nonadaptivity.

An arbitrary rank-$r$ starting feature space chosen after training but before seeing the test commands has an exact posterior description. Give its linear readout full knowledge of the future word and question. The covariance of the posterior mean test function, averaged over those words and questions, is diagonal with masses
$$
 p_k^{\rm pred}=\mathbb E[1_{\{K_m=k\}}|p(D)|^2],
$$
using the symmetrized real-query law. Apply the diagonal cross calculation above and integrate over two independent posterior draws. The best average MSE in this enlarged class is one minus the sum of the $r$ largest such masses, by projection. A real basis is available by pairing sines and cosines, with equal eigenvalues in each pair. For a recurrence using only current commands this gives a lower bound. Retaining a fixed frequency region at every step generally discards additional paths.

## How many trajectories to average?

For an actual wrapped Gaussian posterior with center $\theta_0$ and covariance $C$, write $v=D^\top C D$, $u=1-e^{-v}$. Equation (3) gives the following conditional risks, averaging also over random draws from the posterior.

| Predictor | Expected squared error |
| --- | --- |
| Bayes mean | $\mathbb E u$ |
| Center trajectory | $2\mathbb E(1-e^{-v/2})$ |
| $M$ independent trajectories | $(1+1/M)\mathbb E u$ |
| $M/2$ independent opposite pairs, $M$ even | $\mathbb E u+\mathbb E u^2/M$ |

For independent samples the variance of the empirical Fourier coefficient is $(1-|p|^2)/M$. For an opposite pair the centered coefficient, up to its common phase, is $\cos(D\cdot Z)$ with $Z\sim N(0,C)$. Its variance is $(1-e^{-v})^2/2$. This proves the final row and the gain of pairing for any nontrivial posterior frequency. A finite ensemble of correct posterior draws can lose to zero when most frequencies cannot be determined.

One further improvement follows without increasing ensemble size. Define the power $P=1-\mathbb E u$ and sampling penalty $V=\mathbb E u^2/M$ for the opposite pairs. Multiply the ensemble forecast by the deterministic factor $P/(P+V)$ whenever $P+V>0$. Its MSE is
$$
 1-\frac{P^2}{P+V}.
$$
The ensemble error around the posterior mean is conditionally centered given the query and the test inputs. Expanding the scalar quadratic in its multiplier proves optimality among constant multipliers. This guarantees risk at most one with the true posterior and exact integrals. The coefficients can be computed by the two-dimensional recursion (2) with independent $\delta\sim N(0,2C)$ and $\delta\sim N(0,4C)$, because $P=\mathbb E k_m(N(0,2C))$ and $\mathbb E u^2=1-2P+\mathbb E k_m(N(0,4C))$. Here the Gaussian notation inside the expectation means an independent draw. Gaussianity is an explicit assumption for this calculation. The nonlinear regression in [the experiment](mixing_identification.md) supplies only an approximation.

## Recovering the same threshold

The norm of $D$ is at least $(\|K_m\|-1)/\sqrt2$ and at most $2m\max_t\|K_t\|$ by summing the absolute shifts. Both endpoint and maximum log radii have the same Gaussian limit on the $\sqrt m$ scale and their difference is $o_p(\sqrt m)$. Thus $\log(1+\|D\|)$ shares that limit. If all eigenvalues of $C$ are $\exp(-2b+o(\sqrt m))$, then for $(b-\lambda m)/(\nu\sqrt m)\to a$,
$$
 R_*\to1-\Phi(a),\qquad
 R_{\rm center}\to2(1-\Phi(a)).
$$
Indeed $v$ either vanishes or diverges except on a set of asymptotically negligible probability. Split a standardized interval of width $\epsilon$ around $a$ and then send $\epsilon$ to zero. This works also at infinite limits by tightness. Both finite ensembles have limiting risk $(1+1/M)(1-\Phi(a))$. This quantifies a loss from fixing the ensemble size.

There is also a direct explanation of the single-trajectory Soft estimate. For a fixed true phase and independent fresh controls, consider a predictor with estimate error $O_p(e^{-b})$ and covariance eigenvalues between $e^{-2b}m^{-C}$ and $e^{-2b}m^C$ with high probability. At the estimated state, let $J_m$ be the derivative of the final position with respect to the four estimated phases, $P$ the start derivative, and $g$ row $I$ of $J_m$. The sum of the corresponding phase columns in each channel pair is $P-I_2$. The [all-segment bounds](mixing_memory.md#a-bound-for-all-error-injections-on-the-same-path) and bounded individual phase injection give
$$
 (\|e_I^\top P\|-1)/\sqrt 2 \ \le\ \|g\|\ \le\ m^{C'}e^{S_m}
$$
with high probability. The norm of $e_I^\top P$ has the log-length limit of an ordinary derivative product because transposed shears have the same distribution and reverse order is immaterial for independent factors. Its log is at most $S_m+O(\log m)$ with high probability. After centering and scaling, both have the same limit, so their difference is $o_p(\sqrt m)$. This follows by taking any weak subsequential limit of the tight pair, whose coordinates are ordered and identically distributed. They must coincide.

Hence on paths below the growth threshold by any fixed positive multiple of $\sqrt m$, $\exp(-g^\top C g/2)\to1$ in probability and the fitted trajectory is accurate by the [tracking argument](mixing_memory.md#tracking-the-actual-error). Above it by that amount the multiplier tends to zero. Integrate the independent query phase, use bounded loss, and shrink the intermediate window. The one-trajectory damped predictor attains the same limit $1-\Phi(a)$ with **no Gaussian posterior assumption** in this final argument. This conclusion uses exact real arithmetic and regular covariance scale. The cost is carrying the two by four phase derivative. It need not match the ensemble at modest horizons.
