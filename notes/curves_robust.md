# The same forecast boundary for sensitivity and input errors

16 December 2026 UTC. Provisional theorem extending [unknown smooth velocities](curves.md). The forecast must be sensitive to fine details of the path to earn a small error. However, sensitivity only needs to be large where the path is still predictable. A fixed number of extra recurrent variables suffices to impose a global sensitivity budget while attaining the entire risk curve.

## Two operational restrictions

Keep the two angles, balanced wiring, independent test words, adaptive training and unknown velocity laws of the preceding theorem. Take the maximum of the following input distances with the command types and queried coordinate held fixed.

* Distance on the initial flat torus.
* Euclidean difference in each individual command vector.
* Circular distance in the final query angle.

Let $z$ denote this continuous input, $f(z)$ the correct scalar and $G$ the trained predictor, suppressing the discrete inputs. Given $0\le\delta\le1$, use the risk
$$
 \mathbb E\sup_{d(\tilde z,z)\le\delta}|G(\tilde z)-f(z)|^2 .
$$
Perturbed controls must stay in the same closed ball. The perturbation can see everything, including the answer, fitted model and entire future. Training still uses the stated independent output noise. Also consider a deterministic constraint $\operatorname{Lip}(G)\le D$ in this same metric on every fixed discrete sequence and every training outcome. Take $D\ge1$, including infinity. All rates below concern the nontrivial scaling near exponentially small $\delta$ or exponentially large $D$.

**Claim.** With the convention $\log(1/0)=+\infty$, use the following effective precision in the [normal limit](curves.md#proposed-minimax-result).

| Prediction resource | Precision |
| --- | --- |
| Global Lipschitz bound | $\min\{b_{\rm law},\log D,\log(1/\delta)\}$ |
| $B$ persistent bits | $\min\{b_{\rm law},B\log(2)/2,\log(1/\delta)\}$ |
| Affine streaming state of dimension $r$ with affine output | $\min\{b_{\rm law},(\log r)/2,\log(1/\delta)\}$ |

In each row, if $(b-\lambda m)/(\nu\sqrt m)\to a$, minimax risk tends to $1-\Phi(a)$. In the first row the upper bound uses only a constant number of real state coordinates in addition to the learned function tables. In the last two rows there is no simultaneous Lipschitz constraint. A nonconstant predictor from a finite state to a real output need not act continuously on the initial angles. The input noise bound remains sharp even if only the start or only the first pulse can be disturbed. With the laws and wiring revealed, simply drop $b_{\rm law}$ from each row.

## Necessary precision

The zero perturbation gives all the preceding lower bounds. For the new ones take the known unit sine and cosine law. Its Fourier energy, averaged over the test word and query, is the distribution of the [integer walk](mixing_spectrum.md#2-a-walk-on-the-integer-lattice) $K_m$.

With the Lipschitz constraint the output's weak gradient in the two starting angles has norm at most $D$ almost everywhere. By [the high-frequency tail estimate](mixing_memory.md#a-second-obstruction-for-smooth-predictors), error is at least
$$
 (\sqrt{\Pr(\|K_m\|>R)}-D/R)_+^2 .
$$
Take $R=D\exp(m^{1/4})$. This proves the sensitivity lower bound, also for a bound on the root mean square $L^2$ gradient.

For reset errors perturb the input by $\delta$ times an independent uniform vector on the unit disk, modulo $2\pi$. Under the uniform start this variable is independent of the observed, perturbed start. The optimal conditional mean is convolution by this disk law. Its expected squared norm is
$$
 \mathbb E\left|\widehat{\mu}(\delta K_m)\right|^2
$$
with $\widehat{\mu}$ the disk characteristic function. This tends to $\Phi(a_\delta)$ whenever $(\log(1/\delta)-\lambda m)/(\nu\sqrt m)\to a_\delta$, by continuity at zero, decay at infinity and the growth limit. The target power is one. The worst perturbation costs at least this randomized risk. If $\delta$ is large one may always use the smaller radius $\min(\delta,1/m)$, without changing this limit. The same argument applies to a fixed isotropic Gaussian reset error scaled by $\delta$ for the stochastic version.

### If just one command is uncertain

One can instead perturb only the first continuous control by $\delta' V$ with $\delta'=\min(\delta,1/m)$ and $V$ uniform on the five-dimensional unit ball. Keep it unchanged if it would leave the allowed ball. The probability of that correction tends to zero because the unperturbed amplitude has no mass at the boundary. In the uncorrected experiment write $\tilde u=u+\delta' V$. The joint density of $\tilde u,V$ is $p(\tilde u-\delta' V)q(V)$ with $p$ the actual projected sphere density and $q$ the ball density. Its $L^1$ distance from $p(\tilde u)q(V)$ tends to zero by translation continuity and bounded convergence. Hence we may analyze a surrogate with an independent observed control of density $p$ and a true control $\tilde u-\delta' V$ in the equation for the target. The same shear formula extends to these slightly larger controls. The difference in optimal risks is $o(1)$ because the target is bounded and any forecast can be clipped to its range.

At each fixed observed first control, the nominal state after that step is uniform. The actual state differs only in the moved coordinate $j$ by a projection of $-\delta' V$ on the unit field at the held angle. Given the nominal state, this scalar has a fixed distribution. The suffix is independent. The conditional mean now smooths the suffix function in coordinate $j$ alone. Its explained power is
$$
 \mathbb E |\widehat{\mu}_1(\delta'(K_{m-1})_j)|^2 ,
$$
with $\mu_1$ the one-dimensional projection law. The logarithm of $1+|(K_{m-1})_j|$ has the same central limit as the log radius. Indeed condition on the number of trailing steps since that frequency coordinate was last changed. These counts have a geometric tail. For each fixed count apply the [single forced step argument](curves_lower.md#4-evaluating-the-residual-correlation) after the earlier independent steps. The remaining steps keep this coordinate fixed. This proves the same lower bound. All lower bounds combine by taking a maximum along subsequences where the individual normalized budgets have limits.

## A uniformly Lipschitz recurrent predictor

We first give the construction with an exact fitted law in the admissible class. This is permissible even under measurement noise. Given a uniformly accurate curve estimator, choose its closest candidate from a deterministic finite uniform net of the class at resolution $e^{-(\lambda+2)m}$. The net exists by equicontinuity and boundedness, and minimization with a fixed tie rule is measurable. The projection increases uniform error by at most a factor of two plus that resolution. On bad training events choose any admissible balanced fallback. This construction bounds an infimum. A practical alternative below avoids searching the net.

Use the fitted law to propagate a continuous state. Let $P_{i:j}$ be the product of state derivatives from just after step $i$ through step $j$, including the identity for $i=j$. Set
$$
 Q^2=\sum_{0\le a\le b'\le c\le d\le m}
        \|P_{a:b'}\|_F^2 \|P_{c:d}\|_F^2 .
$$
This statistic measures products of gains on **two disjoint intervals**, allowing gaps and empty intervals. It controls the sensitivity both of the forecast and of the accept/reject mechanism.

**Fixed real memory.** Let $M_t$ be the current Jacobian. Starting with $U_0=I$, $u_0=2$, $V_0=2I$, $v_0=4$, compute
$$
 U_t=I+M_t U_{t-1} M_t^\top,\quad u_t=u_{t-1}+\operatorname{tr}U_t,
$$
$$
 V_t=u_t I+M_t V_{t-1} M_t^\top,\quad v_t=v_{t-1}+\operatorname{tr}V_t .
$$
The trace of $U_t$ sums energies of intervals ending at $t$. Thus $u_t$ sums over all possible first intervals through $t$. The new $u_t I$ counts a second interval starting at $t$, with the previous term carrying earlier second intervals forward. This proves $v_m=Q^2$. The state uses two angles, two symmetric two-by-two matrices and two scalars. The count assumes arbitrary real precision.

**Derivative of the statistic.** Along an input segment of unit speed in the maximum metric, using shortest circular lifts, the state variation just before $t$ is bounded by
$$
 C(m+1)\max_{0\le i\le t-1}\|P_{i:t-1}\|_F .
$$
This is the sum of the start perturbation and the injected control perturbations. The same bound up to a constant holds almost everywhere for the variation of $M_t$ since the field has bounded Lipschitz derivative. The products are absolutely continuous on the segment. Differentiate a single summand's square root $p=\|P_{a:b'}\|_F\|P_{c:d}\|_F$. A contribution from the first interval at $t$ is bounded by $C(m+1)$ times a product of four interval norms, on
$$
 (a,t-1),\quad (t,b'),\quad (i,t-1),\quad(c,d),
$$
where $i\le t-1$ maximizes the preceding bound and the endpoints use the $P$ convention. Pair the first two, and the last two. Each pair is disjoint and costs at most $Q$. For a contribution at $t$ on the second interval the four intervals are
$$
 (a,b'),\quad (c,t-1),\quad (i,t-1),\quad(t,d).
$$
The same pairing works. Therefore $|p'|\le C(m+1)^2 Q^2$. Taking the Euclidean norm over the at most $(m+1)^4$ products gives
$$
 |Q'|\le C(m+1)^4 Q^2.
$$
The forecast itself is bounded by $\sqrt2$ and has derivative bounded by $C(m+1)Q$. These bounds also hold along paths crossing nonsmooth points by absolute continuity and the Lipschitz bound on the field derivative.

**Cutoff.** Cap $b$ in the table at $(\lambda+1)m$. For $a>-\infty$ put $T=e^{b-m^{1/4}}$. Multiply the plug-in forecast by a cutoff which equals one up to $Q=T$, decreases linearly to zero at $2T$ and remains zero. The calculation above bounds the global Lipschitz constant by $C(m+1)^4 T$, no matter which of the admissible curves was fitted. For large $m$ it is at most $D$. More importantly, all allowed perturbations change the output by at most $C(m+1)^4 e^{-m^{1/4}}=o(1)$. For insufficient budgets or $a=-\infty$ simply use zero.

**Why little is lost.** On a nominal test path write $S_t$ for log growth along the auxiliary random direction of the [tracking proof](mixing_memory.md#a-bound-for-all-error-injections-on-the-same-path). In addition to the segment bounds there, with probability tending to one
$$
 \max_{i\le j}(S_i-S_j)\le C\log(m+1).
$$
Indeed the negative exponential moment gives $\Pr(S_i-S_j>u)\le e^{-\alpha u}\rho^{j-i}$ for some $\alpha>0,\rho<1$. Sum over intervals. Consequently
$$
 e^{S_m}\le Q\le (m+1)^{C'}e^{S_m}.
$$
For the upper bound use $S_{b'}-S_a+S_d-S_c\le S_m+O(\log m)$ on any pair. The cutoff equals one when $S_m<b-2m^{1/4}$ on this event. The tracking proof makes the forecast error vanish there. When $S_m>b$ the output vanishes. The strip between these events has probability $o(1)$ by the continuous normal limit. The high-growth event is independent of the terminal query phase. Thus the risk tends to the claimed limit on nominal inputs, and the uniform bound on output change proves the adversarial upper bound.

## A streaming predictor with a bit limit

A discontinuous finite-state update needs a different protection against deliberate perturbations. Keep the [rounded angles and normalized derivative product](mixing_memory.md#storing-the-derivative-in-logarithmically-many-bits) with its $O(\log m)$ auxiliary bits. Use the estimated admissible curves. Stop permanently and predict zero if at **any** time the log Frobenius estimate exceeds $b-m^{1/4}$. Include the one stop flag in the bit accounting.

For the proof follow a nominal unrounded path with the fitted law and the unperturbed inputs. Draw the auxiliary direction as before. Use the high probability events for training, segment growth and drawdowns. Stop the **analysis** at the first $t$ with $S_t\ge b-\tfrac12 m^{1/4}$, or at $m$ if no such time exists. Bounded log increments give
$$
 \max_{i\le t}S_i\le b-\tfrac12 m^{1/4}+O(1).
$$
Up to this time, compare the nominal fitted path with each perturbed rounded path, continuing through would-be stops for the comparison. The proof of the quadratic tracking bound applies on this entire prefix using the nominal derivatives, with per-step perturbation at most $\operatorname{poly}(m)e^{-b}$ from the input change and rounding. It also applies to the true unperturbed path by the field error. Both deviations are at most $\operatorname{poly}(m)e^{-m^{1/4}/2}$, uniformly over allowed perturbations. The difference in derivative matrices from those on the nominal path is of this same order. For any fixed mesh exponent it is smaller than the rounding mesh eventually. The normalized product proof absorbs this additional relative update error. Uniformly through $t$ the estimated log norm on the disturbed path agrees with the nominal log Frobenius norm up to $o(1)$.

If $S_m>b$ the analysis threshold must have been crossed. There the nominal log norm is at least $S_t$, so every disturbed version returns zero, including those stopped earlier. If $S_m<b-2m^{1/4}$ the upper drawdown and segment estimates give log norms below $b-m^{1/4}-1$ throughout, hence no stop occurs and all disturbed forecasts are accurate. The middle strip again has probability tending to zero. This proves the finite-bit upper bound, and the encoding by one basis vector per finite state gives the affine-state bound with the earlier logarithmic bookkeeping cost.

## Avoiding a search over admissible curves

For the Lipschitz result one may instead smooth the piecewise estimator by convolution with a symmetric nonnegative compactly supported twice continuously differentiable kernel of mass one and small width $h$. If the original uniform error bound is $\rho_m=\operatorname{poly}(m)e^{-b_*}$, choose $h=\sqrt{\rho_m}$ with $b_*=\min(b_{\rm law},(\lambda+1)m)$. Relative to the true field the resulting value and derivative errors are $O(\rho_m+h^2)$ and $O(\rho_m/h+h)$. The derivative Lipschitz constant is at most $H+C\rho_m/h^2$. These facts follow by differentiating the kernel on the error term and applying Taylor's formula to the true field. Reject estimates that violate the resulting deterministic upper bounds on norm, derivative norm or derivative Lipschitz constant, with constants chosen to include the good event. For a piecewise polynomial kernel and piecewise polynomial estimate the checks reduce to extrema of finitely many explicit polynomials.

On the good event the smoothed derivative length differs from one by $O(h)$. Along the fitted path replace its tangent by its unit direction for analysis only. The reference shears therefore have the exact independent law. Actual shear errors are $O(h)$ uniformly. To see that **all** segment products still obey the necessary upper bounds, expand a perturbed segment from $(i,j)$ as nominal plus its single-step matrix errors between a nominal suffix and a perturbed prefix. Taking $W=\max_{i\le j} e^{S_i-S_j}\|\widetilde P_{i:j}\|_F$ gives $W\le C m^C+C m^{C+1}h W$ by the reference segment bounds. Hence $W\le 2 C m^C$ and the corresponding normalized differences are exponentially small. The lower estimate on $Q$ changes by at most a $1+o(1)$ factor. For tracking, use those reference derivatives and absorb the additional $O(h\|d_t\|)$ term by $h\|d_t\|\le(h^2+\|d_t\|^2)/2$. This supplies the same proof with the smoothed field. These alternatives concern implementability of the rate, without a claim of practical constants.
