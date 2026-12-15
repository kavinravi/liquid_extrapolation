# The power on the clock can decide whether feedback works

15 December 2026 UTC. In the [sign experiment](evidence.md) the size of the log likelihood increment scales with the square root of the step duration. Is an exponent close to one half good enough? Here is a distinction between forgetting too much and retaining pure noise, and a sample size bound when one must learn this exponent on short records.

## Fixed laws, changing the update

Let the true law have $X_i=g\theta_i/\sqrt n+Z_i$, $g>0$, independent standard Gaussian $Z_i$ and the [usual independent flips](evidence.md#experiment) at rate parameter $\kappa$. Use a scalar posterior update, allowing its gain and rate to be wrong,
$$
 U_0=0,\qquad x_i=U_{i-1}+v_n X_i/\sqrt n,\qquad
 H_i=\tanh x_i,\qquad U_i=\phi_i(x_i),\quad
 \phi_i(x)=\operatorname{atanh}(e^{-r_i/n}\tanh x).
$$
This changes coordinates and places the transition after the observation. Use $H_n$ as output, omitting the final transition. Rates are deterministic and bounded below by a fixed $r_*>0$. Thus the fitted update forgets, even in the case of a fixed true sign. With $r_i=\kappa>0$ and $v_n=g$ this is exactly the optimal posterior $F$.

* If $|v_n|\to0$, then $H_n\to0$ in mean square.
* If $|v_n|\to\infty$, the distribution of $H_n$ conditional on **any** latent path approaches that obtained from a short suffix of independent pure noise started from zero, in expected absolute distance under a coupling. Its correlation with the final sign tends to zero. Its power need not vanish.
* The same loss of correlation holds for any fixed finite vector of these channels sharing the same inputs, if each of their gain magnitudes tends to either zero or infinity and the readout is uniformly Lipschitz. One can include deterministic residual inputs. Exogenous choices can first be conditioned on if the hypotheses hold and the induced errors tend to zero in mean.

The scale $v_n=g(nh_0)^{1/2-p}$ results from replacing $\sqrt h$ by $\sqrt{h_0}(h/h_0)^p$ with $h=1/n$. Every **fixed** $p\ne1/2$ eventually loses the signal under the positive fitted rate condition. When the fitted rate is zero, a growing scale can still produce a useful sign of the sum. The lower bound on the rate is essential to the large-gain conclusion.

### Why amplification can erase evidence

The small-gain assertion follows from the [running sum bound](evidence.md#bounds-on-the-recursion). In fact, the largest state magnitude before the final hyperbolic tangent is bounded by twice the largest absolute cumulative input, whose second moment conditional on any path is $O(v_n^2)$.

For the large-gain assertion put $u=|v_n|$ and take $u$ large. A useful inequality holds for each transition on the whole real line,
$$
 0<\phi_i'(x)\le \exp(-2|x-\phi_i(x)|).
$$
With $T=(1-e^{-r_i/n})/(1+e^{-r_i/n})$, the derivative is $(1-T^2)/[(1+Te^{2x})(1+Te^{-2x})]$. The right side equals $(1+Te^{-2|x|})/(1+Te^{2|x|})$. The final derivative satisfies $\tanh'(x)\le4e^{-2|x|}$. In a suffix of $m$ observations, write $z$ for the initial transitioned state and $S$ for the sum of the $m$ scaled readings. By the chain rule and the triangle inequality,
$$
 0\le\frac{\partial H_n}{\partial z}
 \le 4\exp\left(-2\left|\sum_{i=n-m+1}^{n-1}(x_i-\phi_i(x_i))+x_n\right|\right)
 = 4 e^{-2|z+S|}.
$$
The sum telescopes even with different transition rates.

Take $m=\lceil n/u\rceil$ and use a preceding segment of $l=\lceil n/u^2\rceil$ observations. For large $u,n$ both fit. We first verify $\mathbb E|U_{n-m}|\le C(1+\log u)$, uniformly in the latent path. With zero input in this preceding segment the transitions compose, giving an absolute bound $\operatorname{atanh}(e^{-r_*l/n})\le C+\log u$. If $u>\sqrt n$, the last single transition alone gives this bound for any input. Otherwise compare with the zero-input segment starting from the same state. Propagate each input difference through the subsequent derivatives or difference quotients in $[0,1]$. For the fixed final index their products increase with the entering index. Summation by parts gives a deviation bounded by twice the maximum absolute cumulative input on these $l$ steps. The noise contribution has total variance $u^2 l/n\le 2$, and total absolute drift at most $gu l/n\le 2g$. The expectation bound follows by the Gaussian maximal inequality.

Conditional on the path and the preceding state, the final sum $S$ has a Gaussian density bounded by $1/(\sqrt{2\pi}\,u\sqrt{m/n})$. Integrating the derivative first over $S$ and then along the segment from zero to $U_{n-m}$ bounds the expected change caused by discarding the past by
$$
 \frac{C(1+\log u)}{u\sqrt{m/n}} \le \frac{C(1+\log u)}{\sqrt u}.
$$
The remaining suffix has total variation distance from pure noise at most $g\sqrt{m/n}/2$ by the Gaussian relative entropy and Pinsker's inequality. Under a maximal coupling, both answers are bounded by one. The two errors thus tend to zero.

For a fixed number of channels use the longest of the required suffixes in the pure-noise coupling, resetting each large-gain channel at its own chosen position. Approximate small-gain channels by zero. The noise-only vector has a distribution independent of the latent path. The Lipschitz condition bounds the error of the readout by a constant times the sum of the coupling errors. This proves the vector statement.

### Consequence for a fitted Transformer

Give a [late-input model](innovation_pilot.md) one constant sensor ID and equal durations. Both attention modules see identical tokens at every position. Each row of normalized attention sums to one, so the context is identical at every position and agrees with a **single-token** context in exact arithmetic. Its dependence on $h$ near zero is smooth, since LayerNorm has a positive regularizer and all the other context maps are smooth. This argument works with deterministic relative attention biases and the causal mask. It uses the exclusion of the numerical readings from the context.

Every fixed fitted channel in the [power intervention](innovation_replication.md) has a positive lower rate on this compact duration range. Its gain $b(h)$ either tends to a nonzero number or is $O(h)$. The effective gain in our recursion is $b(1/n)(nh_0)^{1/2-p}$. In the second case this goes to zero for $p>-1/2$, including the entire open range of the learned power. In the first case it goes to zero or diverges for any fixed $p\ne1/2$. The final normalized residual head is uniformly Lipschitz. Thus for this architecture, fixed weights, this **constant sensor** test and $p\ne1/2$, the sign correlation tends to zero. The optimal predictor has nonzero signal for a nonzero sensor. Negating the readings reduces a negative gain to a positive one. This is a statement about a particular extra test. Variable keys with histories that depend on the readings would require different arguments. The rate constants can also make the limiting behavior very slow.

## How accurately must the power be known?

Now use the true positive transition rate $r_i=\kappa>0$ and the true $g$ at the calibration step $h_0>0$. Let $F_n(v)$ denote the answer for effective gain $v$. Under the true gain $g$, uniformly for any exponent $p$ and all sufficiently large $n$,
$$
 \boxed{\quad
 \mathbb E_g\left[\left(F_n(g(nh_0)^{1/2-p})-F_n(g)\right)^2\right]
 \asymp\min\{1,(p-1/2)^2\log^2(nh_0)\}.\quad}
$$
The constants can depend on $g,\kappa$. Here and below the expectation is of the squared difference. For any fixed small target tolerance, an exponent error of order $\epsilon$ permits a length multiplier exponential in $1/\epsilon$. This is a requirement for a particular deployment rule with the gain fixed at one step size.

### Separation in gain

On any fixed compact interval $0\le v\le C$ the answer is Lipschitz in $v$ with random constant $2\max_j|S_j|$, $S_j=n^{-1/2}\sum_{i\le j}X_i$. Use the same summation by parts as above. This constant has bounded second moment under the standard Gaussian reference $Q$ on the readings or any bounded true gain. There is a matching uniform lower bound
$$
 \mathbb E_Q (F_n(v)-F_n(w))^2\ge c_C|v-w|^2,\qquad 0\le v,w\le C.
$$

To see this, evaluate the derivative with respect to $v$ at the fixed cumulative path $S_j=j/n$. All pre-transition states lie in $[0,C]$. The derivative equals $(1-H_n^2)$ times the sum of increments of $S$ weighted by the products of subsequent transition derivatives, with the derivative at $x_i$ included for every input $i<n$. All these products are at least $e^{-C'}$ since $\phi_i'\ge e^{-C'/n}$ on the bounded interval. The terminal derivative factor is at least $\mathrm{sech}^2 C$. The derivative is therefore bounded below by a fixed positive number.

The same is true throughout a sufficiently small uniform tube around this path. For tube radius $\delta\le1$, summation by parts bounds the state perturbation by $2C\delta$ uniformly. The transition derivative is Lipschitz with constant $O_C(1/n)$ there by the [formula for the second derivative](evidence.md#bounds-on-the-recursion). Products change by $O_C(\delta)$ by telescoping. The effect of changing the increments with products held at their new values is at most $2\delta$ by monotonicity of those products. Apply also the bounded derivative of the final factor. All estimates are uniform in $v$. A standard Brownian path has a fixed positive probability of lying in the continuous tube, giving a uniform lower bound on the grid event as in the [transition sensitivity proof](bridges.md#sensitivity-of-the-full-filter). The mean value theorem proves the claim.

The observation density relative to $Q$ at gain $g$ is at least $e^{-g^2/2}$ by sign symmetry. Thus this lower bound also holds under the true law. For $v$ above a sufficiently large constant, the large-gain coupling gives $|\mathbb E_g \theta_n F_n(v)|$ uniformly below half the positive lower bound on $\mathbb E_g F_n(g)^2$, for all sufficiently large $n$. The excess risk is then bounded below by a positive constant, by increasing the gain cutoff further if necessary. Boundedness gives the corresponding upper bound. Finally, $\min(1,|e^x-1|)$ is comparable to $\min(1,|x|)$ on the entire real line. This proves the power formula.

## Learning the power while compressing the next record

Here is an experiment with an unknown clock law and a budget for reading the test data. The learner can choose how it estimates the law and how to use the observations. It need not implement the preceding update.

**Calibration.** Fix $0<g_-<g_+$, $A>0$, $D_{\max}>0$, $h_0>0$ and known $\kappa>0$. Take $L=\log(nh_0)\ge1$. A sensor has unknown gain $g\in[g_-,g_+]$ at $h_0$ and unknown exponent $p=1/2+\alpha$ with $|\alpha|\le A/L$. At step $h$ its measurement given a sign $\theta$ is
$$
 X=g\sqrt h\,(h/h_0)^\alpha\theta+Z.
$$
For each of $N$ calibration draws the learner can choose $\log(h/h_0)\in[-D,D]$ with $0<D\le D_{\max}$, using the earlier data. It sees the sign as well as the measurement. The Gaussian noises are independent, and signs are independent of these noises with a known law independent of the parameters. Multiplying by the true sign gives a Gaussian regression experiment. Calibration is independent of the test sequence conditional on the parameters.

**Test.** Take $n$ steps at $h=1/n$ with the switching law above. The effective gain is $a=g e^{-\alpha L}$. It remains in a fixed positive compact interval. The learner may read up to $d$ linear functionals of the test readings, with each direction chosen using the calibration data, previous answers and independent randomness. Loss is excess squared error over the optimal posterior that knows $g,p$ and observes the whole test sequence, equivalently mean squared distance to $F_n(a)$. The minimax risk over laws and all procedures satisfies
$$
 \boxed{\qquad
 R_{N,n,d,D}\asymp \min\!\left\{1,\frac{L^2}{ND^2}+d^{-3}\right\},
 \qquad 1\le d\le\gamma n .
 \qquad}
$$
Constants may depend on the fixed bounds and $\kappa$. The restriction on $\alpha$ describes alternatives with comparable total signal at the new length. Without it, the test can become arbitrarily informative or uninformative as $n$ grows. The lower bound continues to hold for any larger class containing these laws. At $D=0$ the risk stays bounded below by a positive constant. With $d=n$ the statistical term alone gives the rate, using the full posterior after estimation.

### Upper bound

For $N\ge2$ split draws as equally as possible between the endpoints. Divide the sign-corrected measurements by $\sqrt h$, average separately, and clip to $[g_-e^{-AD_{\max}},g_+e^{AD_{\max}}]$. The ideal means are $g e^{\pm\alpha D}$. Their estimated logarithms have mean squared error $O(1/N)$ by boundedness of the variances and the Lipschitz property of log after clipping. Use their mean for $\log g$ and their difference divided by $2D$ for $\alpha$. Estimate $\log a=\log g-L\alpha$, clip to the allowed interval and exponentiate. This gives
$$
 \mathbb E|\hat a-a|^2\le C\min(1,L^2/(ND^2)).
$$
For one observation a bounded dummy estimate suffices, since $L\ge1$ and $D\le D_{\max}$.

For $d\ge2$ use $\lfloor d/2\rfloor$ blocks of the [two-sum estimate](bridges.md) with gain $\hat a$, including its normalizer correction. Its weights can be computed from calibration alone. To compare under the **true** law let $A_e(a)$ denote the full unnormalized moment relative to $Q$ for $e=1,\theta_n$, and $B_e(\hat a)$ the corresponding bridge moment at the fitted gain. As in the [likelihood comparison](bridges.md#likelihood-comparison), conditional squared risk is at most a constant times the sum over $e$ of $\|A_e(a)-B_e(\hat a)\|_{L^2(Q)}^2$. Insert $A_e(\hat a)$. The bridge contribution is $O(d^{-3})$ uniformly for gains in the compact interval by the block calculation. The remaining likelihood norm is at most $C|a-\hat a|$ by differentiating the bounded-norm Gaussian shift for each latent path. Indeed $\theta^\top X/\sqrt n$ is standard Gaussian under $Q$ for each fixed path. Squaring, averaging over calibration and using boundedness proves the upper bound. For $d=1$ a zero prediction suffices for the stated order.

### Lower bound

Fix any allowed $g$ and $\alpha=0$. The [adaptive measurement lower bound](evidence.md#a-lower-bound-even-for-adaptive-measurements) gives at least $c d^{-3}$ even knowing the law and all calibration data. For the second term let $g$ be fixed again, and compare $\alpha=\pm b$ where $b=c\min(1/L,1/(D\sqrt N))$ with sufficiently small $c>0$. For $D=0$ take $b=c/L$. These exponents are allowed. Their adaptive training laws have relative entropy at most $C N D^2 b^2$. At any common preceding calibration transcript the input policy is the same, and the means of the new signed measurement differ by at most $C D b$. Apply the Gaussian relative entropy formula and the chain rule.

Choose $c$ small enough that the training laws have common mass at least one half. At test, even give the learner **all** the readings. Each of the two test laws dominates $c'Q$ by the uniform density lower bound. On the product of the common training mass and $c'Q$, the two outputs of any procedure on identical observations agree, fixing also its randomness. The sum of the two squared errors is at least half the squared distance of the two correct answers. The [gain separation](#separation-in-gain) bounds the integral of that distance below by $c''(bL)^2$ since the two gains differ by $2g\sinh(bL)$. This gives the statistical term. Taking the maximum of the two bounds proves the result.

Thus a small excess MSE target $\epsilon$ in this experiment calls for $N$ of order at least $L^2/(D^2\epsilon)$ and $d$ of order at least $\epsilon^{-1/3}$ in the stated range. Increasing training data cannot repair inadequate test measurements. Reading more of the test record cannot identify a calibration power that the short observations fail to distinguish.

The [uniform analysis](irregular_filter.md#uniform-training-and-deployment-bound) extends this rate to a fixed power range $[0,1]$, removing the restriction to local alternatives. It allows total test signal to grow by using a different allocation of the measurements and controlling the influence of older errors.
