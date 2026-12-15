# A fixed uniform head can change the training time needed for a long forecast

15 December 2026 UTC. The [read bound](read_precision.md) turns error in a stored command into an information limit at a later time. Here is a setting in which we can also analyze how fast ordinary gradient descent learns the command. A fixed uniform head changes the number of updates required for horizon $T$ from order $T^2$ to order $\log T$. The target key is learned from short position measurements. No retrieval targets are used. Both models have four free logits per query.

The proof uses noiseless observations of a **known** circular oscillator and a fixed finite set of examples. It permits asymmetric training data, nonzero initialization and ordinary discrete gradient descent. The [joint AdamW pilot](centered_pilot.md) is a separate question.

## Model

Fix a query and a desired key $j$ among four. Let $X$ be the vector of dictionary values in key order. Use the signed intervals $D$ and the pulse duration $s$ in the [information experiment](read_precision.md). Let $p=\mathrm{softmax}(z)$ with four trainable real logits $z$, and let $b=\mathbf1/4$. The effective read row is
$$
 a=(1+\lambda)p-\lambda b.
$$
The two models use $\lambda=0$ and $\lambda=1/4$ respectively. In both, the initial uniform scores give the uniform read. For $\lambda>0$ the second head is a fixed average. A constant rescaling of the trainable logits can be absorbed into the step size. The exact attention distribution for this model is $p_*=(e_j+\lambda b)/(1+\lambda)$. It is interior when $\lambda>0$, at a finite gap $\log(1+4/\lambda)$ with tied distractor scores.

For one pulse from rest the position measurement at the end is
$$
 G_s(x)=x(1-\cos(s\nu(x^2))),\qquad \nu(p)=\pi/4+\pi p/2 .
$$
Give examples $(X_i,s_i,G_{s_i}(X_{ij}))$ and minimize the average half squared error $L$ between $G_{s_i}(a^\top X_i)$ and that position. Use any finite sample satisfying the following single design condition. The linear map $d\mapsto(X_i^\top d)_i$ must be injective on $\mathbf1^\perp$. This holds almost surely with three or more independent dictionaries drawn from the continuous distribution, because failure is the zero set of a nonzero polynomial in their entries. Each query row can use a different sample. With all four queries a full-batch loss only changes the per-row step sizes by the query proportions, which should be positive.

Let the initial logits be finite, with $p_0\ne p_*$. Iterate $z^+=z-\alpha\nabla_z L$ for a sufficiently small fixed $\alpha>0$. Evaluate on independent dictionaries, first using $a^\top X$ as the command and then the given true law in a free rotation of duration $t$ uniform on $[T,2T]$. Write $D_k=\|a_k-e_j\|$ after $k$ gradient steps. For fixed training data and initialization,
$$
 \begin{array}{c|cc}
 & \lambda=0 & \lambda=1/4\\ \hline
 L_k & \Theta((k+1)^{-1}) & \exp(-\Theta(k))\\
 D_k & \Theta((k+1)^{-1/2}) & \exp(-\Theta(k)).
 \end{array}
$$
Here exponential orders allow multiplicative constants. In either case the true test MSE is of order $\min(1,T^2D_k^2)$. Even the best possible decoder seeing just the scalar read and the two durations has that order of risk. Thus for fixed sufficiently small test MSE, the number of full-batch updates has the dependence on $T$ claimed above. Constants may depend on the conditioning of the finite training set. No statement is made for an arbitrary learning rate or for hardware where a finite logit gap can already give a one-hot rounded weight.

## Proof

**A derivative bound.** The signed command always has magnitude at most $.6(1+3\lambda/2)\le .825$. The largest row one-norm occurs at a simplex vertex by convexity. With $\theta=s\nu(x^2)$,
$$G_s'(x)=1-\cos\theta+\pi s x^2\sin\theta.$$
For $\theta\le\pi$ this is bounded below by $1-\cos(.8\pi/4)$. For larger angles use $\theta\le3.524$, $\pi s x^2<4.063$, $\theta-\pi<.383$, $\sin\theta\ge-.383$ and $1-\cos\theta\ge1+\cos(.383)$. This again gives a positive lower bound. All first and second derivatives are bounded on the relevant compact set.

Let $g=\nabla_p L$ with the displayed affine dependence of $a$ on $p$, $d=\|p-p_*\|$, and $H=\langle g,p-p_*\rangle$. The mean value theorem, the derivative bounds and the design condition give
$$c d^2\le L\le C d^2,\qquad c d^2\le H\le C d^2,\qquad \|g\|\le C d.$$
For the middle inequality each summand is the measurement residual times $G'_s$ at the prediction times the command error. The two factors involving the command differences have the same sign. In particular this argument does not need convexity of the full loss.

**Keeping track of logits.** Put $Z=\sum_i e^{z_i}$, $r_i=e^{-z_i}$, $\bar g=p^\top g$ and $h_i=p_i(g_i-\bar g)$. These are the components of the logit gradient. Their sum is zero, hence the product of the $r_i$ is fixed and strictly positive. Define $V=\sum_i p_{*i}r_i$. Since $r_i^+=r_i\exp(\alpha h_i)$,
$$
 V^+-V=-\alpha H/Z+O(\alpha^2 d^2/Z)
 \le -c'\alpha d^2/Z .
$$
Indeed $r_ip_i=1/Z$, and $r_ih_i^2=p_i(g_i-\bar g)^2/Z$. The Taylor remainder is uniform for bounded step sizes and bounded logit gradients. Choose the step small enough to absorb it. Also $|r_i^+-r_i|\le C\alpha/Z$. Necessarily $\sum_k 1/Z_k$ diverges. Otherwise every $r_i$ would be bounded above, the fixed product would bound them away from zero, and $Z$ would be bounded above.

The Hessian of $L$ in logits is bounded globally by the chain rule since the simplex is compact and the first two derivatives of softmax are bounded. Shrink $\alpha$ further if necessary. Taylor's formula gives
$$
 \tfrac12\alpha \|h\|^2\le L-L^+\le\tfrac32\alpha\|h\|^2 .
$$
As $\|h\|\le C d$, the step can also ensure $L^+\ge L/2$. The potential estimate and divergence imply $\liminf d_k=0$. Since loss is nonincreasing, the full sequence converges to zero loss and hence $p_k\to p_*$. This proof avoids assuming that the target initially has the largest logit.

**Boundary optimum.** When $p_*=e_j$, let $\eta=1-p_j\asymp d$. Now $h_j=-p_j H$ and each $|h_i|$ for $i\ne j$ is at most $C p_i d\le C\eta d$. Eventually $p_j\ge1/2$, so $\|h\|\asymp d^2\asymp L$. Hence $L-L^+\asymp\alpha L^2$. Taking reciprocal differences gives $1/L^+-1/L\asymp\alpha$ and the inverse-step rate.

**Interior optimum.** When $p_*$ is strictly positive, every $r_i$ is bounded above by $V_0/p_{*i}$. Their product also bounds them below, so all $p_i$ are bounded away from zero. Write $H=\langle g-\bar g\mathbf1,p-p_*\rangle$. Cauchy–Schwarz gives $\|h\|\ge c\|g-\bar g\mathbf1\|\ge c' d$. Thus $L-L^+\asymp\alpha L$. The step-size bound gives the lower exponential envelope as well as the upper one.

**Forecast error.** For either row, $\mathbf1^\top a=1$ and its norm is bounded above and away from zero. Hence $\mathrm{dist}(e_j,\mathrm{span}(a))=\|a_{-j}\|/\|a\|\asymp\|a-e_j\|$. This identity uses the full signed row. Apply the fixed-law lower bound in the [read calculation](read_precision.md#loss-in-a-linear-read) to that one scalar read, keeping the second, uniform result unavailable after combining. For the direct upper bound use $\left|a^\top X-X_j\right|\le1.2D_k$ and the Lipschitz bound of order $T$ on the true waveform for $|x|\le.825$. The forecast remains bounded even for large error. This completes the proof.

## Scope and connections

[Max-Margin Token Selection in Attention Mechanism](https://proceedings.neurips.cc/paper_files/paper/2023/hash/970f59b22f4c72aec75174aae63c7459-Abstract-Conference.html) and [Transformers as Support Vector Machines](https://arxiv.org/abs/2308.16898) study the geometry of token selection. Slow convergence near a softmax boundary also occurs in [softmax policy gradient methods](https://proceedings.mlr.press/v119/mei20b/mei20b.pdf). The result here specializes to squared error on an indirect continuous measurement and derives a forecast horizon using the loss of information at a scalar read. Hard selection at inference can give an exact read once the correct logit wins. An optimizer that changes step sizes or geometry can give other rates. Multiple stored heads, extra supervision, finite-precision rounding, noisy labels, learned motion and trajectory losses are all different experiments.
