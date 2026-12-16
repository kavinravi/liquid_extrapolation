# An average-case depth obstruction for bounded Transformer blocks

16 December 2026 UTC. Application of [sensitivity and noisy inputs](curves_robust.md) to the [shear problem](mixing.md). This argument controls an entire class of prediction algorithms with exact arithmetic. It does not depend on whether gradient training succeeds. It concerns a particular continuous task and network norms.

## It suffices to bound the dependence on the reset

Give the predictor the exact assignment, all phases and any training it wants. Use the sine and cosine law, amplitude three, $m$ random commands and a uniformly random starting point and terminal question. Clip outputs to the possible label range. Suppose for each fixed word and question the predictor is $D_m$-Lipschitz in the start. No smoothness is required as a function of the word. Put
$$
 a_m=\frac{\log(1+D_m)-\lambda m}{\nu\sqrt m}.
$$
If $a_m\to a$, the lower limit of squared prediction error is at least $1-\Phi(a)$. This also covers raw angles as inputs even with a jump across their periodic cut.

Indeed randomly shift the start supplied to the predictor by a uniform disk of radius $e^{-m^{1/4}}/(1+D_m)$. By the Lipschitz bound this changes its predictions by $o(1)$ off a set of probability $O(e^{-m^{1/4}})$ where a coordinate wraps. The response is bounded after clipping, so the risk also changes by $o(1)$. Apply the [convolution calculation](curves_robust.md#necessary-precision) with the true target still evaluated at the undisturbed point. In particular any advantage $\epsilon>0$ over risk one for all large $m$ requires
$$
 \liminf_m a_m\ \ge\ \Phi^{-1}(\epsilon).
$$
The proof by subsequences also allows the Lipschitz bound to fail on an event with probability tending to zero. For example, it need only hold with high probability in training and the discrete word. By [perturbing only the first control](curves_robust.md#if-just-one-command-is-uncertain) the same assertion holds for sensitivity to that vector alone, even if the reset dependence is arbitrary. The initial input can therefore be copied, or encoded by an unrestricted lookup, without removing the second obstruction.

## Softmax, normalization and recurrence

Use the maximum Euclidean distance across token vectors, denoted $\Delta$. Include arbitrary sequence length, causal or other deterministic masks, fixed attention biases depending on position, residual connections and deterministic position features. The following constants can depend on model width and depth, and may change with $m$.

* Suppose varying the continuous input changes the initial array by at most $C_0$ times its distance. Broadcasting the same start to every position has constant one. Collecting both sine and cosine for each angle is also 1-Lipschitz.
* In a softmax head suppose the logits on a given row change by at most $L_s\Delta$ in maximum norm. Value vectors have norm at most $V$ and change by at most $L_v\Delta$. The output changes by at most $(L_v+V L_s)\Delta$. Indeed for probabilities $p$ the softmax Jacobian on a perturbation $u$ has absolute sum $\sum_i p_i|u_i-p^\top u|\le\|u\|_\infty$ by Cauchy–Schwarz and the variance identity. Integrate along the line of logits on the fixed support. This needs no bound on the largest bias or on the mass paid to one key. For a multihead output take the Euclidean sum of the head bounds and multiply by the output projection norm. A residual adds one.
* Layer normalization with positive stabilizer $\varepsilon$ and gain vector $g$ has Lipschitz constant at most $\|g\|_\infty/\sqrt{\varepsilon}$. It projects away the mean and rescales a vector $z$ by $(\varepsilon+\|z\|^2/d)^{-1/2}$, whose radial and transverse derivatives have that bound before the learned gain. Its outputs are bounded by $\sqrt d\|g\|_\infty$ plus the shift norm. Bounded pre-normalized query and key norms $Q,K$ with Lipschitz bounds $L_q,L_k$ yield $L_s\le (K L_q+Q L_k)/\sqrt{d_h}$ for dot product attention with head width $d_h$. With positional rotations the same calculation applies. A SwiGLU applied after normalization is Lipschitz by the product rule on bounded vectors and the bounded SiLU derivative. Include the normalization factor in each branch once.
* A recurrent sublayer with per-step input sensitivity $L$ and hidden-state Lipschitz constant $\rho$ on reachable states has sequence-to-sequence constant at most $L\sum_{i=0}^{m-1}\rho^i$ for a common initial state. If it also reads the reset through an initializer, add its bound times $\max(1,\rho^m)$. This applies to the actual update including its dependence through the rates and the gates. A convex combination of an old state with a new bounded proposal need not have $\rho\le1$ if either weight or proposal depends on the previous state.

Let $C_j\ge1$ bound each full block, including its residuals, and include the terminal head in $C_{\rm out}$. A valid choice is
$$
 D_m=C_0 C_{\rm out}\prod_{j=1}^{d_m} C_j.
$$
The bounds on queries, keys, values and their changes are only needed on inputs being compared. For example a position bias or a large residual displaying a known time need not inflate the bound if its input dependence is small and subsequent content is normalized.

**Consequences.** With polynomial read-in and readout factors and uniformly bounded block constants at most $C>1$, any fixed positive advantage requires
$$
 d_m\ \ge\frac{\lambda m+\nu\sqrt m\,\Phi^{-1}(\epsilon)-o(\sqrt m)}{\log C}.
$$
With all block constants polynomial in $m$ with a common exponent, depth must be at least of order $m/\log m$. This includes ordinary softmax Transformers with fixed positive normalization stabilizer, polynomial widths and parameter norms, polynomially many heads and bounded-derivative activations or the normalized products above. A fixed number of recurrent layers with $\rho\le1$ and polynomial remaining factors is still insufficient. A parameter family with $\rho=1+O((\log m)/m)$ has the same limitation. This statement is about the asymptotic rate of growth of constants. It gives no practical threshold for the two-block fits by evaluating a very loose product of worst-case norms.

A sequential nonlinear update with a sine and cosine can implement the exact known law in two real coordinates. A parallel architecture with a pointwise **shear** primitive and a fixed attention mask selecting the predecessor can also do it in $m$ layers. Keep the command at each token, keep the beginning fixed and simultaneously update every state from its predecessor using its own command. By induction after layer $t$ the first $t$ positions are exact. All operations per layer have bounded Lipschitz constants independent of length on this input domain. This is an example of linear parallel depth with an explicitly specified nonlinearity. It does not imply exact implementation with SwiGLU.

## What is left open

Hard input-dependent routing, discontinuous digit operations, growing unbounded-frequency encodings, exponentially large parameters and arbitrarily expansive recurrent layers require separate arguments. Sufficient sensitivity also does not imply correct forecasting. The [interaction obstruction](mixing_interactions.md#implications-for-attention) concerns a different resource, the variance due to replacing entire commands. It allows an unrestricted nonlinear read of the reset.

Bounds on attention Lipschitz constants have extensive precedents. [Castin, Ablin and Peyré, ICML 2024](https://proceedings.mlr.press/v235/castin24a.html) analyze compact inputs, masking and length, with finite-sequence results under a Frobenius norm. Our elementary bound uses the maximum over tokens instead. [Chatziafratis, Nagarajan and Panageas, ICML 2020, Theorems 1.2–1.3](https://proceedings.mlr.press/v119/chatziafratis20a/chatziafratis20a.pdf) use oscillations of iterated maps in depth and width separations for ReLU networks. For discrete simulation [Liu et al., Theorem 1](https://arxiv.org/pdf/2210.10749) construct logarithmic-depth Transformers for semiautomata. [Merrill and Sabharwal, Theorem 1](https://arxiv.org/pdf/2503.03961) obtain related results for regular languages with a uniform repeated block. The present calculation relies on fine variation in continuous inputs under a specified distribution. It yields no comparable lower bound on finite-state tracking. No priority claim is made.
