# Can attention alone represent a delayed sensor?

16 December 2026 UTC · [Model](../delayed/__init__.py) · [Checks](../tests/test_delayed.py) · [Comparisons](../scripts/erlang_contrasts.py) · [Parent study](commission.md)

The four-draw [interval attention pilot](interval_attention.md) found a competitive ordinary Transformer with command-dependent time weights and contextual keys. Its contextual version was omitted from the already fixed commissioning comparison. Include it here, alongside explicit delay kernels. Freeze the whole addition after the shared learning rate was selected by ID validation and before the first shared-model decision results. Keep the original participants and analysis unchanged. This follow-up reuses the commissioning problems. It cannot independently replicate a result seen on them.

## A delayed attention weight

Let $x_j$ be the exposure of command $j$, given by its duration in units of .25 times a positive per-head rate. As in the command-rate baseline, apply softplus to a learned constant plus a linear function of that command and setting. The rate is constant during the command. Let $a=\sum_{j<\ell\le i}x_\ell$ be the age of its end at query $i$. Weight the command by

$$
 W^{(k)}_{ij}=\int_{a}^{a+x_j} \frac{t^{k-1} e^{-t}}{(k-1)!}\,dt.
$$

For the rest token integrate from total exposure through infinity. The causal intervals partition the positive real axis, so their masses sum to one. Add the log mass to the scaled dot product in both attention blocks. For $k=1$ this is the exponential baseline. For $k=2,3$ the density at age zero vanishes and it peaks at age $k-1$. The familiar connection between gamma delay filters and cascades of first-order dynamics is derived by [de Vries and Principe, section 2](https://proceedings.neurips.cc/paper_files/paper/1990/file/6c524f9d5d7027454a783c841250ba71-Paper.pdf#page=2). The ordinary attention logits can change this response substantially. Content-dependent rates also mean exposure differs from time in seconds.

Write $Q_k(x)$ for the integral from zero to $x$, evaluated directly using the regularized lower incomplete gamma function, with $Q_k=1$ on the rest token. Expanding the power after shifting by $a$ gives
$$
 e^a W^{(1)}=Q_1,\qquad e^a W^{(2)}=Q_2+aQ_1,\qquad
 e^a W^{(3)}=Q_3+aQ_2+a^2Q_1/2.
$$
Take the log of the polynomial and subtract $a$. This avoids subtracting two nearly equal tail probabilities. For the mixture, average the polynomials with learned softmax weights for each head, initialized uniformly and shared between blocks. That adds twelve parameters. All orders use the original initial rates, so increasing the order also increases the initial mean exposure of the kernel. Do not infer that a preferred order recovers a physical parameter.

Use all four heads at the specified order. With **local** keys and values, adjacent intervals with equal commands and settings contribute the same total attention mass on every later query as their union. Their embeddings are identical. The ordinary feedforward sublayer or the exact two-stage update also preserves the representation at the original endpoints. This property follows through both blocks. With **contextual** keys and values, the second block can encode the path leading to each token. The subdivision guarantee then no longer holds.

## Fixed design and decisions

Cross four kernels (exponential, order two, order three, mixture) with both key/value choices and either SwiGLU or the exactly integrated two-stage lag sublayer in both blocks. Use the same Ridge solver, 16 features, 12 calibration observations, two blocks, width 48, initializations, train and evaluation generators, device draws, order choices and optimization as in the [commissioning protocol](commission.md). Use the selected common rate .003 throughout. All sixteen methods use the same access to calibration and raw commands. The lag update is linear in state given each command. This comparison alone cannot show a benefit unique to nonlinear feedback.

* The main question is whether the pilot's best local model with two-stage updates beats the strongest pilot attention-only model with contextual exponential weights on the pooled three familiar delayed sensors and on the pooled three unseen systems. Require both Longer regret and Longer minus Short regret on a panel, plus a win against the panel's blind Longer regret bound.
* Test whether any attention-only design can clear the blind regret bound. A specific graft advantage requires both regret comparisons against the same kernel and key/value choice with SwiGLU. Claim an advantage over every attention-only choice in this grid only if both comparisons pass against all eight. Test the reverse directions as well. Keep RMSE and tolerance decisions separate. A claim about an individual law requires its own result. Include the four original physical references.

Repeat the original exponential local controls with and without lag. Compare their scores exactly on every draw, excluding latency, before pooling. Count each control once. Keep the original 65,592 comparisons unchanged. For the new family compare all pairs involving at least one of the 14 additions, using exactly the hypotheses, estimates, qualification rules and thresholds of the parent study. This adds 595 distinct pairs times 100 tests, plus 14 new models times eight reference tests in each of nine panels. Correct these 60,508 comparisons together by Holm. The 32 paired draws remain the units. Check all model-independent metrics across studies and require exact replay. Maintain blinding on these comparisons through both groups. Report all results.

Allow two groups of 256 fits on the available ML2 RTX PRO 6000 boards, up to 60 minutes per worker plus 20 minutes for replay per group. Retain full study archives, input digests, every training update, predictions, timings, replay reports, meter samples, configurations, scripts and sources. Allow 32 GiB of scratch and 20 GiB compressed. Stop for contention. No local GPU work.
