# Training a finite softmax read with two heads

15 December 2026 UTC. [The information calculation](read_precision.md) gave an exact construction. [The pilot comparisons](routing_pilot.md) found better long forecasts on some systems with a sparse read. Can we get the same behavior using only softmax? Use two softmax heads, the second fixed uniform. This is motivated by the use of signed combinations in [Differential Transformer](https://arxiv.org/abs/2410.05258) and is a much simpler special case. It uses one trained score matrix.

With $K=4$ keys and $\lambda>0$, read weights are
$$
 (1+\lambda)\,\mathrm{softmax}(32S/(1+\lambda))-\lambda\mathbf 1/K.
$$
The row sum stays one. Some coefficients may become negative. Given a one-hot query, the computation is linear in the values. We can combine the head weights before multiplying by the dictionary. All scores start at zero. For every $\lambda$ the initial value and initial derivative with respect to the scores match the original softmax read. A finite scaled logit gap $\log(1+K/\lambda)$ over equal wrong logits gives the exact target. The actual location is unknown to the learner.

Use the [keyed pilot](keyed_pilot.md) seed and all five systems. Verify identical banks. Fit the single affine law, Gaussian basis and warped coordinates at strengths .25, 1 and 4. Train and replay all 45 models by the same recipe. Report the raw and effective weights, off-target absolute mass, command errors, terminal forecast errors on change and single-pulse release and ID qualification. Compare all choices against the earlier same-seed reads. Negative weights can send amplitudes outside the range in training. Include extrema and failures. This is screening and does not supply independent evidence over training draws. Up to 45 CPU minutes, 1 GiB with CUDA disabled.
