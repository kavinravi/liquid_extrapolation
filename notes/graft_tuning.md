# Does a clock help because of the gate, the memory or both?

16 December 2026 UTC. [Original comparison](time_gates.md) · [SwiGLU intervention](../grafts/__init__.py) · [Tests](../tests/test_grafts.py)

The [original experiments](sweeps.md#fourteen-replacements-in-the-same-transformer) found a duration benefit on a partially observed switching system. We know the development results on this system. This study gives every architecture a fresh, equal optimization search before testing generalization. It cannot by itself identify a new domain.

## What changes

Keep both attention blocks, four heads, ALiBi, layer norms and residuals. In the second block of a width-64 Transformer, let $(a,v)$ be the two halves of the ordinary feedforward up-projection of the normalized input. Put $q=a v$ elementwise. Vanilla SwiGLU applies the down-projection to $\sigma(a)q$. In [the matched interventions](../grafts/__init__.py), initialize $h=0$ at the start of the sequence. Set $b=a$ or, with feedback, $b=a+\tanh(h)$, and use
$$
g=1-\exp[-t\,\mathrm{softplus}(b)],\qquad h\leftarrow h+g(q-h).
$$
Apply the ordinary down-projection to the result. Unit uses $t=1$, Timed uses duration divided by .25. With no carry the previous $h$ is zero for every token. All six cases have the same trainable tensors and starting weights, with exactly the same first-token map and parameter derivatives at the nominal duration. With carry and no feedback the update is affine in the prior state and composes at a fixed input. Feedback changes the gate, using no extra weights. None of the ablations hides the time feature from attention. Other families are named in the configuration. All are Transformer grafts except the standard Transformer baseline. Two stage both places the two-stage sublayer in both blocks.

## Calibration before new comparisons

Use the first seed from 65001 upward assigned to each GPU for switching. Each training seed also determines its independent evaluation cases. For each of 24 alternatives compare AdamW peak rates .0006, .0015 and .003 with 96 warmup and 1,536 total steps, 64 paths of 24 tokens per step, 256 evaluation cases and the unchanged harness defaults. Rank rates within each model by **mean ID rollout RMSE** over the four seed pairs, breaking exact ties in favor of the smaller rate. A rate missing a clean first attempt or a short qualification on any of the four seeds is ineligible. If none qualifies keep all results and mark the model ineligible for a tuned claim. Lock selections before subsequent training. No outcome tests on these four draws.

Use only the four available RTX PRO 6000 Blackwell GPUs on ML2. Allow at most 12 minutes per worker per rate for fitting and up to five minutes per worker per rate for verification. The earlier 768-update models cost roughly two to seven seconds per fit on this host. Reassess throughput after the first cohort. Limit this calibration to 12 GiB scratch and 10 GiB of compressed private storage. Check for other workloads before each fit. Store the full inputs, optimizer traces including every token loss, weights, forecasts, timings, resource use and failures in the private study directory. Verify exact reload and export the compact checksummed tables. No local GPU or old final cases.
