# Can we teach the limiting response without any long training examples?

16 December 2026 UTC · [Configuration](../configs/settle_pilot.json) · [Model](../settling/__init__.py) · [CPU checks](../tests/test_settling.py) · [Prior interval experiment](interval_attention.md) · [Simple filters](hold_filters.md)

## Motivation and scope

A simple physical restriction on 180 filters looked unusually useful on the [first eight-piece test](../results/sweeps/hold_filters_pilot.csv). For a device held long enough at the command $u$, the output approaches $u$. Constraining the filter coefficients to sum to one lowered mean RMSE over three simulated delayed responses from .0818 to .0544. The existing Transformer gave .4934 and a Transformer with two-stage feedforward layers gave .2386 on those same eight pieces presented as one command. Even using eight updates the latter got .0800. A network with a known limit might behave differently.

This pilot is exploratory. Its bank is the same as the [adaptation pilot](retrofit.md). We have seen those reference scores. We specified this new training experiment before the [frozen clock pilot](hold_pilot.md) ran. All 688 models train directly on labels for only the usual intervals .175 to .325. No long-command example, steady reading or label for a different gain is in training. Knowing the limiting response is additional physical information, supplied in the architecture.

## Two restrictions

Begin with the same [two-block attention model](interval_attention.md) on held commands, with a rest origin, learned positive head rates depending on the command, local keys and values, and no raw duration in the embedding. It returns 16 response features $\phi$ at each endpoint. The calibration fits weights $w$ on the twelve sensor readings $y$ from a separate path. The forecast for another path is $Qw$ where $P,Q$ are the matrices of calibration and query features with one row per command.

1. **Limit.** Calculate the limiting feature vector $\phi_\infty(u,m)$ when the current command and mode are held indefinitely. In each attention head all the mass moves to the current token. Its value projection is local. The feedback state goes to its input-dependent target, and so do both states of the cascade. Both blocks therefore have a finite algebraic limit, computed without a time loop. Replace each response vector by $u\mathbf{1}+\phi-\phi_\infty$. Apply the identical transformation to the calibration and the query. Every component now tends to $u$. It can still respond to the past through the transient.
2. **Gain.** Impose $\mathbf{1}^\top w=1$ in the existing Ridge solve. With $D=16$, let $P_c$ and $Q_c$ subtract the mean over columns within each row. The fitted response is
$$
\bar Q+Q_c P_c^\top(P_c P_c^\top +D\rho I)^{-1}(y-\bar P).
$$
The solution uses all the same twelve readings. No independent measurement is added. Test either restriction, both, or neither at $\rho=.001$. Also test both and neither with $\rho=.000025$, equal to the actual noise variance.

**Together** they force $Qw\to u$ for any finite prefix and any measured calibration. Either alone is insufficient in general. This condition only fixes the limit. It does not specify how fast the network approaches it or guarantee a correct short transient. The architecture can be wrong for real devices whose limiting gain or offset differs.

## Comparisons and failure tests

The six interval variants are SwiGLU and both-layer replacements Affine, Warp, Frozen, End and Lag. Warp has a continuously evolving state-dependent rate. Frozen freezes that rate at the start of the hold. End evaluates the second stage using the first endpoint. Lag integrates the first stage's influence. Compare against the seven original networks trained on the same banks. The original gates, standard controls, interval models, transformations and losses are shared across all four laws.

* Primary diagnostic is Eight RMSE and growth from ID. Check for effects relative to both single restrictions and neither, against the matching untrained filter and the best filter from the previous pilot, and relative to eight separate model updates. Require the original ID test before interpreting extrapolation. Check all three delayed laws separately. Include Direct, longer steps, changed rates, and uneven and repeated presentations. Report disagreement under splitting. Do not infer that the liquid update is responsible unless it wins against the alternatives with the same constraints.
* **Deliberately break unit gain.** On a difference $(A-B)/2$ the limiting output is zero and on $3A$ it is $3u$. Test these at two and eight pieces. All models see the ordinary twelve calibration measurements for the actual signal. They do not receive the gain. No calibration signal for A or B in isolation is used to make this prediction.
* For a **known** gain $s$, the corrected prediction is $f(y)+(s-1)f(0)$, where $f(0)$ uses a second pass with the same commands and all calibration readings set to zero. The formula follows from the affine solve. It also applies to the linear controls where the intercept is zero. This supplemental diagnostic uses extra information and work. Check equality to the same combination of separate forecasts. The two blank probes record intercepts only.

[Inputs](../settling/__init__.py) retain the original fourteen conditions, add Second, Difference and Gain at eight pieces, and two blank probes. Reuse case seed 149501 with 128 pairs per law. Use the first four consecutive training seeds starting at or after 152001 with four paired blocks per worker. Train each network for 2,048 AdamW steps with batch 32 at width 48. Preserve full training records, inputs, parameters, all predictions, timings, hardware samples and exact replay. Pilot means summarize four draws with no significance claims. A later test must use new seeds and a separate bank.

Allow 145 minutes per worker on the four available ML2 RTX PRO 6000 boards plus 55 minutes for verification, 36 GiB scratch and 20 GiB compressed. Stop on contention. CPU checks hide CUDA.
