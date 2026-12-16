# Which part of a calibrated Transformer needs a clock?

16 December 2026 UTC · [Task and information bound](context_pilot.md) · [Ridge solver](context_basis.md) · [Models](../dwell/__init__.py) · [Tests](../tests/test_dwell.py) · [Configuration](../configs/context_time.json)

A learned command basis with ordinary Transformer layers used the calibration effectively at familiar durations. On longer commands, splitting each query in two restored that behavior. A two-stage recurrent graft worked in a single step. Could an ordinary attention layer use the interval more effectively? Does a liquid update still help after giving it that opportunity? This is an exploratory comparison on the same four training draws as the basis pilot. Its scores cannot confirm a rule chosen after that pilot.

## An interval of constant input

Use time in units of .25. For each head, let $x_j=\lambda_j\Delta t_j$ be the elapsed time weighted by its positive rate. For a causal prefix ending at $i$, the contribution of command $j$ to a first-order exponential filter initially at rest is

$$
 w_{ij}=\exp\left(-\sum_{\ell=j+1}^{i} x_\ell\right)(1-\exp(-x_j)).
$$

Reserve $w_{i0}=\exp(-\sum_{\ell=1}^{i}x_\ell)$ for the state at rest, represented by a separate flagged token of zero duration. These weights sum to one. The attention rule adds $\log w_{ij}$ to the usual dot product divided by the square root of head dimension. The first factor is exponential forgetting. The second measures how much of the history belongs to a command. The exact ratio of two weights survives softmax when the two commands have equal keys. With equal dot products throughout, attention returns the exponential average directly. Rates may vary with the **current command alone**. All elapsed times are cumulative sums of command exposures, evaluated by a triangular matrix product for these short paths.

A useful test is to replace one command by two equal commands held for durations $d_1,d_2$. At their shared final endpoint the contributions add because

$$
 e^{-\lambda d_2}(1-e^{-\lambda d_1})+1-e^{-\lambda d_2}
 = 1-e^{-\lambda(d_1+d_2)}.
$$

If both the key and value are the same on the pieces, this holds separately in the numerator and denominator of attention. To preserve it through two blocks, compute keys and values in **both** from the same uncontextualized input embedding of command and mode. The projections and layer norms are still separate for each block. Queries, residuals and positionwise feedforward layers use the developing representation. The raw embedding must exclude duration. The first block then gives the same representations at the original endpoints. Consequently the second block gets the same queries there and the argument repeats. Ridge on the unchanged calibration preserves equality. Without the rest token this property can still hold, but with only one command the normalized attention can no longer detect its duration.

This construction has close precedents. [ALiBi](https://arxiv.org/pdf/2108.12409#page=5) biases logits by distance. The first factor above is exactly the cumulative product of forget gates in [FoX, ICLR 2025, Eq. 11](https://proceedings.iclr.cc/paper_files/paper/2025/file/add3d389197ad2267f660ad060ef61f4-Paper-Conference.pdf#page=3) for $f_j=\exp(-x_j)$. The second is related to [log token size in proportional attention, ICLR 2023, Eq. 1](https://arxiv.org/pdf/2210.09461#page=3). See also [attention as an integral operator](https://jmlr.org/papers/volume26/24-0879/24-0879.pdf) and [continuous-time modeling of irregular series](https://papers.nips.cc/paper/2023/file/9328208f88ec69420031647e6ff97727-Paper-Conference.pdf). The question here is whether exact weighting for a held command and a constraint on key and value construction explain a measured capability. No priority claim is needed.

## A hidden-state-dependent update with a known solution

For each coordinate, write $r,s,v,c$ for four linear projections of the normalized raw command embedding. Define $a=\operatorname{softplus}(r)$, $k=.9\tanh s$ and $u=\tanh(v)\sigma(c)$. Consider the dynamics

$$
 \dot h=a\frac{1+k(h+u)/2}{1+k h}(u-h).
$$

For $h\in[-1,1]$ the effective rate is positive and depends on the evolving hidden state. Let $T(h)=h+k h^2/2$. This is strictly increasing throughout the interval with derivative at least .1. The transformed state satisfies $\dot T=a(T(u)-T(h))$. Evolve it by exponential relaxation and invert it using $T^{-1}(z)=2z/(1+\sqrt{1+2kz})$. This **Warp** update stays between the old state and the target. The same formula applies after a command changes by recomputing the transform from the new command. The transform can change, so one fixed affine scan on the transformed states does not generally implement the sequence.

**Frozen** holds the effective rate at its value at the beginning of the command. **Affine** computes it at $h=0$ and keeps that rate throughout. Both use all four projections. Affine retains the subdivision property. Frozen usually loses it. This isolates the influence of state dependence and the fidelity of its integration. Related approaches learn dynamics in simpler coordinates, including [Rana et al.](https://arxiv.org/abs/2005.13143) and [He, 2026 preprint](https://arxiv.org/abs/2610.29039). Warp is a constrained scalar experiment distinct from the [published CfC cell](https://www.nature.com/articles/s42256-022-00556-7).

A delayed but linear alternative uses the same four projections. Set $b=\operatorname{softplus}(s)$, $u=\tanh v$, $m=\sigma(c)$. Start both states at zero and let

$$
 \dot h=a(u-h),\qquad
 \dot g=b((1-m)u+mh-g).
$$

**Lag** reads $g$ using the exact [two-stage forcing integral](../cascade/integral.py), including the repeated-rate limit. **End** uses the final $h$ for all of the second update. Both carry the same number of state coordinates. Only Lag is invariant to subdivision in general.

Each replacement multiplies the state by a SiLU gate from the normalized **contextual** token and projects it back onto the residual stream. With width $d$ there are $6d^2+5d$ parameters per replacement, equal to SwiGLU. The full model has 48,496 parameters with fixed rates, 48,500 with learned rates and 48,508 with command-dependent rates. The optional rest token adds one attention position per path. Unused embedding columns stay allocated. Training is parallel across tokens in the attention-only variants. The implementation of all five state variants uses sequential updates. Affine and Lag also admit affine scans.

## Comparisons decided before the run

Use the same twelve calibration readings and commands, twelve new query commands from rest, loss, sixteen features, differentiable ridge solution, paired evaluation and five grids as in the basis pilot. Repeat the original SwiGLU and two-stage reference fits for a cross-run check. Change the following factors in [32 configurations](../configs/context_time.json).

* For the conventional Transformer test duration and a cumulative time input, a relative time bias in place of index distance, their combination and the integrated attention weights. Remove duration content and cross the rest token with local keys and values. Use head slopes $(1/4,1/16,1/64,1/256)$.
* With local keys and a rest token, compare endpoint bias and interval weights. Also test faster rates $(1,.5,.25,.125)$, their learned softplus versions and a softplus rate with separate affine dependence on command and mode. Start the two extra coefficients at zero for each head. Test which restrictions matter by restoring duration, contextual keys and values, or dropping the integrated mass factor one at a time.
* Insert each of the five state sublayers into the last block of the original Transformer. Separately insert each into the last block, then both blocks, of the command-rate attention model. The original model includes duration in its raw token. The proof above applies only to the local, duration-free designs with integrated mass and a subdivision-invariant sublayer.

Report ordinary qualification, Longer RMSE, crossing the paired blind floor, errors under equal and uneven subdivisions, timings and training losses. Measure the RMS and maximum change in **individual predictions** at shared endpoints. The mean across draws uses the maximum across draws for the maximum change only. Include all failed gates. Compare the three delayed sensors and the direct measurement separately. Do not count the two repeated references as new evidence. A win by an attention-only control would narrow the case for the graft. Subdivision invariance alone is consistent with a predictor that is wrong at all durations.

Run with the dwell entry point. The task aliases distribute all sixteen task and seed pairs evenly across the four ML2 workers. Check that the generated inputs and targets match the original pilot. Four draws 75087–75090, width 48, 2,048 updates, batch 32, .003 peak learning rate, 128 warmup steps and 512 evaluation examples per draw. Budget 512 fits, at most 90 minutes of training per worker plus 25 minutes of verification, 20 GiB scratch and 12 GiB compressed. Use free ML2 RTX PRO 6000s only, stop on contention and require exact replay. Retain all inputs, per-update records, predictions, weights, timings, attempts and errors.
