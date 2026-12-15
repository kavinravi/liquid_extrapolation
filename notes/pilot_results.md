# Where the CfC replacement helped

**One of three task families passed the screen.** The recurrent CfC retained a bit over a long gap better than either control. The SwiGLU Transformer had lower rollout error on both primary dynamics shifts. The two-family criterion for a broad claim failed. This is a single training seed on development data. All final test conditions are untouched.

![One-seed development curves. CfC leads on register retention. SwiGLU has the lowest error at the largest tested stiffness and interval. GRU has the lowest error under changed dwell.](../results/pilot/curves.png)

## Matched comparison

All arms share two causal attention blocks. Only the final feedforward sublayer changes. For each task, each model saw the same 32,768 training sequences in the same order, or 786,432 tokens. Seed 17, one optimization setting, final weights after 512 updates. Each standard evaluation condition contains 512 fresh sequences shared across arms. [Protocol and thresholds](benchmark_protocol.md) · [Cost and timing](implementation.md) · [Audit log](research_log.md)

The columns show the training distribution (ID) and two successively harder development shifts. Accuracy is for the final token. Root mean squared error (RMSE) is over all 24 rollout steps and all observed coordinates. Lower RMSE is better. Roles of the models and data are fixed across comparisons.

| Primary endpoint | Model | ID | D1 | D2 |
| --- | --- | ---: | ---: | ---: |
| [Register accuracy](../results/pilot/register/metrics.json) | SwiGLU | 100% | 98.83% | 85.35% |
| | GRU | 100% | 99.22% | 95.90% |
| | CfC | 100% | 99.80% | **99.02%** |
| [Pendulum stiffness RMSE](../results/pilot/pendulum/metrics.json) | SwiGLU | 0.00783 | 0.06320 | **0.19103** |
| | GRU | 0.00921 | 0.07488 | 0.21409 |
| | CfC | 0.00769 | 0.06724 | 0.19968 |
| [Switching interval RMSE](../results/pilot/switching/metrics.json) | SwiGLU | 0.02252 | 0.04796 | **0.08363** |
| | GRU | 0.01119 | 0.04651 | 0.09364 |
| | CfC | 0.01667 | 0.07167 | 0.15104 |

**Register.** With 24 extra distractors, SwiGLU made 75 mistakes, GRU 21 and CfC 5. The corresponding gaps favoring CfC were 13.67 and 3.13 percentage points. Averaging over all positions would conceal many of these errors, since even SwiGLU achieved 98.45% across the full 48-token sequence. Conditioning on the gap tests retention as sequence length changes. A hard-coded last-write rule solves this task exactly. It requires neither learned physics nor continuous time.

**Pendulum.** When stiffness moved from 0.75–1.25 to 2–2.25, CfC rollout error exceeded SwiGLU by 4.5%. All learned predictors were worse at D2 than Euler with the known equation (0.07458 RMSE), despite outperforming it in distribution (Euler 0.03136). Providing the coefficient as an input did not make the learners implement its physical role.

**Switching.** At intervals of 0.55–0.65 compared with training at 0.15–0.35, CfC had 80.6% higher rollout error than SwiGLU and 61.3% higher than GRU. All models receive the interval and share the same time-scaled residual head. The interval shift also lengthens the physical horizon. The GRU had the best one-step error but lost its lead during rollout. At D2 the largest absolute predictions were 1.039, 1.037 and 1.191 for SwiGLU, GRU and CfC, respectively. The true output is bounded by 1. The CfC cell's hidden bound does not bound the readout.

**Dwell diagnostic.** With the original interval law and regime duration increased from 2–4 to 7–8 samples, D2 rollout RMSE was 0.03230 for SwiGLU, **0.01447 for GRU** and 0.01814 for CfC. At 5–6 samples the scores were 0.02826, 0.01257 and 0.01782. The GRU already had the lowest ID error. Counting this secondary shift as another independent win would change the question after seeing results.

## How uncertain are the differences?

Resample entire trajectories in pairs, with replacement, 2,000 times. Take the 2.5th and 97.5th percentiles. For accuracy the effect is CfC minus control, in percentage points. For regression it is control RMSE minus CfC RMSE, recomputing the root after averaging squared errors. **Positive favors CfC.** These intervals quantify case sampling conditional on the trained weights. They exclude retraining variability and are not simultaneous intervals.

| D2 condition | CfC benefit vs SwiGLU [95% interval] | CfC benefit vs GRU [95% interval] |
| --- | ---: | ---: |
| Extra distractors | +13.67 [10.55, 16.99] pp | +3.13 [1.37, 4.88] pp |
| Stiffness | −0.00865 [−0.00985, −0.00755] | +0.01440 [0.01252, 0.01638] |
| Sampling interval | −0.06741 [−0.07099, −0.06367] | −0.05740 [−0.06031, −0.05429] |
| Dwell, secondary | +0.01416 [0.01314, 0.01524] | −0.00367 [−0.00427, −0.00307] |

## One-step fit and long-horizon checks

All arms passed the ID gate. Pendulum persistence had 0.06127 one-step and 0.56897 rollout RMSE. Switching persistence had 0.09688 and 0.23966. Every trained model was below 80% of each reference error. For 96 steps, only 32 fresh sequences per system were used with ID physical parameters. The run was finite throughout. This small stress test cannot establish asymptotic stability.

| System | Model | One-step ID | One-step D2 | D2 terminal | 96-step rollout | 96-step terminal |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pendulum | SwiGLU | 0.00110 | 0.01936 | 0.31747 | 0.03666 | 0.05225 |
| | GRU | 0.00131 | 0.02148 | 0.33547 | 0.04408 | 0.07431 |
| | CfC | 0.00115 | 0.02104 | 0.31933 | 0.03639 | 0.04692 |
| Switching, interval | SwiGLU | 0.01308 | 0.08589 | 0.09528 | 0.03374 | 0.03134 |
| | GRU | 0.00490 | 0.06685 | 0.10343 | 0.01490 | 0.01659 |
| | CfC | 0.00677 | 0.11036 | 0.15607 | 0.02041 | 0.01928 |

Shifting the ID event vectors by one row while keeping labels fixed gave all three models 52.73% register accuracy. The analogous drive permutation raised pendulum one-step errors to 0.05695–0.05704 and switching errors to 0.12740–0.14828. These are reliance checks. Perturbing inputs breaks physical consistency.

## Post-hoc checks on frozen weights

The [GPU replay](../results/pilot/audit_cuda.json) also evaluated two interventions. No parameters changed.

- Independent zero state at every token in the last sublayer reduced D2 register accuracy from 99.02% to 72.46% for CfC and 95.90% to 84.57% for GRU. ID scores became 99.02% and 96.68%. The rest of the model, including both attention layers, was unchanged. These trained models relied on recurrent carry under long gaps.
- Feeding only the CfC gate a constant interval of 0.25 increased switching rollout RMSE from 0.01667 to 0.02262 on ID, 0.07167 to 0.08723 on D1 and 0.15104 to 0.17034 on D2. The true interval remained available to the input and output paths. The direct time input helped this checkpoint relative to suppressing it. The complete model still lost to both controls on D2.

An intervention can disrupt the state distribution a model learned. A retrained ablation is required for an architectural attribution. In particular, register intervals were constant throughout, so the strongest observed improvement cannot distinguish a continuous-time law from ordinary nonlinear gates.
