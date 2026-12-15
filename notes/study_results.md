# Where recurrent updates extrapolate, and where they fail

**Research report · 14 December 2026 UTC**  
[Study index](../results/study/inventory_summary.csv) · [Every original attempt](../results/study/inventory.csv) · [Evaluation guide](harness.md) · [Reproduction](reproduction.md)

## What the experiments support

A state-dependent relaxation update improved **coarse-interval prediction on a switching system**. It passed all three predeclared comparisons on that family. We required two families to argue for a broad advantage. Register retention and pendulum dynamics failed that requirement.

A different result has more potential for an extrapolation paper. Some recurrent networks that scored perfectly on random operation sequences broke on simple repetitions, occasionally within the training length. For 16 pointwise CfCs, numerical invariant checks support tracking the correct state for **arbitrarily long words on two small actions**, subject to explicit numerical assumptions. Direct updates and local context also performed well, and the effect weakened on larger tasks. The result motivates studying the conditions under which a learned update remains correct. It does not establish an advantage unique to liquid dynamics.

## 1. The locked comparison

The [local protocol](confirmation.md) was written after development and before training the new seeds or inspecting the final bank. Every primary model used width 64, two causal Transformer blocks, the same examples, the same position bias and 1,024 optimizer updates. The last feedforward sublayer varied. The high-level label *feedback* below means the `liquid` arm, a learned relaxation recurrence. The published-form `cfc` arm is separate. See [equations and controls](foundations.md) and [model code](../study/models.py).

Each cell averages 12 matched training seeds over the same 1,024 cases per final condition. H2 adds 168 ignored operations on register, increases stiffness to 3.5–4.0 on pendulum, or stretches sampling intervals to 0.95–1.05 on switching. The two dynamics metrics are free-rollout RMSE over 24 steps. The table shows the harder final level. All 288 primary fits passed the ID gate.

| Hybrid sublayer | Register accuracy ↑ | Pendulum RMSE ↓ | Switching RMSE ↓ |
| --- | ---: | ---: | ---: |
| SwiGLU | 52.70% | 0.6964 | 0.2060 |
| GRU | 50.78% | **0.6813** | 0.1685 |
| LSTM | 61.26% | 0.7115 | 0.2027 |
| Fixed relaxation | 50.49% | 0.6909 | 0.1784 |
| Gated delta | 63.91% | 0.7119 | 0.2023 |
| Affine relaxation | 71.39% | 0.6982 | 0.1782 |
| Feedback relaxation | 61.36% | 0.7049 | **0.0908** |
| CfC | **75.75%** | 0.7015 | 0.2860 |

The [full table](../results/study/heldout_means.csv) includes the ID and milder levels, dwell shifts, costs, timing controls and finer inference. [Individual seed results](../results/study/heldout.csv) and [all 12 contrasts](../results/study/heldout_contrasts.csv) retain losses as well as gains.

![Twelve paired H2 comparisons. Only feedback against SwiGLU, GRU and affine relaxation on switching passes all directional tests.](../results/study/confirmation.png)

| Switching control | RMSE reduction | 95% paired interval | Relative reduction | Wins | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| SwiGLU | 0.11520 | 0.08754 to 0.14286 | 55.9% | 12/12 | 0.00586 |
| GRU | 0.07777 | 0.05800 to 0.09753 | 46.1% | 12/12 | 0.00586 |
| Affine | 0.08746 | 0.05948 to 0.11545 | 49.1% | 11/12 | 0.00977 |

The intervals capture seed variation conditional on the common case bank. The tests flip paired signs under a symmetric null and adjust the two-sided probabilities over all 12 contrasts. The intervals themselves are unadjusted. Relative reductions use the ratio of means. The gate also required the stated minimum effect size, no reversal on H1, ID guards and positive lower confidence bound. No other contrast met every criterion.

**Negative evidence matters.** Feedback lost to GRU by 0.02363 RMSE on pendulum in 11 of 12 pairs, adjusted p = 0.04688. CfC lost to SwiGLU by 0.08001 on switching, adjusted p = 0.01318. On register, CfC gained 23.05 percentage points over SwiGLU, adjusted p = 0.09570. Removing the ALiBi distance bias while keeping the causal mask moved their register accuracies to 95.64% and 85.03%. The baseline's sensitivity to position bias changes how much of the original gap can reasonably be attributed to memory.

## 2. What explains the switching result?

The update interpolates between the old state and a learned target, with an exponential weight set by a learned rate and the interval. The input-only affine control removes state feedback in those coefficient maps. With a state-dependent rate or target this is one frozen-coefficient step. It is generally inexact for a trajectory on which the coefficients themselves change.

![Switching H2 RMSE before and after subdivision. A second panel shows the four combinations of feedback to the rate and target.](../results/study/switching.png)

- **Grid resolution.** With four inference substeps per control interval, feedback and GRU gave 0.01567 and 0.01592 RMSE. For each model the drive and mode stayed fixed. Intermediate measured states were unavailable. The longer-trained GRU reached 0.00938 using this procedure. Changing inference work can erase the coarse-grid ranking.
- **Training time.** On ml2, the feedback hybrid averaged 7.58 seconds per fit vs 2.27 for GRU. Giving GRU 3,072 updates took 6.97 seconds, 92% of feedback's time. Its coarse error was 0.13166. Feedback retained a paired advantage of 0.04090, with 95% interval 0.02192 to 0.05987. The two models saw different amounts of training data. Batch-one ID latency was about 1.66 ms for feedback and 0.35 ms for GRU. The measured time comparison depends on these eager implementations.
- **Target or rate.** In a separate two-by-two ablation, mean coarse errors were 0.16847 with neither coefficient seeing state, 0.13001 for rate alone, 0.08045 for target alone and 0.08195 for both. The average benefit from target feedback was 0.06804 [0.04159, 0.09449], versus 0.01848 [0.01062, 0.02635] for rate feedback. The interaction was −0.03996. The effects overlap. The separate-map design changes the feature basis and differs from the shared-map primary arm.
- **Direct clock.** Setting the exponential multiplier to one increased feedback error from 0.09077 to 0.11528. True time remained in the embedding and physical output readout. This tests one place that time enters the model.

These [secondary estimates](../results/study/heldout_secondary.csv) were specified before opening H1/H2. They do not create extra independent replications. Future architectures need a fresh locked test.

## 3. A harder question than random length extrapolation

The first [action study](composition.md) tracks a vertex of a square under the dihedral generators or one of five vertices under a cycle and a transposition. Each step can also be the identity. The input is the starting vertex followed by operations. The clock is fixed at 0.24. There is no interval variation here from which to identify continuous-time reasoning.

The point models remove attention entirely. They encode the current symbol, update a recurrent state and read out a vertex. Eight seeds per task give 16 fits per architecture. The [cell and context controls](cells.md) compare ordinary recurrences, changes to the gating equation and two- or four-key causal attention. This is a different question from replacing a Transformer feedforward layer.

![Point GRU and LSTM reach perfect final accuracy on active words, then fail on trailing identity actions. Point CfC is perfect on both small systems but less reliable on new systems.](../results/study/action_stress.png)

| Architecture | D4 wait accuracy | S5 wait accuracy | Perfect on sampled views and motifs |
| --- | ---: | ---: | ---: |
| Point GRU | 60.74% | 52.95% | 0/16 |
| Point LSTM | 23.41% | 23.49% | 0/16 |
| Point CfC | 100% | 100% | 16/16 |
| Point direct | 97.14% | 95.14% | 13/16 |
| Two-key CfC | 96.88% | 100% | 15/16 |
| Two-key direct | 100% | 97.41% | 15/16 |

All six rows achieved 100% final accuracy on independent active sequences of length 192 in both tasks. Replacing the tail with 168 waits makes retaining an unchanged state critical. The separate [motif probe](word_probes.md) enumerates every starting vertex and every pair of initial actions, followed by 192 positions of a fixed pattern. The [464-fit results](../results/study/words.csv) record one failing word per vulnerable model and comparisons in both float32 and float64. All 16 point GRUs have concrete errors, with earliest observed lengths 24–109. These are observed witnesses, with no claim of minimality. [Equivalent identity words](rewrites.md) further separate an algebraically correct update from one that happens to work under the random sampler.

### What can be checked beyond a sampled horizon?

1. **Rounded machine.** For one 17-level state grid, all 16 point CfCs closed under every legal next operation. Independent enumeration recovered 31,353 reachable state–vertex pairs and 94,131 edges including initialization. Across seven grids the original budget closed 107/112 CfC searches. All five remaining ones closed after increasing the cap. Of 112 GRU searches, one returned a failing path and 111 reached their limits. Reaching the search limit is inconclusive. See [finite graph protocol](certification.md), [per-grid outcomes](../results/study/quantization.csv) and the [independent verifier](../scripts/certcheck.py).
2. **Unrounded recurrence.** The [numerical enclosure argument](real_certificate.md) uses regions of hidden state labeled by the correct vertex. It checks initialization, a positive readout margin and that every possible next action stays in correctly labeled regions, allowing multi-step propagation before returning to the cover. The checks cover 20,354 balls and 484,113 branches across 16 networks. The smallest checked margin exceeds 7.79 logits and minimum containment slack is about 0.000000523. Rebuilding the graphs and covers from a separate source and weight archive reproduced every result except wall time.
3. **Boundary of the claim.** The statement concerns the particular fitted weights interpreted as real constants, the stated symbols, zero initial state and fixed interval. It allows an additive hidden-state perturbation of Euclidean norm at most 0.00001 after each update. The argument depends on the [checker's stated numerical assumptions](real_certificate.md#numerical-accounting). It does not certify a CUDA implementation or new training seeds. The cover search was adapted after seeing failures. An exploratory extension to other encoder types was inconclusive and is excluded. Finite invariant covers have prior art, discussed in [the comparison with earlier work](real_certificate.md#evidence-and-comparison-with-prior-work).

### Does it transfer?

The [follow-up](transfer.md) uses the full eight-element square group, the twelve even permutations of four objects and an eight-vertex action. It trains 13 neural architectures using 12 paired seeds on each of three tasks with two labeling rules, for 936 fits. Dense supervision labels every step. Single supervision labels one randomly selected prefix of length 12–24.

| Dense-label architecture | Square, out of 12 | Even, out of 12 | Vertex, out of 12 |
| --- | ---: | ---: | ---: |
| Point CfC | 1 | 0 | 7 |
| Point GRU | 0 | 0 | 0 |
| Point direct | 3 | 0 | 10 |
| Two-key CfC | 6 | 3 | 9 |
| Two-key direct | 3 | 4 | 5 |
| Transition table learned from dense labels | 12 | 12 | 12 |

Counts require every output at every tested position to be correct. **417 of 468** densely supervised neural fits qualified on ID and active words, and 71 were perfect across all views. None of the 24 locked architecture contrasts passed Holm correction. The minimum adjusted p was 0.1875. All 468 single-label neural fits missed the short-task threshold. This budget cannot identify their extrapolation behavior. The protocol also scales the single-label mean loss by 1/24 relative to averaging over labels.

The [lookup control](../results/study/transfer_lookup.csv) learns a deterministic transition table from pairs of adjacent dense training labels. Every possible table entry was observed at least 24,490 times, and all 36 tables solved all tested views. The table requires consecutive labels, so it is ineligible in the single-label condition. This is a strong warning against interpreting dense supervision alone as evidence that recurrence discovers an otherwise inaccessible algorithm. See [per-seed results](../results/study/transfer.csv), [all means](../results/study/transfer_means.csv) and [paired contrasts](../results/study/transfer_contrasts.csv).

## 4. When a physical prior helps

The [grid study](grids.md) compares predictions at the **same physical endpoints** when a held command is represented once or split into several identical subcommands. A model can make identical predictions under both representations and still be wrong. Conversely, a conventional learned discrete step can become accurate when applied on a familiar grid. See the [384 fits](../results/study/grids.csv) and [inference interventions](../results/study/probes_means.csv).

![A damped oscillator update wins on linear oscillation and loses on relay and Duffing. A temporal convolution outperforms the feedback hybrid on circuit measurements.](../results/study/physical_controls.png)

The [follow-up](structured.md) asks whether a single step can beat an eight-step GRU hybrid with the same exogenous information. The damped cell represents position and velocity explicitly, predicts coefficients from the control and reads out only the state. The equation closely matches the linear oscillator. The table averages eight seeds trained on independent commands. Lower RMSE is better.

| System at 8× intervals | Single damped step | Eight GRU steps | Wins for damped | Holm p within system |
| --- | ---: | ---: | ---: | ---: |
| Linear oscillator | **0.01698** | 0.08119 | 8/8 | 0.0391 |
| Cascade | 0.02920 | 0.03362 | 6/8 | 0.2109 |
| Duffing oscillator | 0.21136 | **0.06293** | 0/8 | 0.0391 |
| Relay | 0.16898 | **0.06413** | 0/8 | 0.0391 |

The linear oscillator reduction was 79.1%. The mean paired difference was 0.06420 with a 95% interval of 0.04030 to 0.08811. Training with repeated commands in half the examples reduced both oscillator errors to 0.00770 and 0.02488. The same intervention improved the two nonlinear systems, where the subdivided GRU retained its lead. See the [five planned contrasts per system](../results/study/structured_contrasts.csv), [hold intervention](../results/study/structured_holds.csv), [all arms vs refined GRU](../results/study/structured_vs_refined.csv) and [attempts](../results/study/structured.csv).

### Measured circuit

We trained on excitations up to 0.55 V nominal RMS from the [Parallel Wiener–Hammerstein dataset](https://doi.org/10.4121/12950081). A window contains 32 warm-up and 32 scored samples. Only the excitation goes into the predictors. The [training and phase split](measured.md) and [additional controls](circuit.md) describe the two banks and the separate growing-amplitude signal. The 128 neural fits share eight seeds. Entries below are mean RMSE in volts.

| Model | Held phases, 1.0 V | Validation multisine, 1.0 V | Growing amplitude |
| --- | ---: | ---: | ---: |
| SwiGLU hybrid | 0.11525 | 0.12104 | 0.10187 |
| GRU hybrid | 0.08897 | 0.09593 | 0.08343 |
| Feedback hybrid | 0.08120 | 0.08662 | 0.07616 |
| Temporal convolution | **0.05457** | **0.05625** | **0.04717** |

The validation gain of 9.7% over GRU missed the predeclared 10% threshold. The causal convolution with a 63-sample receptive field was substantially better. One device and one validation phase per level constrain the inference. These custom windows cannot be compared directly with a full-record leaderboard. The [per-seed differences](../results/study/amplitude_paired.csv), [means including FIR controls](../results/study/amplitude_means.csv) and [contrasts](../results/study/amplitude_contrasts.csv) retain all levels.

## 5. Accounting for failures and verification

Across 12 studies on ml2, **4,290 of 4,296 original fits finished**. The [inventory](../results/study/inventory.csv) lists all attempts, including 732 finished fits that missed their task's basic ID gate. The ID column uses the corresponding development criterion. Individual analyses can require additional checks, such as active-word accuracy. The [totals](../results/study/inventory_summary.csv) count 3,681,792 completed optimizer updates, 5,705,564,160 training tokens and 5,000,134,656 labeled positions. Reusing an example across arms counts each exposure. These are correlated comparisons. They provide neither thousands of independent seeds nor independent test populations.

Six polar fits stopped when float32 gradient norm accumulation overflowed. Four were on relay and two on held-command Duffing. The older loop saved the exception but lacked a complete partial trace. A [diagnostic reconstruction](../scripts/replay_failure.py) reproduced the failures with finite gradient components. A [separate retry](../results/study/recovery.json) changed only the overflowing norm computation to float64, matched the reconstructed prefixes and finished all six. Three passed ID. No recovered result replaces an original failure.

The [new evaluator](harness.md) replayed 2,914,941,440 saved development prediction values from all 4,290 completed models with zero maximum absolute difference. It rechecked 128,202 metrics with tolerances. [All replay passes](../results/study/replay.csv) retain early failures and [the numeric diagnostic](../results/study/shape_probe.json) records a near tie that changed class when the **prefix shape** changed in a separate causality probe. The discrepancy disappeared in double precision. Agreement at the original shape cannot guarantee bitwise equivalence on different hardware. These replay totals exclude the original final bank, which received a separate raw-array audit.

Successful fits logged inputs, targets, weights, losses and predictions. The older runner stored summary timings and a narrower trace than the new harness. See the [chronology](cluster_log.md) and [reproduction instructions](reproduction.md) for source versions, raw archives, CPU checks and the distinct integration fixtures. The nine local pilot fits and all software checks are excluded from scientific totals.

## 6. Which claim is worth testing next?

The strongest direction is to predict **which learned transitions stay correct under arbitrary composition**. In particular, does a margin measured on short words forecast failure under long repetitions, and can bounded hidden-state regions explain when a recurrence preserves that margin? A concrete counterexample and a verified invariant give stronger evidence in opposite directions than another mean on random words.

Use the [shared harness](harness.md) for development. First demonstrate that each neural arm can learn the short, sparsely supervised task. Separate label density from loss scale and total label exposure. Compare direct, gated, short-context and explicit transition-table controls where they receive the same information. Then freeze new actions, symbol encodings, seeds, budgets and failure criteria before scoring any new final set. Include tasks for which the output hides part of the state, so a table over consecutive visible labels can fail. Report counterexamples, validated invariants and inconclusive searches separately.

The original H1/H2 scores and the follow-up action and circuit data are now known. Their role from here on is development. The present evidence supports a conditional switching result and an exploratory verification result. It falls short of a general liquid-network advantage or a novelty claim.
