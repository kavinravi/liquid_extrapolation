# Varying the number of tokens at fixed duration exposure

15 December 2026. [Configuration](../configs/retiming_pilot.json) · [Generator](../retiming/__init__.py) · [Extra models](../retiming/models.py) · [Observation protocol](planar_pilot.md) · [Translation ambiguity](count_design.md)

## Can different training words break the phase ambiguity?

The planar pilot suggests an internal phase offset may be hard to distinguish from a change of velocity. Even perfect labels at one number of tokens leave a per-token displacement ambiguous in the translation model. Here the number of tokens is a property of the **encoding**. It is physically legitimate to divide a fixed command into several contiguous repetitions over the same length of time. No new outputs are measured.

Use three laws, Linear, Coupled and Vortices, and both Unit and Oblique drifts on draw 55991. Linear is the shear with every nonconstant velocity set to zero, sharing the same two drifts and reading with its nonlinear counterparts. Use the original physical simulator. The scalar sensor is unknown. Use 32,768 new independent starts but group the training examples by fours. Each group shares one held command and one total time $T$ sampled as in the planar pilot. Balance the two commands across groups, randomly assign group membership to positions by a final permutation, and use the exact same input starts, assignments, commands, durations, endpoint labels and order in every training condition.

Encode each group by listing durations in units of $T/8$. In **every** condition the first two records use the four equal steps 2222. The two other records use the following partitions.

| Training policy | Record 3 | Record 4 | Numbers of tokens |
| --- | --- | --- | --- |
| Fixed | 2222 | 2222 | 4 |
| Jitter | 4211 | 4211 | 4 |
| Even | 44 | 221111 | 2, 4, 6 |
| Adjacent | 422 | 41111 | 3, 4, 5 |

Within each record randomly permute its intervals. All three modified policies use **exactly the same multiset of durations within command and group**. They also have the same number of measurement labels, tokens of each duration, held total times and number of uniform original records. Even has a greater spread of token counts than Adjacent. The distribution of positions, neighboring intervals, exposure to individual durations within a record and number of steps can all affect a nonlinear solver. We test the whole policy.

Pad every training record to six tokens. Score one reading at its final nonzero interval. The other outputs are multiplied by zero, including all padding after the reading. None of the predictors consumes this measurement mask as a conditioning feature. All use the same mask at output. Verify causality including the trailing padding. The harness records 196,608 allocated loss slots per fit, of which 131,072 have positive durations and 32,768 have measured labels.

## Evaluation

Use the original nine test conditions without padding, with new starts and the previous draw-specific time distribution. ID is the original four-token held input, present in all training policies. Primary **Seven** is a new expression of every ID input using a permutation of 2111111. Also use Eight with eight equal subdivisions. Both have identical final states and labels to ID and are longer than every training word. The primary isolates changes only to the token representation. Short, Long, Switch, Mixed, Early, Compose, Chain and Fine retain their earlier meanings. Use the same ID gate.

## Models and computation

Use the original SwiGLU, GRU, Liquid and Shear Transformers and their versions as controllers for Field. Use Field, Refined and Drift. Clock replaces the entire Transformer controller with a linear projection of $1,t,\cos(8\pi t),\sin(8\pi t)$ per command, then uses the same scaled tanh correction. It has no access to starts or history. Kick adds two learned constants per command to Drift, incurred once per nonzero token. Shifted uses exactly the same parameters but adds a further half turn on the first coordinate per token. Evaluate this shift by changing the sign of the first and mixed harmonics on odd prefixes. This permits exact invariance checks through training. Both models can represent the same functions as each other by changing their trainable offsets.

At identical learned parameters the two versions of Kick make exactly the same final predictions at any even length, for arbitrary motion data. Their gradients on Fixed, Jitter and Even should be bitwise identical from equal initial parameters. Odd records remove this symmetry between these initializations. Whether optimization finds a good solution is an empirical question. The exact translation bound need not apply to the behavior of the other models.

336 fits. Four low-priority CPU workers, each at most 25 minutes plus 12 minutes for scoring and replay, 2 GiB of private storage. No GPU. Use the original 512 updates of 64 examples, width, optimizer, learning rate schedule, diagnostics and precision. Keep every attempt. This is a development pilot without significance tests.
