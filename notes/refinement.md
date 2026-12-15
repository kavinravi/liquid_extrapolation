# More steps can take the network off its training grid

Recorded during the [small-width replication](stage_check.md), after inspecting six seed groups but before computing these interventions. This is a post-hoc mechanism study. Do not fold it into the primary tests. No extra data for fitting and no model selection.

Use the first 32 dt2 paths of each available trained model in that study. They share all controls and targets. Hold each command and mode constant for 1, 2, 3, 4 or 6 updates of the same frozen model over its original duration. Input consists of the initial observation and the command sequence only. Compare the 24 physical endpoints. Log the intervening predictions too. Verify recomputed paths against the existing 1 and 3 step records before interpreting a new result. Regeneration on a smaller batch may cause tiny floating-point differences.

| Steps | Duration per update | Relation to training support [0.15, 0.35) |
| ---: | ---: | --- |
| 1 | 0.550–0.650 | Above |
| 2 | 0.275–0.325 | Inside |
| 3 | 0.183–0.217 | Inside |
| 4 | 0.138–0.163 | Partly below |
| 6 | 0.092–0.108 | Below |

The simplest rule takes the smallest equal subdivision that restores the full interval support, here 2. Compare it with both 3 and 6. More steps give the model more computation and change the token history. A loss of accuracy at 6 could also reflect repeated-control or length shift. It cannot be attributed solely to unfamiliar duration.

For the full two-stage fit also turn off first-stage carry, set each direct time factor separately to one and set both to one. Do this **at inference**, retaining the actual duration in the embedding and readout and keeping every learned weight fixed. Compare against the corresponding retrained controls without pooling. These manipulations test reliance on a signal, a different question from whether another model trained without it can compensate.
