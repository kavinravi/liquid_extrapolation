# Predicting sensor transients at a new sampling interval

16 December 2026 UTC. Prediction made before seeing results on the new systems, prior to choosing any single best graft. [Development evidence](sweeps.md#fourteen-replacements-in-the-same-transformer) · [Tuning](graft_tuning.md) · [Separate replication on the development system](graft_replication.md)

## The proposed use

A controller changes a known input. Its sensors respond gradually. During a gap in observations, a simulator must predict the transient at a requested cadence. Some relevant physical state is missing from the observation. A forecaster trained using frequent observations must now forecast longer intervals at one model update per requested endpoint. Its only measurements are at the start of the path. All models get the true durations and the same future command schedule. No assumption of new measurements between requested endpoints.

The prediction is that **putting elapsed time in a recurrent Transformer sublayer** reduces the deterioration when query intervals grow beyond training. The controls are the ordinary two-block Transformer, its GRU replacement, the identical recurrence with the clock disabled and a timed affine replacement. Subdividing a hold back into short updates, with no new measurement, is the main competing procedure. Compare its accuracy and cost. A win confined to one update matters only to a user with a constraint on updates, memory, or latency. The cost of an update varies by model.

## What would change the interpretation?

* A benefit that survives on new independently parameterized plants makes this a useful prospective rule. A benefit only on the original switching law stays a single-generator result.
* If removing the hidden lag preserves the advantage, call it timing sensitivity and drop the missing-state explanation. If a timing rule in a GRU or an affine cell also works, narrow the mechanism claim accordingly.
* A win on direct error can arise from better ordinary fitting. Check change from the ordinary error on matched trajectories as well.
* Forecasts of physical signals on chronologically later inputs are a separate hurdle. A synthetic improvement alone cannot establish a deployment domain. Distinguish multiple seeds on one record from replication across devices.
* Compare against a learned response curve using the same measured information. An application can have useful temporal structure even if the Transformer is a poor tool for it.

This exercise starts with a proposed pattern from development. It makes no claim about financial series or language models. Neither a favorable average over all tasks nor a favorable story after grouping the winners is a condition for accepting this hypothesis. Specific decision thresholds and complete test families are recorded in the individual protocols before each test.
