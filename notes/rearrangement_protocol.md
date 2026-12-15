# What if the same commands had occurred in a different order?

14 December 2026 UTC. The [edge diagnostic](edge_check.md) and [passive recovery results](passive_method.md) are known. We know that the largest positive starting residual in 9,437,184 linear training commands was 1.71744. Two fields agreeing up to 1.8 gave the same labels but very different tracer predictions after a full reversal. Test an intervention on the **training experiment**. Keep the number of commands fixed. Changing their order requires new responses from the simulator. This cannot be done with the original labels alone.

## Controls and common data

Use every one of the 16 original uniform command banks. Use either the first 1,024 or all 24,576 length-24 histories. Duration stays $h=1/8$. Regenerate the responses with the [four known fields](../pulses/systems.py) and the fifth alternative used in the [edge test](edge_check.md). Call that alternative edge. Only the input commands and binary32 interval means go to [the existing passive fit](../passive/__init__.py). Require the exact input keys for the source data and, where available, compare the repeated estimates. In each law and training draw use six policies.

- **Uniform** retains the original records.
- **One** substitutes a single row of 22 negative extreme drives, a positive extreme drive and a zero. This is a control designed for the known example.
- **Atoms** replaces each entry independently with probability one half by its sign. Use a common replacement mask across laws. Each endpoint has probability one quarter.
- **Hold** aligns the ranks of the first 23 positions in every second history. For the selected histories sort each position separately, assigning its values by the original ordering in position one. The first and last commands of every history are unchanged.
- **Reverse** uses the same alignment through position 22. In position 23 assign the values in reverse rank order. Keep position 24 untouched. Relative to hold only one position changes.
- **Sparse** uses the reversal with every 32nd history instead of every second one.

In every aligned policy exactly preserve the multiset in each column. Sorting depends only on the draws. Require equality of the response on every untouched history, modulo independent integrator tolerance on the asymmetric law. Report the counts of positions and trajectories changed. Verify each new input command stays in range. Store every new observation. Also store the fitted field, gain, profile evaluations, supports, prediction paths and diagnostics. Keep errors rather than dropping unsuccessful fits.

## Evaluation

Use the primary fourfold test and the persistent-command test of the original interval replication. Also use one long negative command of duration four followed by four units of positive drive. This schedule exceeds the duration of training histories. For this physical path calculate error in the first $1/8$ after the reversal and the RMS error of the tracer with independent fair signs on grids of 128 and 1,024 steps per unit time after reversal. The initial command uses one sign. Take the expectation over signs analytically, including all output rows with equal weights. Use binary64 plant truth for these probes and check the edge and linear truth against the previous calculation. Report field error and support over the entire residual range.

The primary comparison is **reverse against uniform and hold** in each of five fields, at the full training budget on the 1,024-step tracer. There are ten tests. Apply the same two-sided exact paired sign randomization with one Holm family, 95% paired Student intervals and the original 16 fitting seeds. Require complete pairs and every ID gate, adjusted p below .05, positive lower bound, absolute gain at least .001 and relative gain at least 10%, and no mean reversal at 128 steps per unit. Measure ID on the original ID bank. Failed comparisons count with raw p one for adjustment. The smaller budget, sparse, atoms and one are descriptive. Use paired gains in the direction of lower error. These tests are conditional on the selected reversal. They are development comparisons on previously examined data.

Use one low-priority CPU thread with CUDA disabled, 2 hours and at most 6 GiB of extra files. The [cluster budget](sweep_protocol.md) is unchanged. Test the signed transfer using sparse volume intersections against the dense reference. Check exact permutation, hold and reversal properties, and compare the independent solvers before running on the replication data.
