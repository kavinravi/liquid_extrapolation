# Do rest and sign symmetry help matched hybrids?

14 December 2026 UTC. After inspection of the [one-seed pilot](driven.md), before any fit on these [12 new systems](../configs/driven_replication.json). Hold the architecture sizes, batches, observation format, ID tests, endpoints and optimizer schedule fixed. The earlier structured replication uses a different set of systems. Repeat its strongest 12-parameter control and the original Transformer GRU and full feedback alongside all 14 pilot architectures. Total 408 fits. Event Transformers have similar parameter counts. The point models have no attention. The small structured control has more specific assumptions.

Apply the [earlier decision rules](resonance_replication.md) without changes to the thresholds. One new Holm family contains 22 directional hypotheses, each tested with a two-sided sign randomization. Use each of the following 11 comparisons in the linear and nonlinear systems. Each asks whether the second model decreases 32-cycle terminal RMSE by the required margin.

1. Ordinary GRU to odd GRU.
2. Ordinary feedback to odd feedback.
3. Raw radial to signed radial.
4. Raw damped matrix to signed damped matrix.
5. Common metric to variable metric radial.
6. Linear to nonlinear radial.
7. Odd GRU to radial.
8. Odd feedback to radial.
9. Free to damped matrix.
10. Damped matrix to radial.
11. Odd GRU to odd feedback.

Comparisons 5 through 11 use attention and the same symmetry restrictions on both sides. All exact parameter counts, cost proxies, per-fit inputs and outputs, and seed differences are retained. Raw versus signed is a joint change in context and update. Sign equivariance here is an explicit domain prior. Both energy dependence and variable metric identify features of the generating process. Qualifying on these synthetic draws gives no general liquid model claim. The near-linear task gives the damping term no physical role. The same two settings of one law cannot count as unrelated benchmarks.
