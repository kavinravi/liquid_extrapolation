# Can a learned change of coordinates help on new systems?

Development replication specified on 14 December 2026 UTC after the [one-draw pilot](deformations.md) and while a [time-input intervention](time_input.md) is running on the original oscillator. This uses [twelve new blocks](../configs/coordinates.json). Each block samples a physical law, training inputs, initial weights and test paths. Each fit sees only examples from its own law. This is replication over a distribution of laws, with separate training on each. It does not require one trained model to infer the parameters of an unseen system.

## Models

Use the same six conditions as the pilot, 384 updates, batch 64, width 32, and 192 paths per evaluation. Use the original two signed models. Add two [controls](../coordinates/__init__.py) from the full nonlinear model's exact initial parameters. In one replace the two tanh activations by the identity. The coordinate change is then linear with a shift affine in the command. In the other zero the command inputs to the two shears, retaining nonlinearity and giving the same sensor map for all commands. Some input weights in the global variant have zero gradient. The propagation matrices still depend on the current drive and mode in both controls. Also train SwiGLU and full feedback Transformers with the standardized timestamp in the embedding. The pilot used unscaled timestamps.

Compute three additional affine alternatives from training data. One is a least-squares fit to all response labels. Two use only the predicted responses of the two Transformers on the first 2,048 training sequences, following the [projection procedure](time_input.md). These give a test of whether more than an affine projection is needed. The signed policy always uses [the shortest combination and a nonnegative time path](transport.md). Grouping positives before negatives on the same weights is an exploratory stability check. Keep every result, with ID failures and any nonfinite outputs marked. Predictions for sources, projections and changes of execution all stay separate.

## Decisions

The endpoint is the root of the average of low and high free-rollout MSEs on a matched block. Each world has a separate fit. For the **sensor and twist** tasks, compare the learned command-conditioned nonlinear model with six comparators each, at a duration of 1.5. Use one family of twelve comparisons.

1. The 32-parameter affine model.
2. The same neural architecture with both shear activations linearized.
3. The nonlinear global sensor model.
4. Least squares on every training label.
5. The affine projection of the standardized feedback Transformer.
6. The midpoint bound for the same pair of systems under a fixed training interval. Both laws agree exactly at unit intervals before the change to varied sampling. This is an information reference.

Use paired differences in RMSE, comparator minus candidate, over 12 independent blocks. Report two-sided exact sign-flip tests with Holm correction over all twelve contrasts and individual paired 95% Student intervals. Require a positive lower bound, adjusted p below 0.05, at least 10% mean reduction, no mean reversal at 1.125, and both ID gates in both worlds on every block. For a projected model require the Transformer and its projection to qualify. For the midpoint comparison require only the candidate to qualify. A missing or nonfinite result precludes a win and counts as p = 1 for adjustment. Report the ID, inside, near, primary, double and combined drive and duration endpoints even on failure. Use the plain law, the separate drive shift, the SwiGLU projection and the alternate order descriptively. The same training draws and commands underlie all three task types. Repeated conditions within a block are not additional samples.
