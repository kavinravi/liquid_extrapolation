# Does contextual motion help when the drift changes?

15 December 2026. [Pilot design](planar_pilot.md) · [Frozen replication configuration](../configs/planar_replication.json)

After the 144-fit pilot on 54991, keep all 18 architectures with the same initialization, optimization, sequence lengths, data budgets and eight dynamics. Average pilot Switch RMSE was 1.178 for Liquid and 1.180 for GRU, .254 for Field and .201 for each of its two variants with a learned drift correction driven by Liquid and GRU. Correcting the drift appeared more favorable on Oblique than on Unit. Treat this as a hypothesis. Do not gate the replication on the result.

## Comparison family

Use 32 fresh draws, 55101 through 55132. Each draw generates new fields, sensor, case banks and fitting seed. Each command uses an independent field parameter stream. The two drifts of a given family share the same nonlinear coefficients within a draw. Keep the draw as the paired unit for all tests. The eight individual panels are the four families times the two drift designs. Also pool all four families within each drift and finally all eight cases, giving 11 panels. Pool by taking the square root of the mean squared error across worlds with equal counts, separately for every metric on each draw.

For each panel compare the following pairs at Switch, the same initial positions, time per token and labels protocol as ID with the final two commands reversed. Full records and other metrics are descriptive.

1. Liquid versus SwiGLU and GRU. CfC versus GRU. Shear versus each of the other seven large architectures including standalone GRU. Ten contrasts.
2. Field versus each other physical model, and versus SwiGLU, GRU, Liquid and Shear. Nine contrasts.
3. Each Context model versus Field and its own unmodified Transformer. Eight contrasts.
4. Context Liquid versus the three other Context models. Context Shear versus Context SwiGLU and Context GRU. Five contrasts.

For each comparison report the control minus candidate Switch RMSE, and that change minus the corresponding difference in ID. Additionally for each of the four Context models, compare the gain over Field on Oblique minus its gain over Field on Unit. Do so within each of the four families and on the pooled drift panels. These are twenty interaction tests. A difference here may reflect the initialization convention. It is not a claim of causal transfer outside the specified randomized design.

One family of **724 two-sided paired sign tests** on 32 draws. Every contributing model and system must pass the ID requirement on the first fit for all draws or the adjustment uses probability one. Do not drop any result. When testing, remove exact zeros only from the sign count, using probability one for all ties. Require Holm probability at most .05, a strict majority over 32 draws, a marginal 95% paired Student interval strictly in the same direction and absolute mean effect at least .001. Switch decisions additionally need 10% of the larger of the two mean RMSE values. For the extra benefit over ID require agreement with the direction of the primary decision. Interaction decisions require a mean magnitude of at least .01 and the same statistical conditions. Use symmetric criteria in both directions.

## Computation

4,608 fits. Use four low-priority CPU threads on four independent shards for at most 70 minutes each. Then allow 30 minutes to regenerate scores and verify replay. Allow 10 GiB private storage. Preserve any failures. No GPU. A separate plan is needed for any fit of the dynamical equations, change to a solver after training or training perturbation. No held-out splits from the original study are used.
