# Interventions on the interval sensor

14 December 2026 UTC. Follow-up development plan after inspecting [one seed](../results/sweeps/exposure_pilot_scores/scores.csv). The exact means of three recurrent laws were accurate after changing duration in a standalone predictor. Putting them in the ordinary residual attention trunk gave much larger error. In a separate diagnostic the coupled affine control learned little dependence of order effects on the prefix. Two explanations to test are that the attention readout disrupts the interval means and that the chosen coupling is too restrictive.

## Which parts of the architecture preserve an average?

Re-use the [four pilot data banks](exposure_pilot.md), seed, width, steps and optimizer. Compare the three laws with two new contexts.

- **Event** supplies the current drive to the same two attention blocks and gives each new run of identical drives one position and one key, via the [existing mask](../extension/flow.py). The duration enters the recurrence only. Test three heads. The first retains the residual context and LayerNorm. The second removes the direct context and keeps LayerNorm. The third uses a bias-free linear function of the measured channel means. Position and duration access are identical across these heads.
- **Point** uses the deeper feedforward encoder of the existing pointwise controls without any cross-token attention. Predict with a bias-free linear readout. This tests the effect of context with a larger coefficient network than the original direct model.

For the event context each occurrence of a repeated drive has the same embedding. All its keys, relative distances to the retained keys and attention inputs remain unchanged on subdivision. Thus each normalized context, including later contexts, is invariant by induction through the attention blocks. A pointwise encoder has the same invariance. Exact evolution with these contexts and a linear readout preserves the time-weighted average on joined intervals. LayerNorm and the final residual bypass together need not preserve it. A training sequence almost surely changes drive every time under ideal real-valued draws. This lets us measure reaggregation on unchanged commands separately from prediction on entirely new sequences of commands.

## A second noncommuting control

Use an exact, contracting affine system with input-conditioned eigenvectors. The center $m$ and $a,b$ use the [original transforms](exposure_pilot.md). Set $\lambda=a+b m^2$ coordinatewise. Use the last $d-1$ raw logits of $b$ after prepending one and normalizing to a unit vector $v$. With $R=I-2vv^\top$, set
$$
 \dot h=-R\,\mathrm{diag}(\lambda)\,R\,(h-m).
$$
The terminal and average maps are the diagonal formulas in the reflected basis. Since $R^2=I$ and $R$ is orthogonal, this contracts differences with a common input in Euclidean norm. The state need not stay in the cube. This uses all the same parameters as the diagonal arm. A single reflector can mix all channels and permit both signs of interaction, though it does not describe arbitrary eigenvectors. Compare in each new context and with each of the two original direct heads. Use the [same reflection implementation](../contractive/__init__.py) as the earlier radial model.

The [configuration](../configs/interval_controls.json) adds 72 fits. Confirm bank identity with the first pilot, parameter equality at initialization within matched sets, independent matrix evolution and averaged outputs. Record primary and secondary errors as before. Also report the conditional error for transport of independent fair signs using the [previous scorer](../scripts/exposure_scores.py). This uses the stored mean speeds as truth. For that diagnostic alone clip predicted deviations to $[-.9,.9]$, recording the count. Use the same CPU limits as the first pilot. This is a design diagnostic on an already inspected seed. Select any new comparisons before the replication.
