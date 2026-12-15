# Longer intervals from a model trained at one duration

14 December 2026 UTC. Written after [the two- and four-call study](offgrid_protocol.md), before measuring these new cases. Reuse the 240 saved networks and their original ID gates. This is further synthetic development. Frozen weights allow a comparison without changes in training compute. The purpose is to locate the point at which more calls to a learned map stop buying predictive accuracy.

## Grid

Use 128 new sequences with 24 commands per system and per seed. Generate drives and modes with the existing generator and stream $1,838,000,000+8s$, where $s$ is the fitting seed. Use the same exogenous stream across systems and times. Round the controls to binary32 before simulation. Use a nominal duration of 0.24 and fixed multipliers 1, 1.5, 2.5, 3.5 and 4.5. Use binary64 for the physical labels on the actual stored controls. Check the closed forms for the two linear systems by subdivision, and the numerical solutions by doubling RK4 substeps. Save differences and refuse to interpret a comparison if the maximum label discrepancy exceeds $10^{-5}$. Increase solver precision if needed. No observations enter after the start.

The main shift is **2.5 nominal steps**. That is 0.60 seconds per command. This new multiplier is the smallest one in the study that permits a sixth-order nonexpansive step under the [theorem](staged.md). Later multipliers are stress tests. Check the new unit grid and require both the original ID condition and new unit RMSE below half the zero predictor's. Hold the encoder context fixed for all internal calls. All weights, controls and hidden states passed to the networks stay in binary32. Generate method coefficients once per actual normalized multiplier with exact rational arithmetic, then convert to floating point. Keep the fitted affine models as a numerical control.

## Methods

Let $t=k+r$ with $k$ the integer part and $0<r<1$. The output is always fed back into the next command.

- **Unit** ignores duration. This replicates the training operation.
- **Blend** evaluates the first $k$ steps and takes the fraction $r$ of the next displacement.
- **Repeat then two** takes $k$ ordinary steps followed by the two-call staged rule at $r$.
- **Repeat then four** takes $k-1$ ordinary steps followed by the four-call staged rule at $1+r$.
- **Full staged** uses the nonexpansive construction with $2(k+1)$ evaluations at multiplier $t$.
- **Full Newton** interpolates $2(k+1)+1$ points of the discrete orbit at $t$, using the same number of calls as the previous rule.

Use a single nominal update on the unit grid. Record the number of calls per command, elapsed time, all outputs, overall RMSE, RMSE relative to the zero reference, terminal RMSE and peak position. A smaller error than the zero reference is required for a practical success. Distinguish number of map evaluations from wall time.

## Planned analysis

The single Holm family contains 24 tests. For each event GRU and event feedback network, and each of the four systems, compare full staged against blend, repeat then four, and full Newton. Use control minus full staged RMSE on the 2.5 grid, 12 paired seeds, a two-sided exact sign randomization and a 95% paired t interval. Require no missing, retried, nonfinite or ID-unqualified comparisons, mean reduction at least 10% of the control, lower bound above zero, Holm $p<0.05$, at least 10% improvement on zero and no mean reversal on the new 1.5 grid. Include the shift at 3.5 and 4.5 and the pointwise models descriptively. A stability guarantee for nonexpansive maps cannot be assumed for these free gated cells. No inference about measured data follows.
