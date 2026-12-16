# Can the controller reveal its sensor offset?

15 December 2026. [Pilot and equations](planar_phase.md) · [Intervention experiment](planar_context_replication.md)

The first regression on 54991 reduced mean absolute scale of the drift error from .1995 to .0127 and of the phase error from .2450 to .0148 turns over sixteen Oblique fits, measured by RMS within fit. All three sensor amplitudes were nonzero. It also increased mean ID RMSE from .0846 to .3296. Four of sixteen Joint models failed ID on Oblique. Keep all seven interventions, including the two changes that each separately failed ID on every Oblique fit. Do not conflate estimation of the parameters and prediction.

## Design

Run the same calculation on all 1,024 controllers in the replication, checking archived corrections against the earlier manifests. Four families with two drift conventions, four architectures and 32 paired draws. The prior and the newly corrected quantities share an identical fitted network and training bank. The test targets used to score predictions are immutable, and the simulator is used separately for parameter diagnostics. Only this study inspects parameter errors. This is an additional analysis on the same systems, with no joint claim over the other families of tests.

## Comparisons

Use the eleven panels of the [neural comparison](planar_replication.md). For every panel and each controller compare Joint to Full, Mean, Through, Rate, Phase, Shared, Refined and Drift, eight comparisons each. For each report ID, Switch, Short, Long and Chain RMSE. All five endpoints receive the full paired procedure, requiring first-attempt ID for both predictors on every system and draw of a panel. Use a strict majority, a two-sided 95% marginal Student interval of matching sign, a gap of .001 and 10% of the larger mean, Holm-adjusted two-sided sign probability at most .05. Decisions are symmetric. No over-ID margins for this study.

Separately compare RMS **drift error** and RMS **sensor phase error** after joint correction to the values before correction. These quantify identification errors, available even for models with poor ID fit. Apply the same magnitude, interval and sign rules to each, requiring finite complete results for every underlying fit, including all harmonics. No prediction qualification on these diagnostics and no identification of a predictor win through a diagnostic. For any nonestimable phase report the corresponding tests as unqualified. Retain the signed paired differences and unadjusted probabilities. Pool within draw by RMS in every comparison. One Holm family of $11\cdot 4\cdot(8\cdot5+2)=1848$ tests. All other summaries descriptive.

## Computation

Two low-priority single-thread CPU workers, 30 minutes each including replay, 2 GiB. Preserve all estimates and forecasts. Check results using the exact correction arrays and checkpoint hashes. No GPU.
