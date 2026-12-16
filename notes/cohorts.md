# Can a frozen Transformer make the same comparison?

16 December 2026 UTC · [Problem and lower bound](peer_scale.md) · [Original early fits](shares.md) · [Forecasts](../cohorts/__init__.py) · [Source checks](../scripts/cohort_weights.py) · [Analysis](../scripts/cohort_contrasts.py) · [Tests](../tests/test_cohorts.py)

We saw that ranking the observed common level divided by the absolute difference against 127 references succeeded across five populations. We have also seen the performance of the original share_a and share_b models without any references on different cohorts. Can we obtain a similar ability to anticipate reversals using those trained models? Can a different output of the **same** network do as well? The reference population, comparison rule and early training supervision are supplied. There is no learning from peers or from late decisions, and no discovery of the comparison rule by the model.

## Fixed weights and new equipment

Use all 32 original training draws. Use both Signed and Folded versions of eight encoders. At equal scaling take ordinary SwiGLU, feedback relaxation, GRU, affine relaxation, CfC and the two-layer MLP. Include SwiGLU and feedback without attention. No retraining. Verify the trial digest and original weight hash of each of the 512 models. Require the original six outputs on the original feature convention. Check ordinary ID performance on fresh cases with seed increased by one million. The ID gate is the original RMSE of the .40 raw prediction less than half the zero error. Compare the ID sign of the .40 ratio and the test choice at .80 only as a diagnostic.

For each draw, take 256 independently generated cohorts from **each** of the five simulations in the [peer test](peer_scale.md). Use a new namespace 982601 indexed by training seed and panel. In a cohort 32 independent target draws each contribute the four matched alternatives. They all face a single independent panel of 127 unlabeled devices. We observe the common and differential measurements at .40 from separate tests. Gain on the common channel only is log-uniform from 1/16 to 16 and shared by the whole cohort. Original records on a target, including matched alternatives, can never enter the reference data. Across targets in a cohort the errors will be correlated. Each cohort costs 254 extra early readings. Earlier references were independent for every new target.

Rescale each measured channel independently by the median absolute reading in the original training data divided by the corresponding median among the 127 references. Use this same transformation for all references and targets. Each prediction on a calibrated pair passes separately through the original model. The unknown common gain cancels in exact arithmetic. The input to this algorithm contains no explicit ratio of the target measurements, gain, governing law, order or test outcome. The labels and raw measurements preserved in the scoring record have no path to the network. Their first two fields are zero on every reference. We retain the raw reference pairs and simulated gain to permit rescoring.

## Six uses of a frozen model

Let $a,b$ be the predicted differential readings at .30 and .40 and $r,s$ the predicted ratios then. Ignore the .375 outputs. Let $e$ be the sign of $a$. Use $e$ for the early answer. The four ranking methods flip this answer if the following score on the target is smaller than the median of the score on the reference devices.

| Method | Ranking score |
|---|---|
| Ratio, primary | $es$ |
| Level | $eb$ |
| Trend | $e(5s-4r)$ |
| Raw | $e(5b-4a)$ |

For Project and Original use the sign of $5s-4r$ and $5b-4a$ directly at the later deadline. These still have access to peer channel scaling. Compare with the analytical angle and common-only decisions on the observed inputs. Ties are fair independent choices. Include cases with negative common readings. Report early and late mistakes, the chance of at least one error on switching and stable targets separately, and late ties.

## Predictions before seeing the new neural outcomes

Primary model Signed equal liquid, primary method Ratio. We predict it will beat 25% late error, with early, switching and stable errors less than 50%, **on each of the five panels**. Require a two-point improvement on each test. Under the gain prior the independent earlier simultaneous lower bounds for any single-device rule exceeded 26% throughout. Compare to the separate additive limit of 25%, which also applies conditional on access to independent peers. Rate the observed advantage over Project on Shift and Compound to test the value of the second use of the references. Compare with Level to check whether the normalized output is needed. A result shared with ordinary attention or the standalone MLP cannot single out the liquid graft. For a graft claim require a late win over ordinary SwiGLU, affine and GRU in both signed and folded versions. For a practical superiority claim require wins against the directly observed ratio as well.

Use one matched unit per original training seed with its own fresh test cohorts, and one test family. For each population each of 16 models supplies one early and 18 outcome tests against their thresholds plus 21 comparisons of Ratio with the other five rules and two controls on the three later outcomes. The 120 pairs of models each have four comparisons for Ratio. Seven threshold tests cover the analytical references. Total $5(16\cdot 40 + 120\cdot 4+7)=5,635$. Apply the [same paired sign, 95% interval, 32-draw qualification, majority and Holm rules](shares.md). Use two percentage points as the minimum difference throughout. All analytical choices qualify automatically for their own threshold tests. Report every outcome, including failures.

Use the four free ML2 cards in two batches of 256 evaluations. Allow 60 minutes per worker for evaluation and 40 for exact replay, 42 GiB scratch and 25 GiB compressed. No source weights leave ML2. Stop on contention.
