# Same hidden state, different history

16 December 2026 UTC. [Matched queries](deadlines_transfer.md) · [New construction](../scripts/detour.py) · [Replay](../scripts/detour_transfer.py) · [Checks](../tests/test_detour.py) · [Paired tests](../scripts/detour_contrasts.py)

## Question after the first result

On the average of the first and third lag in the earlier experiment, feedback made about 2% errors at the long deadline when the histories ended with different commands. It made about 41% when those commands were identical. However, the earlier experiment also changed the latent differences between items. An approximately fivefold drop in the typical gap could account for the failure. And in the easier condition simply negating the sign of the last command difference gives the short answer, while its magnitude contains information about reversals. That cue is available to someone comparing both histories. A forecasting network sees them separately.

Can we hold the physical state of **each** item exactly fixed while changing the commands that led there? Does it cost more to change the past than to reduce the signal by itself? These are new questions on existing training draws. The analysis below was fixed after the matched experiment and before any of the trained models were scored on the new problems. It is a check on a secondary finding with fresh stimuli. It cannot replace a test on new weights.

## Construction

For each of 32 training draws generate 128 paired problems with stream [913820, seed]. Use the three sensor readings, all eight networks, the linear and quadratic fits on the original training bank, and the same rates, timing distributions, crossing-time distributions and matching equations as [before](deadlines_transfer.md). Each case has the same reading at time zero and the same two outcomes after a short wait. Only one of the pairs switches at the long wait. The letters below denote matrices at a single draw of eight durations.

Let $M$ take eight commands from rest to a final state. Compute $M$ by differencing the analytical step responses. Write $d$ for a required perturbation of the three coordinates. Let $v=M^+ d$ be the minimum-norm solution and $w$ the corresponding solution with zero last entry, using only the first seven columns. For both pairs and both members use a common scale that makes the largest absolute coordinate .62. Let $b$ be this scale for $v$ and $a$ the smaller scale for $w$. Check $b>a$.

1. **Large** uses $b v$.
2. **Small** uses $a v$. The magnitude of the difference alone changes. The mean history, present measurement, future commands and times stay fixed. The true gap is multiplied by $a/b$.
3. **Shared** uses $a w$. The last command is common to every member. All three hidden states of every member at the end of its history agree with Small. The earlier commands must compensate for the change to the last one. This comparison cannot attribute a change to the last command alone.
4. Create a second version of each of these three by drawing independent Gaussian vectors per member, multiplying by $I-M^+M$ and normalizing to maximum absolute value .32. Add the same vector to the corresponding member across versions. It contributes no terminal state. The version called Shared with noise now has a random last-command difference, independent of the reversal label given the times and rate. Noise here means a physical change in earlier commands. All readings remain exact.

Set the mean command at each position by a uniform draw in the largest symmetric interval that holds every variant within [−1, 1]. Use the same center for all six variants. Check the full three-dimensional state and future observations within $10^{-12}$, then use identical labels within a given scale. Independently verify superposition, matching and normalized perturbations. On development seeds 887171–887195, with 192 examples per draw, median small-to-large ratios were about .19–.22. The tests use seed 815223. No trained checkpoint was used for development.

## Decisions

* On Average expect the original five-part criterion for feedback on Large. For a result robust to unrelated histories, require the same five tests after the random perturbation to Large. To retain the original distinction from timed GRU and timed affine, require wins on both the long balanced error and its increase from short against each in both versions. Evaluate ordinary SwiGLU and all other comparisons as well. If the criterion fails in a condition, report which component fails.
* We predict that feedback will make more long errors on Shared than on Small for Average. A result here rules out the claim that reducing separation alone accounts for the cost of a common final setting on these pairs. We also predict more long errors from adding the random perturbation to Small. Report the change from Large to Small separately. Lack of a detected difference cannot establish invariance.
* Use [the previous error definitions](deadlines_transfer.md) and forecasts at the short deadline, long deadline and long deadline in two equal calls. Additionally report the fraction whose predicted order differs from Large or Small, whichever has the same true gap. Count any change of tie status as a different order. Report the RMS change in the predicted gap divided by the RMS true gap. These two quantities are descriptive.

For each of three readings and six presentations, compare ten methods against .5 on short overall error and four long errors (overall, reversals, stable, either). For each method compare long against equal halves. For all 45 pairs compare overall error on the long wait and its change from short. Within each of three readings and ten methods compare the two overall errors separately for seven presentation pairs (add noise in each of three, compare Large with Small and Small with Shared, each with and without noise). This gives one family of $18(50+10+90)+3\cdot10\cdot7\cdot2=3120$ tests. Use all 32 paired draw means, two-sided exact sign test excluding ties, Holm adjusted probability at most .05, unadjusted paired Student 95% interval of consistent sign, strict majority of all draws, all involved ordinary validation gates and a minimum difference of five percentage points. A case missing a gate gets probability one.

## Resources

Use a single ML2 CPU thread with CUDA hidden. Keep each of two passes under 40 minutes per cohort. A check on untrained models took 3.50 seconds for one task and draw locally. Allow 2 GiB scratch and 1 GiB compressed. Save all histories, measurements, latent states, future outcomes, network predictions including intermediate calls, regression coefficients, wall time and checksums. Replay exactly. Do not inspect the scores until both groups are verified.

~~~sh
python -m scripts.detour_transfer sweeps/chain_a sweeps/detour_a --record
python -m scripts.detour_transfer sweeps/chain_a sweeps/detour_a
python -m scripts.detour_transfer sweeps/chain_b sweeps/detour_b --record
python -m scripts.detour_transfer sweeps/chain_b sweeps/detour_b
python -m scripts.detour_contrasts
~~~
