# Can a learned model select the right one of three times?

16 December 2026 UTC · [Problem and proof](sampling_times.md) · [Model calls](../scripts/sector_transfer.py) · [Analysis](../scripts/sector_contrasts.py) · [Tests](../tests/test_sector_transfer.py)

We have seen the results of the random [sensing experiment](sensing_transfer.md) and the [delayed-attention comparison](delayed_attention.md). On the former, choosing when to read a sensor helped on familiar delayed systems. A two-stage fixed filter did better than the two-stage Transformer. This experiment asks if that finding predicts success on a different family chosen for an analytic check. All choices here precede applying trained models to these inputs. The shift and geometric controls know properties of the new domain. We tested both geometric rules on a software grid and the mechanics with an initialized network. A software run with all fixed controls checks finite scores and array sizes only.

Use [the three-time design](sampling_times.md) with $A=.8$, $\sigma=.005$ and $b=.25$. Each of the first three groups of three commands has direction 0, 60 or 120 degrees respectively. A final group has zero command. Positions last .25. Allow readings only at endpoints 6, 9 and 12. For each source draw use 360 program orientations at one-degree spacing with a single independent continuous uniform offset in [0,1) degrees from namespace 961127 and the source seed. Use both directions of the quarter turn and both requests at every orientation. An orientation with one particular quarter turn counts as one program. These redundant rotations resolve coverage of the circle and never count as independent draws.

Use the same 27 trained models, five initial states and five fixed controls as in sensing. Use the identical two-channel variance-reduction and sign rule, selecting the earliest maximum among the allowed times. Use .625 per stage of the action. Treat an exactly zero signed coefficient as a coin flip. Run each method twice.

* **Raw** uses the programs and calibration inputs as given.
* **Shifted** knows the minimum transport time and removes .75 units from the end of every evaluated prefix. For the actual timestamps read model features at input endpoints 3, 6 and 9. For the action give it only the first .625 and the next .50. It still must choose one of timestamps 6, 9 and 12 and sign the reading. No sensor value is used in the selection.

For both alignments add a filter-free **Second** rule choosing the nearest line assuming only the second command matters, and the analytic **Midpoint** rule. Reverse signs when required. The former misses just over 11% of programs in the dense-grid software check of joint coverage. The latter has a continuous guarantee by construction. All methods see the same candidate programs and possible timestamps.

## Scoring and interpretation

For the signed unit line selected by a rule let $a\in[0,\pi]$ be its usual angle to the midpoint of a request's possible contrast arc. The lowest signed correlation is $R\cos(\min(\pi,a+\delta/2))$. The cap accounts for an interior antipodal direction. Score a vanishing coefficient at zero correlation. Integrate the gains and noise exactly, with no observation draws. Compute the worst-case error and normalized loss for each request. This allows a different adversarial delay distribution for different requests. These summaries can be conservative for one fixed unknown device.

A program is covered if **both** requests beat **both** passive information limits for every admissible delay distribution. This is equivalent to each worst correlation strictly exceeding $1/\sqrt2$. Record the fraction of uncovered programs, uncovered individual requests, average worst error and normalized loss, maximum error on the angular grid, error with the other request's timestamp but the actual request's sign rule and frequency of switching times. Count the draws with complete coverage. The grid alone cannot certify an unsampled orientation.

Primary method is Ridge two-stage in both blocks. Address Raw and Shifted separately. Seek less than 10% of programs uncovered and lower error than using the other request's timestamp. To claim full coverage of the evaluation require every program in all 32 draws and all ID checks to pass. To credit training require lower uncovered fraction and lower average worst error than initialization. To credit the graft over each alternative require both measures against that specific method in that alignment. To credit supplying the delay require both measures to improve over Raw. An improvement after alignment alone cannot support transfer without the timing information.

Use the source ID qualification and [sensing decision rules](sensing_transfer.md#evidence-and-resources), including exact two-sided paired sign tests, Student intervals, 10% relative margin and .02 absolute margin on all fractions and errors, .01 on loss. Use a single Holm family. Compare 39 methods in all unordered pairs on uncovered fraction, maximum error, average error and loss, at each alignment. Compare every method at each alignment with .10 uncovered, .25 maximum error and the other-request error. Compare the two alignments for all 37 non-geometric methods on the first four scores. This gives $2(741\cdot4+39\cdot3)+37\cdot4=6{,}310$ tests. The maximum test concerns a distribution over draws. It cannot certify every draw.

## Resources

Reuse the two original commissioning cohorts on one low-priority CPU thread, 30 minutes per pass per cohort and 3 GiB of private records. No additional training or GPU work. Preserve every program, midpoint, weight identity, gain and signed prediction coefficient for each available time, all choices, analytic worst correlations, coverage, source hashes and timings. Require exact replay of each array and score and validate every source trial. Combine cohorts before inspecting scores.

~~~sh
python -m scripts.sector_transfer "$study" "$out" --record
python -m scripts.sector_transfer "$study" "$out"
python -m scripts.sector_contrasts
~~~
