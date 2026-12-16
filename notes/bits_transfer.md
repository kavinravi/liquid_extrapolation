# Can a single comparison tell which recorded change will be larger?

16 December 2026 UTC · [Information limit](one_bit.md) · [Matched device records](gap_data.md) · [Recorded water levels](tank_transfer.md) · [Simulation training](commission.md) · [Design](../scripts/bits_transfer.py) · [Measurements](../scripts/bits_data.py) · [Analysis](../scripts/bits_contrasts.py) · [Tests](../tests/test_bits_transfer.py)

A recorder can send only one bit about two anonymous signals. It knows the upcoming command schedule. The user asks which signal will change more over **one** future interval. Can it select one useful historical comparison in light of the request? This is an offline test of timing information. All endpoints come from recordings. Channel comparisons and the one-bit restriction are constructed. No experiment is conducted on physical equipment.

The [simulated precursor](sensing_transfer.md) has a constant 25% lower bound for an unknown request. Here the empirical bound can be much smaller. We chose this follow-up before seeing any precursor scores, shared-model scores or differential voltage scores. We know the water pilot and the earlier single-signal numerical pulse tests. Do not evaluate on the signal values until the original [differential test](gap_confirmation.md) has closed. All choice maps can be prepared now since they use only the 44 public schedules.

## One sign per question

Use the three [voltage panels](gap_data.md), preserving cell assignment, partner mapping, commands and clocks. In every window take the twelve calibration levels and four future levels at the specified endpoints. Use the original double precision values. Take the difference of the two individual recorded trajectories within each pair in mV. In Water take the [same eleven starts and ten repetitions](tank_transfer.md) as in the forecast experiment. Compare channel 1 with channel 2 within each run, using the original units, twelve calibration levels and three future levels. The comparison on water measures which level changes more in the recorded units.

Let $d$ be this difference vector. Present every anonymous pair in both orientations with equal weight, negating all its differences for the other orientation. A question specifies two distinct endpoints in increasing order among the present and the three or four future endpoints. All 6 or 10 questions have equal weight. The desired answer is the sign of the **change** of $d$ between them. For each question separately a recorder can choose a pair of times in the twelve historical observations, including the present, and learn the sign of the change of $d$ between those two times. No earlier answer, absolute level, gain, polarity or signal name is available. Changes with magnitude at most $10^{-9}$ in the indicated units are ties. Encode a comparison tie by a fair coin. It conveys no extra symbol. Score a tied decision or true tie as half a mistake. Weight by the absolute true change for the output forgone, which is zero on true ties.

## The public plan chooses the comparison

Apply each [frozen encoder](../scripts/frozen.py) to the single sequence of setting levels, mode zero and elapsed times. Use ordinary seconds divided by eight for voltages as in the differential study. Use Hold for Water. No model sees measured levels in this step. Generate the feature vector $x_j$ for each of the 66 possible comparisons by subtracting earlier from later features. Generate $v_i$ for each requested future change in the same way. For $p$ features choose the first lexicographic $j$ maximizing

$$
S_{ij}=(v_i^\top x_j)^2/(\|x_j\|^2+.001p).
$$

Multiply the reported bit, written as a sign, by the sign of $v_i^\top x_j$, breaking zero ties fairly. This is the signed linear prediction rule of the [timestamp test](sensing_transfer.md) for differences. A passive rule picks just one $j$ for all requests by maximizing the sum of $S_{ij}/\|v_i\|^2$ over requests with nonzero norm. Its prediction coefficient can still use the actual question. The recorder's only private message is the one comparison result. All outcomes for the different questions are evaluated from fresh access to the same record. They cannot be combined to answer a question.

Use the 27 Ridge methods from the source study, five corresponding initializations, the 180 generic filters, the 392 known physical responses, the setting itself, and a response bank with the setting, its cumulative area divided by 16 and four first-order filters initialized at the initial setting. For that last bank use timescales .5, 2, 8, 32 in units of eight times the model clock, as in the [voltage control](../voltages/response.py). All alternatives use the same comparison rule. Hold the model weights fixed. Use the exact command file produced by the data reader, SHA-256 c732e347519507aff518373490891c549d83aa39d85894847f67142f29be1b55.

## Can even the ideal choice of a question-specific comparison help?

Compute the following optima separately for each voltage edge and public command window, or each water start combining all repetitions. These oracles may know even the identity of the voltage edge. They do not know the randomized orientation. Use the same equally weighted cases within each group.

* **Bit** gives the recorder full future outcomes but asks for just one bit before learning the requested interval. Use the [exact finite enumeration](one_bit.md) over 32 or 512 patterns. This is a lower bound on error and loss for ordinary one-bit storage with a late request.
* **Best** restricts the recorder to one historical comparison chosen before the request. Optimize that choice and the decoder on the very test cases. **Adaptive** lets it choose a different historical comparison for each request under the same privileged information. Neither may choose a different comparison for every private trajectory.
* To compute these last two values, let $X$ be the matrix of signs of the 66 comparisons and $Y$ the matrix of desired signs. Both have one row per example before the orientation flip. A decoder for one binary sign can preserve or invert it, or ignore it. The last choice cannot improve the result by symmetry. Thus the best aggregate contribution is given by the absolute entries of $X^\top Y$. Take the maximum row sum for Best and the sum of column maxima for Adaptive. Subtract the result from the number of entries of $Y$ and divide by two to get the minimum number of mistakes. For output loss use unthresholded differences with ties zeroed, replacing the count by the sum of absolute targets. Verify the order of the bounds and all model risks. If Adaptive is already higher than Bit, no method in this comparison class can beat Bit on that panel.

## Evidence

Use the mean mistake fraction and total absolute output forgone divided by total absolute output difference within each edge or water start. Average those risks equally over 24 edges or eleven starts. The primary test concerns Rapid and the Ridge two-stage Transformer in both blocks. Require beating Bit on both risks, the method's own passive choice on both and chance on both for a claim that knowing the question unlocks a useful one-bit decision. Require both comparisons to the ordinary Ridge Transformer for an advantage of the graft. Check training against initialization and any comparison to the numerical alternatives using both risks separately. All other panels require their own results. The independent units are 32 new paired training draws on a fixed set of recorded signals. Omit every edge incident to one device in turn and each of the four device types. Omit each water start. Require retention of the direction of each effect.

Compare every pair except fixed versus fixed on active and passive mistakes and normalized loss. Add each network or initialization against Bit, its own passive answer and .5 on both risks. One Holm family covers $4(624\cdot4+32\cdot6)=10{,}752$ two-sided exact paired sign tests. Use the [water decision rule](tank_transfer.md) with all ordinary gates, strict sign majority, unadjusted paired 95% Student interval in the same direction and magnitude at least .02 and 10% of the worse mean for both directions. Record disqualified outcomes. This study does not establish performance on a new population of instruments.

Use one low-priority CPU thread with GPUs disabled for up to 30 minutes per pass and 4 GiB private storage. Record and verify the choice, reduction in variance and regression coefficient for every interval before scoring. Keep per-case responses and forecasts private. Require exact replay of all arrays and the score file, plus agreement of battery commands with the published templates. The following commands are run separately for each source study on its host, then once per combined analysis locally. Only the last step is needed for the compact tables.

~~~sh
python -m scripts.bits_transfer "$study" bit_schedule.json "$out" --record
python -m scripts.bits_transfer "$study" bit_schedule.json "$out"
python -m scripts.bits_contrasts --record
python -m scripts.bits_contrasts
python -m scripts.bits_contrasts --compact
~~~
