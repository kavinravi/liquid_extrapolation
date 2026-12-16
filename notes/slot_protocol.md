# Can the same virtual measurement stand in for every sampling time?

16 December 2026 UTC · [Baseline and timing](spin_protocol.md) · [Geometry](spin.md) · [Model calls](../scripts/sector_transfer.py) · [Exchange](../scripts/slot_export.py) · [Checks of evidence](../scripts/slot_contrasts.py)

These are secondary interventions on the exact policy maps used in the [rotation study](spin_protocol.md). We have seen its comparisons, including how much it mattered to lose the earliest sampling time. We have not inspected the values after these interventions. We want to locate a failure in the *use* of a calibration. Under the known transport conditions, the three measurement choices are mathematically equivalent up to rotation. Our models cannot all be respecting that equivalence. If a model can match a query to one calibration direction, is that sufficient to match it to the other directions?

## Method

Index the physical observation times $i=0,1,2$ in increasing order. At time $i$ the response is the scalar product of the gains with a vector of angle $60i$ degrees and length .8, plus noise. Fix a virtual time $a$. Instead of asking how well the measurement at $i$ answers the real question, ask how well the measurement at $a$ would answer the same question rotated by $60(a-i)$ degrees. The calibration commands in that second question are the original canonical ones. Its **single candidate reading** has exactly the needed rotated signal vector. The physical reading still comes from the chosen available time. No measurement from the virtual experiment is used. Identical response laws, noise levels and isotropic gains justify the equivalence. The model gets extra structural information in the form of this transformation. It does not follow that systems outside this class admit it.

Let $g_{aj}$ be the original predicted variance reduction and $c_{aj}$ the signed coefficient on virtual option $a$ at orientation index $j$. Preserve the request and turn direction. Define
$$
 v_i^{(a)}(j)=\operatorname{sgn}(c_{a,k})\sqrt{g_{a,k}},\qquad k=(j+60(a-i))\bmod 360.
$$
Select the available $i$ of greatest absolute value and use its sign. Break ties by earliest time, keep exact zero as a coin. Maxima of a single row are selected using the original gains to avoid introducing artificial ties through square roots. Use the saved 360-entry tables for each turn and request.

* **First** uses $a=0$, the primary choice motivated by the earlier omissions. **Middle** and **Last** use $a=1,2$.
* **Average** uses the arithmetic mean of all three signed square roots for each candidate before choosing. This combines three equivalent views, allowing cancellation on sign disagreements.
* **Wrong** reverses the angle adjustment while using First. This breaks the physical equivalence while keeping the number of scores consulted and the calibration position fixed.

Compare against **Original**, which uses the unmodified predictions for each position. All five interventions operate on already calculated scores with no refitting. Each physical trial still needs one measurement. An unavailable time can be used as a virtual coordinate. It cannot be selected to make an actual reading.

## Evidence

Use the original 32 draws, 39 policies, two alignments, every deletion and both delay settings of the preceding protocol, including its bound on rounding slack. Retain the entire result for each draw. For full availability, also calculate the worst correlation of a deterministic calibration over all orientations, without a random rotation. For this diagnostic widen each arc by half a degree on each end to account for query rounding and take the worst over all entries. Record passes on both information limits for each fit, leaving the same numerical buffer as before.

Test two outcomes at slow cap .25, the worst omission under Fixed and under Varying. In each of the two alignments and on each outcome compare every intervention against Original and the passive limit, all unordered policy pairs for each of the five interventions, and First against each other intervention for each policy. Apply the [same paired rules including a full Holm correction](spin_protocol.md#evidence-rules) to $4(5\cdot39\cdot2+5\cdot741+4\cdot39)=17{,}004$ contrasts. Descriptive results on other settings do not enter the tests. Check the sign of any effect large enough to support a conclusion against the bound on numerical error.

The primary test is the two-stage Transformer in both blocks on Raw at Fixed. First must pass every qualified draw, meet the comparisons with the passive bound, Original and Wrong, and beat its own untrained version to attribute a recovery to learning. A claim of an improvement of the graft over SwiGLU requires that paired comparison separately. Apply the same rules for results on other encoders where the same controls are available. Distinguish successes on Varying and with a known time shift. Require a numerical control comparison for any advantage over that control. Estimating the delay from data, solving unstructured calibration and learning the coordinate change itself are outside this experiment.

Use one CPU thread with CUDA hidden on each host, at most 15 minutes for each pass, 1 GiB private storage. Repeat the export directly from all signed coefficients and gains, checking the source receipts, reconstructed original choices and exact table equality. Keep all results, including every per-request choice. Run the complete analysis twice locally.
