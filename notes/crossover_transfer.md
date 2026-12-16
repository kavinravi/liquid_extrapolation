# Can two readings predict a change in which input works better?

16 December 2026 UTC · [Device pairs](../scripts/crossover.py) · [Predictions](../scripts/crossover_transfer.py) · [Analysis](../scripts/crossover_contrasts.py) · [Checks](../tests/test_crossover.py)

A device has two input channels and one reading. At a short deadline its faster channel produces a larger reading. Sometimes that channel also has lower gain, so at a longer deadline the other is better. A model that always picks the same channel can reach at most 50% across the two deadlines in those cases. A model that always changes channels has the same limitation on the stable cases. The device can be tested once, with a single differential pulse, before choosing. The model has learned to forecast responses to one command at a time. Training contains no channel selection, simultaneous inputs, differential probes or reward.

The question is whether a **frozen** single-input Transformer and its learned representation can use that one experiment to make a correct choice for a horizon longer than training, even **before the actual crossover time**. These are simulated signals. The best action in each simulated case is known exactly.

## A matched first response

Take $h=.2$ and let $G_k(x)=1-\exp(-x)\sum_{j=0}^{k-1}x^j/j!$ for $x>0$ and zero otherwise. This is the unit step response of $k$ equal first-order stages in series in units of the stage time constant. Draw $s$ uniformly from $[1.1,2]$, $f$ from $[2.8,4.6]$ and $c$ from $[.43,.57]$, independently. Define $S(t)=G_k(s(t-d))$ and $F(t)=G_k(f(t-d))$.

| Response | Stages $k$ | Transport delay $d$ | Meaning |
|---|---:|---:|---|
| Direct | 1 | 0 | One relaxation |
| Cascade | 2 | 0 | Unobserved first stage |
| Deep | 3 | 0 | Two unobserved stages |
| Transport | 1 | .2 | Additional silent interval |

For **Flip**, let the two step responses be $A(t)=g F(t)$ and $B(t)=S(t)$ with $g=S(c)/F(c)$. For $t>d$ the ratio of derivatives $S'(t)/F'(t)=(s/f)^k\exp((f-s)(t-d))$ is strictly increasing. The ratio of integrals $S(t)/F(t)$ is its weighted average over $(d,t)$ with positive weight $F'$. It therefore increases strictly too. Hence $A$ wins at .3 and $B$ wins at .8 and 1.6. Calibration has ended by .4 in the two-reading case.

For **Stable**, let $A(t)=b F(t)$ and $B(t)=b S(t)$ with

$$
 b=\frac{g F(d+h)-S(d+h)}{F(d+h)-S(d+h)}.
$$

Since $d+h<c$ and $g<1$, $0<b<1$. Channel $A$ now wins at every positive-response deadline. Both devices have the **same differential reading** at $d+h$. This matching controls for using the size of a single reading to recognize the type of device. Check equality in double precision, then copy the shared samples exactly.

Each device appears twice. One version connects channel one to A and two to B. The other interchanges them. Use every combination of order, stage count and assignment at equal weight. The algorithms are never given these labels. No algorithm can use the other cases as unlabeled inputs.

## Available experiment and exact limits

Starting at rest apply $+1$ on channel one and $-1$ on channel two for $h$ and then hold both at zero. The output is the sum of the two contributions. For the first assignment the response at $jh$ is $p_j=D(jh)-D((j-1)h)$ with $D=A-B$. The other assignment has its negative. Read the first one, two, three or twelve endpoints corrupted with iid Gaussian noise of standard deviation .005. Use the same noise for corresponding positions across assignments, designs and methods. A fifth test, Tied, sends $+1$ to both inputs with all twelve readings. The pulse energy and observation count match the full experiment, but the readings are independent of the assignment.

Reset the system. The only action is to send $+1$ to one input until a deadline, leaving the other at zero. Choose whichever action gives a larger predicted output at that deadline. Use .3 (Short), .8 (Long) and 1.6 (Far) in one call per request. Split and Fine break the latter two into four and eight calls of .2 respectively. The learner sees the true durations. In the [source model](commission.md) training calls last .175 to .325.

* Tied permits at best 50% correct for either deadline. A forecaster ignoring the history also faces this limit.
* On the balanced set of Flip and Stable, a single differential reading gives at most 50% for Long. This holds even given the assignment, rates and delay. For Transport two readings give the same limit. Within each pair the Long choices are opposite and every visible input is identical. A shorter-horizon gain is possible at the same time.
* Let $\mu_+,\mu_-$ be two noiseless prefixes. An oracle knowing the two possible trajectories, denied only their equally likely choice, makes a minimum error $\Phi(-\|\mu_+-\mu_-\|/(2\sigma))$ because only noise along the line joining the two vectors matters. Record this lower bound when assignment is hidden and when order is hidden. Each bounds the corresponding average action error for Long. The bounds need not be achievable when both pieces of information are missing.
* When $m$ readings are available the sum through $m$ equals the noiseless step difference at $mh$. This telescoping identity provides a matched nonneural control at Long with four readings. The main test restricts access to the first **two**. Giving enough measurements changes the problem.

## From a one-input network to a two-input decision

Use the same 27 [frozen Ridge encoders and five initializations](rig_transfer.md), the .001 ridge parameter and mode zero. Compute the sixteen response features of each channel separately from rest. Concatenate the two representations and calibrate the readout to their one measured sum. Forecast both actions with the shared readout and take their difference. For prefix features $X$ and the difference between the two final query feature vectors $q^\top$, the map from history to that prediction is

$$
 m^\top=q^\top X^\top(XX^\top+.001\,p\,I)^{-1},
$$

where $p$ is the concatenated feature count. Use the same calculation for the fixed 180-response Filters and 392-response Pool from [the commissioning study](commission.md). Tied has identical column groups, which gives a zero map exactly. Verify the maps against two independent forward predictions. Every map is determined by the settings alone.

**Sum** adds all available pulse responses up to the requested time. Interpolate linearly for fractions of an interval and carry the last sum if observations end early. **Prior linear** knows the test generator, unlike any learned encoder. Use draw 590803 to simulate 8,192 independent parameter triples and all eight designs per triple. Fit the minimum mean squared error linear map from the clean prefix with the known .005 noise variance added to its population second moment. The estimator sees no label at inference. Use it as a privileged comparator to measure what a linear readout could achieve with matched prior knowledge. The 4,096-pair design check used 590801 to inspect physical gaps, the bound, and the sum. Both draws are excluded from testing.

Given $m$, clean prefix $\mu$ and signed target $z$, integrate error over the calibration noise exactly as $\Phi(-\mathrm{sign}(z)m^\top\mu/(\sigma\|m\|))$, with error .5 for a zero map. A realized noisy observation is also stored per example. Score the absolute output forgone by a wrong decision as $|z|$ times error. Report the realized fraction of missed Long choices, failure at either of the two deadlines with half credit for single ties, Long contrast RMSE and the mean absolute movement on subdivision. Failure at either deadline treats tied decisions as independent fair coins. The observed and integrated scores are separate.

## Evidence rule

Take all 32 paired training draws from [commission](commission.md) and generate 256 independent parameter triples on each with seed namespace 95720. These test triples, calibration noise and source training examples are independent draws by construction. Use the **32 paired draws** for inference. The eight designs, their swapped assignments and the five histories on a given draw are dependent. Require all ordinary ID gates and exact replay. Inspect both cohorts together. Controls vary with the new test draws.

For the primary claim examine the Ridge two-stage Transformer in both blocks on the equal average of four laws with two readings. Require a reduction from .5 of at least .10 on Long averaged over both orders, on Short and on the mean over Short and Long in Flip. Require Long error below .40 separately on Flip and Stable in the mean. Require the three comparisons to .5 to pass the statistical rule below. A benefit attributable to the graft requires beating ordinary Ridge SwiGLU on Long, Long minus Short and mean Flip error. Check the GRU, fixed-rate, affine, interval attention and nonneural alternatives under identical criteria. Beating a blind decision limit, beating the ordinary network and beating known physical controls are distinct claims. A gain after three or twelve readings is a separate finding.

Use five panels, the four laws and their equal average. For 36 methods compare every unordered pair on two-reading Long, Short, Long on Flip, Long on Stable, mean Flip across both deadlines, Long minus Short, Long output forgone, Split and Far. Also compare three-reading Long and full-history Long. Add ten checks per method, comparing two-reading Long, Short and mean Flip to chance, three-reading Long and mean Flip to chance, full Long and mean Flip to chance, two-reading Long to its subdivision and Long error between two and three and between three and twelve readings. Use one Holm correction over $5(630\cdot11+36\cdot10)=36{,}450$ tests. Require a two-sided exact paired sign probability after correction at most .05, a strict majority of all draws and a two-sided paired 95% Student interval for the mean strictly in the same direction. Drop exact ties from the sign test, assign one to all ties and missing gates. Require .03 absolute improvement in error or error difference, and .002 and 10% of the worse method for output forgone. Apply the rule to reverse conclusions as well.

Use one low-priority CPU thread per cohort with GPUs hidden, at most 30 minutes per pass and 4 GiB of private storage. Run the following from the archived source environment. Repeat without the recording flag. Require exact agreement on scores, maps, generated parameters, noise and realized predictions. Keep SHA-256 receipts and compressed archives. Copy scores and receipts beside the other exports as crossover_a_scores.csv, crossover_a_receipt.json and the b equivalents.

~~~sh
python -m scripts.crossover_transfer sweeps/commission_a sweeps/crossover_a --record
python -m scripts.crossover_transfer sweeps/commission_b sweeps/crossover_b --record
python -m scripts.crossover_contrasts
~~~
