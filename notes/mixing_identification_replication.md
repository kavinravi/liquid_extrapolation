# Noisy forecast replication with nested horizons

15 December 2026. [Pilot protocol](mixing_identification.md) · [Shared inputs](mixing_replication.md)

On the 59091 pilot, all 162 scores replayed exactly. Warm estimated the strong phases with Euclidean error .000906 radians after wrapping. Cold missed by 4.18. Under Strong at length 48, Warm point, Gate, Soft and Ensemble had test MSE .763, .628, .551 and .473. At length 96 they scored 1.949, 1.012, 1.026 and 1.008. This motivates checking whether forecast uncertainty can be useful before the advantage over zero disappears.

Keep all procedures and seeds of the [architecture replication](mixing_replication.md). Use its exact stored banks. The unit of analysis is one paired draw of hidden system, training data and test inputs. Report all MSEs including those failing ID. Zero is a reference with no fitted parameters. Require the standard ID qualification of all competing fitted models, including for comparisons with zero. For transparency also report forecast coverage, errors conditional on whether the gate fired, and per-draw parameter errors, without testing these diagnostics.

At each amplitude test these 15 pairs.

* Warm point versus Moment, Cold, Refined, Projected and native Tied. Projected versus native Tied.
* All six pairs in the order Ensemble, Soft, Gate, Warm point.
* Ensemble, Gate and Warm point each versus zero.

Test MSE differences at 16, 24, 32, 48, 64 and 96 commands. Length 48 at Strong is the primary uncertainty comparison. Correct all $15\cdot2\cdot6=180$ paired sign tests together using Holm. Use the same symmetric ID, qualification, sign, marginal 95% paired Student interval and effect size rules as the architecture replication, applied this time to MSE, with absolute threshold .001 and relative threshold 10% of the larger mean. There are no beyond-ID claims from this comparison.

The pilot took about 4 seconds with imports per pass, 3.1 MiB private storage. Allow four low-priority single-thread CPU workers up to 15 minutes each including replay, then 10 minutes for verification and summaries. Private storage cap .2 GiB. No GPU or original holdout.
