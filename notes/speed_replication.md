# Holding the number of possible trajectories fixed

15 December 2026. Use the [unchanged pilot design](speed_pilot.md) and fresh system draws 54101 through 54164. The pilot gave large gains over Fixed for some long B intervals, but small or reversed effects at short intervals, and Weighted often won with two trajectories. When $a=b=64$, even the optimal error can approach .5, the risk of abstaining. A gain over a weak estimate need not be useful. These are development experiments on a specified task family.

## Comparisons

Use the conditional risk averaged across all 256 sampled $y$ values within each draw. This outcome equals expected squared error for fresh uniform $x$ and one fixed hidden speed drawn from the stipulated prior. Retain separate squared errors with the actual sampled $x$ values and the actual one unknown speed per system, plus approximation error relative to the conditional mean. Keep the held-data qualification and exact replay. Testing concerns conditional risk only.

Within each $a,b$ pair and each trajectory count compare Lift against Fixed, Weighted and Zero in both directions. Additionally make the same three comparisons after equal weighting of the entire duration grid within the draw at each trajectory count. Thus 17 panels, six counts and three comparisons give 306 two-sided paired sign tests. Use all 64 paired draws. On a tie, exclude the tie only in the exact binomial test and take probability one if all tie. If either held RMSE fails on any contributing system, use probability one for adjustment and make no directional decision. Zero here is a fallback **on switches** with the same fit on held commands.

Require a strict majority, a marginal 95% paired Student interval on the same side of zero, Holm-adjusted probability at most .05 over the entire family, absolute benefit at least .005 in expected squared error, and at least 5% of the larger mean risk. In particular a large ratio of two numerical errors alone cannot count. The purpose is to see whether any material benefits over a **duration-specific optimized linear readout** survive. Report all results including comparisons where an effect is consistent yet falls below the practical threshold. Spectral, the true mean, timings, empirical errors against the realized speed, and other quantities are descriptive only.

## Verification

Independently verify the series forecast and conditional risk on selected inputs. Require discrepancies in the 512 versus 1024 numerical readout check below $10^{-8}$, report any failures, and examine a finer rule separately if necessary. Preserve the earlier outputs. Use two low-priority single-thread CPU workers for at most 20 minutes each including replay, 1 GiB total. No GPU. This is a separate comparison family on new draws. Earlier designs suggested the outcome and mechanisms.
