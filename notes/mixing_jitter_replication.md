# Replicating the unobserved angular error study

15 December 2026. Retain all [45 pilot estimates](mixing_jitter_pilot.md), 2,025 scores per system, timing rules, strengths, schedules, inputs, uncertainty calculations and measurement budgets on fresh draws 59501–59564. Pilot 59491 gave the following forecast MSE at 96 commands for $\tau=.0001$ with cap 16. Repeat .555, Stop .621, Discount .909, Naive 1.446 and Spread 1.363. With cap 64, Repeat .358 and Stop .580. The pilot took 26 seconds including replay and used 112,169,216 private bytes.

## Planned comparisons

For each of the four jitter scales compare Repeat against Stop at each of the four training length caps, even when the schedules coincide. At cap 16 compare Repeat against Naive, Discount, Spread and the exact reference. Also compare Discount with Naive and Stop with Discount there. For Repeat and Stop compare each adjacent pair of caps with the longer first. Across adjacent jitter scales compare Repeat at cap 16 with the smaller jitter first.

Use the [earlier sign tests, thresholds and qualification](mixing_active_replication.md#decisions-fixed-before-the-first-replication-fit) for log phase error and the ten Soft forecast lengths 48 through 192. Use one Holm adjustment over $(4(4+6+6)+3)\cdot11=737$ two-sided tests. Every draw counts. The primary comparison is Repeat against Stop with $\tau=.0001$, maximum training length 16, prediction at 96 commands. Report effective nonzero tokens as well as padded budgets. The comparison with Stop attributes the total permitted command budget to both designs. Stop could operate at lower cost. The exact reference and changes of jitter compare different hardware.

Four low-priority single-thread CPU workers up to 25 minutes each including replay. 15 more minutes for digest and analysis. Allow 9 GiB of private storage. Total of 2,880 estimates and 129,600 scores excluding pilots. No GPU or original test holdout.
