# Fresh systems with quantized training commands

15 December 2026. Replicate the [52 pilot fits](mixing_grid_pilot.md) and 2,340 scores per system on 64 new draws 59401–59464. No changes to commands, observations, scores or numerical checks. The pilot fit and replay took 20 seconds in total and used 91,573,392 private bytes. For 32,768 labels and horizon 128 it gave .0986 test MSE for two-bit Track, .9100 for two-bit Snap, .0567 for four-bit Track and .0512 for unrestricted Adaptive. No pilot observation is in the replication.

## Paired decisions

Use exactly the [Adaptive replication rules](mixing_active_replication.md#decisions-fixed-before-the-first-replication-fit) on fresh draws. One system per comparison unit. Test the reduction in log phase error and Soft MSE at each of the ten horizons 48 through 192. Require the same short-forecast and precision checks, Holm-corrected exact sign tests, marginal paired intervals and practical effect thresholds. The **primary comparison** is Track against Snap at two bits, 32,768 readings and 128 test commands.

For each budget and all 11 bit counts compare Track with Snap, Track with Adaptive, Snap with Adaptive and Track with Spread. Also compare Reset and Prefix with Adaptive and two-bit Track. Compare Track at three, four and six bits to Track at two. This yields $2(44+4+3)=102$ pairs and 1,122 decisions. Correct them together. Smaller error for the comparator is a reverse result. Lack of a difference does not establish equivalence to a more precise controller.

Use up to four single-thread low-priority CPU workers, 25 minutes each including replay, then 15 minutes for integrity checks and summaries. Allow 7 GiB privately. Total planned 3,328 estimates and 149,760 scores. No GPU or original holdout.
