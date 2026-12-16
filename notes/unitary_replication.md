# Generalizing from one command at a time with an orthogonal state

15 December 2026. [Pilot design](unitary_pilot.md) · [Original paired experiment](planar_replication.md) · [Calibration and noise](planar_recovery_replication.md)

The single-draw pilot gave Switch RMSE .698 on Free Linear and .096 on Fluid4 Linear pooled over the eight clean systems. With noise the corresponding values were .718 and .102. End often improved on Linear for Field2 and Field4. Applying the coordinate reconstruction after each token appeared especially helpful on Chain. It hurt ID for Free. Do those distinctions persist on the 32 existing paired draws? No new data are acquired in this secondary analysis.

## Frozen grid

Keep all 27 versions, both noise levels, eight systems, archived starts, measurements, fitted projections, command streams, splits, execution precision and evaluation rules from the pilot. Reuse 55101 to 55132. No tuning. Verify all non-timing computations by exact replay and check all digests of the new calculations. Report every score, including errors that disqualify a pair. Do not mix 54991 with these results.

Use the eleven original panels and pool the individual RMSEs within a draw by root mean square. Keep the original 32-draw unit, all-draw ID and first-attempt qualification and symmetric decision criteria. Use the following 42 pairings at each noise level. List the candidate first.

1. Under Linear compare Diagonal, Drift, Fluid2, Fluid4, Field2 and Field4 to Free. Compare Fluid2 with Drift, Fluid4 with Fluid2, Field4 with Field2, Reference with Field2, Field2 with Fluid2 and Field4 with Fluid4. Twelve pairs.
2. Within all eight fits compare End with Linear and Refresh with End. Sixteen pairs. In the three models supporting Ratio compare Ratio to Linear and End to Ratio. Six pairs.
3. Under Refresh compare Field4 with Field2, Fluid4 with Fluid2, Field4 with Fluid4 and Reference with Field2. Four pairs.
4. Under both Linear and Refresh compare Reference with inferred Refined from the [same velocity estimate](planar_recovery.md), and Field4 with Wide from the earlier calibration. Four pairs. These include changes of how many features are saved or used in the readout.

For clean labels alone compare Fluid4 Linear with each of the original GRU and Liquid and with their two controller versions, four additional pairs. The pilots did not enter these tests. Interpret this comparison in light of the physical prior and different computation costs.

## Decisions

For each pair and panel test Switch as primary, its advantage beyond the corresponding ID gain, and Chain as secondary. A single family with $(42\cdot2+4)\cdot11\cdot3=2904$ two-sided exact paired sign tests. Exclude ties only in the sign probability, assigning one on all ties or if any underlying draw lacks joint qualification. Require a strict majority over all 32, Holm probability at most .05, a same-sign marginal 95% paired Student interval excluding zero, and absolute mean difference at least .001. On Switch and Chain require also 10% of the larger mean. To call a change beyond ID require the same sign decision on Switch. Display costs of qualification failures. Neither comparisons across noise levels nor comparisons of differences between laws are formal tests.

## Budget

The pilot took 68 seconds for a single pass and used 153 MB private storage. Allocate four low-priority single-threaded CPU workers for up to forty minutes per worker including replay. Allow 6 GiB. No GPU or access to any original locked test set.
