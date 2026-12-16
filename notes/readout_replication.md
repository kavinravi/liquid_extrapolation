# Do late scalar measurements determine a switch?

15 December 2026. [Tasks and networks](readout_pilot.md) · [Recovery algorithms](readout_identification.md) · [Configuration](../configs/readout_replication.json)

After the pilot on draw 50991, retain all 20 fitted architectures, all ten system variants and all ten identification procedures. No changes to models, optimization, sample sizes, numerical thresholds or splits. Draws 51101 through 51124 are fresh and independent under the specified generator. Every draw includes one new set of paired system coefficients, start banks, command schedules and optimizer seed. These are development tests. They do not involve any held-out benchmark in the initial protocol.

The pilot gave mean Switch RMSE 1.152 for Shear and 1.155 for the Transformer with GRU sublayer despite good ID fit. The projected recovery equations, even when choosing from four possible axes, produced almost exact sensor values on each of eight cases where the hidden component enters the sensor. Neither outcome alone establishes a general result. Known starts, independent duration variation and the explicit harmonic prior in the second method are important.

## Unit, outcomes and comparisons

Test seven panels. Slow, Linear, Cross and Ripple each have one world. Full, Weak and Blind each have two equally weighted worlds differing only in the sign of one speed. Within each draw form the square root of mean squared error pooled over all 256 records in each world in the panel. Use this for Switch and ID. A panel qualifies for a comparison only when every contributing world for both models passes ID on the first attempt. Recheck the identity of the Blind training and ID labels, weights and predictions, allowing for byte-container differences only by checking individual tensor values. Check that paired squared error decomposes into the half-difference energy and error relative to the conditional mean. Compute the oracle sign-only floor for Blind. This idealization fixes every other parameter.

Compare all the following pairs within each panel, using the final recorded iteration of each procedure unless a step is explicitly specified. Names in the first three bullets refer to learned sequence and physical models. In the last bullet Discover, Project and other capitalized procedure names refer to weak equations. Use all cases without excluding hard draws.

* Shear against each of the other 12 large models including standalone GRU. Liquid against SwiGLU and GRU, and CfC against GRU.
* Shear2 against each other physical model (six comparisons).
* Shear2 against each of Shear, SwiGLU, GRU, Liquid and CfC.
* Discover against every other recovery procedure (nine), against Shear2, against each of the same five large models, and against its own initialization before correction.

These are 42 comparisons in each of seven panels. Test control minus candidate Switch RMSE and its excess over control minus candidate ID RMSE as one family of **588** two-sided exact sign tests on 24 paired differences. Condition on the number of nonties, assigning probability one if all tie. Use probability one for Holm adjustment if any contributing pair fails qualification. Require adjusted probability at most .05, every draw qualified, a strict majority of 24, a marginal paired 95% Student interval on the same side of zero and magnitude of mean improvement at least .001. Additionally for Switch require the benefit to be at least 10% of the larger mean. Claim improvement above ID only if the decisions agree in direction. Report both directions, ID failures and all unqualified effects descriptively. Other splits, lift accuracy, the actual sensor, its deliberately misspecified fit, calibration accuracy and conditioning are descriptive. Never pool conclusions across uncounted multiple searches.

## Limits

4,800 fits in four shards of 1,220, 1,480, 880 and 1,220. One low-priority CPU thread per worker for at most 65 minutes, then at most 30 minutes to rescore and replay. Two additional low-priority CPU workers for at most 30 minutes each for the 6,000 calibration evaluations and independent replay. Allow 12 GiB private storage for the complete study. No GPU use. Preserve any interrupted or failed attempts. Check all manifests before producing comparison tables.
