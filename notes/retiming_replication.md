# Same measurements under different word lengths

15 December 2026. [Pilot](retiming_pilot.md) · [Configuration](../configs/retiming_replication.json)

All 336 pilot fits finished and replayed exactly. 319 passed ID. Fixed, Jitter and Even gave identical fitted parameters, per-update losses, gradient norms and even-length predictions between the two initializations of Kick on all 18 applicable systems. The Shifted initialization failed ID on all six Adjacent tasks. On average unmodified Transformers did better on Seven after Even than after Adjacent, with the reverse on Eight. The scalar field controller that only saw the clock appeared competitive on Switch. Test those observations on independent draws. Do not change any model or training policy based on them.

## Design

24 fresh draws 56101 through 56124. Keep the six physical conditions, all four training partitions and fourteen models exactly as in the pilot. 8,064 fits. Use the draw as the paired unit, including both command fields, sensor, starts, time banks and fitting randomness. Use the same draw across all policies. Preserve the same placement of the two original records in each group and the random permutation. Generate identical final measurement banks on each physical case. Require the check on training records, duration multisets and all evaluation keys. For all three exclusively even training policies require exact equality of parameters excluding the fixed shift, training trace except host time, and every even-length prediction in the paired Kick and Shifted models.

Six panels. Pool over both directions for each of the three dynamics, then over all dynamics within each drift, then across all six conditions. Pool individual RMSEs by RMS within a draw. Keep every unpooled outcome.

## Tests

Within each panel use the following 176 pairs.

1. Each of the six unordered training policy pairs for every model. A later design in Fixed, Jitter, Even, Adjacent order is the candidate. 84 contrasts.
2. Within each policy compare Liquid with SwiGLU and GRU and Shear with Liquid and GRU. Compare Context Liquid to the three other Context models. Compare every Context variant to its own unmodified Transformer, to Field and to Clock. Additionally compare Clock to Field, Refined to Field, Kick to Drift and Kick to Shifted. 23 pairs per policy, 92 total.

Use Seven RMSE as primary, its improvement over the corresponding ID difference, and Eight, Switch and Long as three additional RMSEs. For each model and panel also test the difference in policy advantage between the two encodings of the held command, specifically
$(\mathrm{Even}_8-\mathrm{Adjacent}_8)-(\mathrm{Even}_7-\mathrm{Adjacent}_7)$.
Count gains in RMSE units. ID qualification applies to both ends of this difference.

One Holm family of $6(176\cdot5+14)=5364$ two-sided paired sign tests. Use the first attempt ID requirement on every underlying case in every draw. Assign probability one to any comparison with a missing qualification, keep its descriptive statistics and omit only exact ties in the sign count. All ties give probability one. Require a strict majority over the 24 draws, a same-direction paired Student 95% marginal interval excluding zero, adjusted probability at most .05, and absolute gap at least .001. On each RMSE require also 10% of the larger mean. On the difference in policy advantage require absolute gap .01. A claim of extra benefit over ID requires a decision in the same direction on Seven. Apply the criteria symmetrically. No wider conclusions from one positive comparison.

## Resources

Pilot training and scoring took about 1.99 seconds per fit on CPU. At these timings the longest shard, 2,086 fits, needs about 69 minutes plus data generation and process overhead. Allow 90 minutes per low-priority single-threaded worker on four shards. Resume incomplete shards once for up to 30 minutes if needed. Allow a further 45 minutes for the score report, replay and symmetry check. Private storage allowance 16 GiB. No GPU. No holdout use.
