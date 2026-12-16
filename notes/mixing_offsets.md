# Does rounding the phase difference change the conclusions?

16 December 2026 UTC. Diagnostic after the [high precision checks](mixing_extremes.md). For eight extreme examples, rounding the phase difference to the nearest angle via a complex exponential and argument in double precision changed the conditional loss by more than .001 on an individual word. We can directly subtract the two saved double vectors at extended precision and reduce to the nearest representative when needed.

Use [every replication fit](../scripts/mixing_offsets.py) from Adaptive, Grid and Jitter. Record all 8,384 subtraction checks. Keep identical phase differences as they were. For every difference that changed, re-evaluate all scores at extended precision, retaining every word. Report maximum discrepancy and number of words over .001. Re-evaluate all paired decisions with revised Soft mean loss and short qualification, retaining the original comparison of precisions as the precision gate. Reuse the original log-error diagnostic. Keep original papers' decisions and loss tables intact. This is a sensitivity analysis, with no new inferential family.

Allow four single-thread CPU workers up to 20 minutes each including replay, followed by 15 minutes for checks. Allow 4 GiB of private storage. No GPU.
