# What does replacing a learned soft read change?

15 December 2026 UTC. This analysis follows inspection of all [2,240 recall fits](routing_replication.md). The sharp and soft heads always assigned the largest weight to the correct key. Replacing a soft basis read by this winner **increased** terminal error on each of 32 runs on the two new systems. The same happened on the 32 sharp basis runs. This diagnostic investigates the cause. All results are on known development cases.

Use every one of the 560 fits with a soft or sharp read, covering both single-plane variants, both basis variants, and soft warp. Keep every learned parameter fixed. For a query let $m$ denote the mass on its most likely key, $h$ the value at that key times the supplied gain, $b$ the contribution from all other keys and $a$ the mean of the four row maxima of the fitted attention matrix. No knowledge of the correct association enters these quantities. Let $F$ be the learned motion map on the entire command stream. Measure the following trajectories.

* Original $F(mh+b)$ and hard $F(h)$. Verify against the original recordings.
* Retain just the selected term $F(mh)$. Separately restore the other values at full gain on the selected one, $F(h+b)$. Together with the first two entries these form a factorial intervention on attenuation and mixing.
* Use the mean peak for all queries $F(ah)$. Restore physical units by $F(ah)/a$. This is a single-scalar intervention from weights alone.
* For comparison estimate one scale $s$ by minimizing MSE of $F(sh)/s$ on the first 512 training histories over $[.9,1.1]$. Use that same scalar for every test. Record all evaluations and scales. This has access to training labels while the previous change uses weights only.

For each model report terminal errors on change (primary), change4, change16, change256, one pulse, reuse of a query after a long wait, and ID. Use CPU binary64 after verifying the original CPU binary32 context. Keep the paired original data, predictions for every condition, and the training and replay references. Report any new discrepancy from precision. Count a change as a win only for lower error on the same bank. No new statistical claims from this intervention. Limit 45 minutes on one local low-priority CPU thread with GPUs hidden and 4 GiB.

## Why a scalar can matter

For a circular cell let $\omega$ be its learned speed as a function of squared radius. From reset at zero,
$$ F_{\omega}(ah)/a = F_{p\mapsto \omega(a^2 p)}(h). $$
Indeed, the scaled state and center have differences larger by a factor $a$ and hence squared radii multiplied by $a^2$. The identical angles at each step then prove the identity by induction, including with changing centers. Thus applying the weights-only change to a hard read preserves the correct unit of position but evaluates the learned frequency at a slightly different power. Even a small change of this kind can matter after a long wait. For an imperfect cell, the formula does not guarantee accuracy. In particular the warped quartic approximation is outside this circular identity.

If the fitted attention peak were a constant $a$ and the distractors had value zero, the rotation at test would use the same inputs to the frequency law as at training. Allowing distractors or unequal peaks requires a separate empirical check. Direct changes in the output due solely to dividing by $a$ are of order $|1-a|$ for bounded output. Failure of this change to help would be evidence against a single common scale as the source of the discrepancy.
