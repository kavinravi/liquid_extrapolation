# Cost of a new sensor scale

15 December 2026 UTC. Defined after [the bound](ranks.md), before testing it. The [Wave and Poly models](harmonic_replication.md) have bounded smooth interaction scores and uninformative marginal channels. During the measurement law replication only worker status, counts and failures have been inspected. No replicated outcomes from that study enter this design.

## Fixed conditions

Use the same true rate and keys as the last sensor test. Form independent time grids of $n=16,64,256,1024,4096,16384$ observations in time one with 128 histories per seed. Use 16 seeds 29501 through 29516. Generate keys, uniforms for sign changes, three independent uniform arrays to generate the channels and two further Gaussian arrays per history for the nuisance. Seed NumPy default_rng with [29500, seed, length, law index] in order Wave, Poly. For a partition into $J$ equal segments, draw two independent standard normals per segment and history from those further arrays. Apply $x\mapsto\tanh(\operatorname{atanh}x+\eta)$ with the corresponding normal to each channel independently. Use the same noise for the same position of the segment start across partitions. Include $J=1,4,16,n/4,n$, dropping duplicates. The result for the terminal posterior uses all observations through the end of the current segment. Supply the change locations.

Compare the following against the known-scale posterior.

* Run the true interaction on the transformed coordinates.
* Use rank midpoints over the full record, ignoring all change locations.
* Use the proper within-segment ranks of all readings available when the answer is requested.
* Replace every reading with its rank midpoint within its segment **at arrival**, permanently.
* Set the score to zero. This gives the uninformed output.

Report squared discrepancy from the known-scale posterior and sign loss. Save all draws, signs, transformed coordinates, increments or their rank coordinates, and predictions. Verify exact equality of the rank order before and after transformation. At $n\le256$ using the first 16 histories, check a prefix at half the length plus one and compare the correct query using only past observations with reusing ranks from the entire future block. Use no future data for reported causal methods. Test short posterior values against enumeration and verify the integration by parts formula independently under the reference law.

## Measurements

For each law, length and partition report paired marginal 95% Student intervals over seeds comparing every alternative with the within-segment method. Inspect the scaled error $n/J$ times the discrepancy, the slope between 256 and 16,384 at fixed segment count and fixed segment size, and the loss of using the frozen or pooled ranks. The theorem gives a rate bound for one method and a worst-case lower bound. Monotone nuisance draws cover the test distribution, and cannot empirically certify a minimax theorem. Include adverse results. No trained models in this test. Use a single low-priority CPU worker with GPUs hidden, a limit of 70 minutes and 36 GiB of private logs.
