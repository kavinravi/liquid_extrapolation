# Secondary comparisons on the same 8,448 fitted models

15 December 2026 UTC. Set during collection of the [training replication](orbit_replication.md). Only the two pilots on 43991 have been inspected for effects. The primary comparisons stay in their original family. The tests here share fitted models, systems and selection of architectures with them. These diagnostics cannot count as independent replication.

The [intervention protocol](orbit_intervention.md) took 18.07 CPU seconds measured in the evaluation routine over 88 pilot models. Every output array and score was reproduced exactly. On the Moving pilot the learned versus physical four-step Short RMSE was .000214 versus .016316. Integrating their two fitted fields with DOP853 gave .000279 and .016686 respectively. Switching only the physical fit to the learned numerical coordinates gave .016693. Switching the learned fit to physical coordinates gave .005189. On Two this last intervention was worse, .045362 compared with .000124 under its fitted solver. These are 128 new positions in one system of each type.

## Protocol for secondary measurements

Use the pilot protocol without changes. Generate the jitter on a separate stream [45310,seed] to leave the test cases identical across training designs. Score velocity against the analytic physical field with the horizontal unit reference removed. Use DOP853 with relative tolerance $2\times10^{-10}$ and absolute tolerance one tenth of that. Integrate the four families of positions in one concatenated solve per field, rescaling each duration onto the common integration interval $[0,1]$. On the first seed per study (44001 here), run a second solve on the first eight starts of each condition at 100 times tighter tolerances in physical coordinates. The numerical check is against the learned field itself. Keep cases with numerical disagreement and flag them if endpoint disagreement exceeds $10^{-6}$, derivative disagreement exceeds $10^{-4}$ for an available instantaneous field, or successive one-sided estimates of velocity differ by more than $10^{-4}$. The tight-solver spot check in the pilot had maximum absolute discrepancy below $4.3\times10^{-10}$. Compare like precision with like precision. The main score uses binary32 arithmetic on independent rows. New tests are binary64 first-position or sliding-history forecasts on fresh starts. Never substitute one for the other.

## One family of 648 paired diagnostic comparisons

Use the 12 original panel and timing combinations. Keep the within-draw mean square pooling across the two twin worlds followed by the root, the same 24 seeds and original first-fit ID condition on every contributing trial. All effects are control error minus candidate error. Report the signed mean, paired marginal Student interval, wins, ties, raw two-sided exact sign probability on nonties (one for all ties), probability one for the family if any pair is ineligible, and Holm adjustment across all 648. For either direction require all pairs qualified, a strict majority out of 24, exclusion of zero in that direction from the interval, adjusted probability at most .05, at least 10% of the larger mean error and at least .001 absolute error reduction. Use .01 for velocity in place of .001.

For each pair of matched models call the preferred training rule $A$ and the control $C$. Use Learned over Physical at 4 and 2, Average over Fourier at 4 and 2, and Average over Fourier using the smaller basis at 4. Let $R_{i,j}$ be Short RMSE for a fit trained under rule $i$ and evaluated under rule $j$ with the same number of substeps. Let $R_{i,*}$ use the adaptive solver. The six comparisons per pair are

* $R_{C,*}-R_{A,*}$ for a difference after accurately solving each fitted equation.
* $R_{C,A}-R_{A,A}$ for a difference after changing training alone at a common preferred solver.
* $R_{C,C}-R_{C,A}$ for the benefit of changing deployment alone on the control fit.
* $R_{A,C}-R_{A,A}$ for the same change on the preferred fit.
* Velocity RMSE of $C$ minus that of $A$.
* Terminal RMSE on the longer total time in $(7,9)$ over 64 irregular subintervals for each model as fitted, always resetting any memory.

These give $6\times5\times12=360$ tests. For each of Liquid over GRU, Liquid over SwiGLU, CfC over GRU, Consistent over Direct, Learned 4 over Field, and Learned 4 over Joint compare velocity and both 64-subinterval terminal errors with reset. These give 216 tests. For each of the three Transformer comparisons also test the two 64-subinterval terminal errors carrying an eight-token sliding context (72 tests). All other reported quantities including composition, peak error, intermediate subdivisions and alternative solver step counts are descriptive.

Use up to three single-thread low-priority CPU jobs for 50 minutes each to measure, then replay and collect the interventions on a second pass within the same CPU budget again. Keep all GPUs hidden. Reserve 10 GiB of private storage for this evaluation. Check the score inventory, original IDs, hashes and identical queries independently of the evaluation code.
