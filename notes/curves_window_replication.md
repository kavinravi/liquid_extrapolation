# Does a shared tangent estimate limit active calibration?

16 December 2026 UTC. [Window definitions, controls and budget](curves_window.md) · [Paired tests](../scripts/curves_window_summary.py)

All 150 fits and 900 scores on pilot 62992 replayed, including every query and noisy response. At 256 nodes and cap eight on Loops, keeping both slopes local gave 16-step RMSE .5431. Changing only the site gave .4800, changing only the partner gave .1636, and pooling both gave .1227. With true tangents projected onto the fitted hyperplane it was .1211. We still have a possible bottleneck from estimated velocities. There were no wiring errors. The largest arithmetic gap was $2.56\times10^{-5}$.

Use independent draws 62201–62232 with the five settings and all ten choices on each of the three laws. Keep the same readings, budgets, common random numbers and scoring procedure within each matched setting. The predeclared primary contrast is Pool at both locations against Near at both, for 131,072 readings, 256 nodes, cap eight and horizon 16 on Loops. The decomposition into changes of one location at a time is secondary.

For every law and size make all three unordered comparisons between Near, Pool and Ideal at either location, conditional on each of the other location's three settings (18). Also compare every pair of diagonal policies with both choices equal, including Fixed (6). For each of the four diagonal policies compare the two available pairs of adjacent grid sizes when all other settings match, larger first (8 across sizes). Use the same [12 outcomes, short qualifications, arithmetic checks and decision rules](curves_active_replication.md#design-fixed-before-fresh-draws), jointly correcting $128\times3\times12=4,608$ two-sided tests. A direction estimate using any true tangent is privileged. It can diagnose errors and cannot qualify as a practical estimator. Interpret directional correlations descriptively.

Allow four low-priority one-thread CPU workers for at most 25 minutes each, including complete replay. The pilot needed 31 seconds and 1.12 GB. Allow 40 GiB of private storage. Retain original values at every attempted fit. No GPU.
