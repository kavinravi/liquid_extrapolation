# Active measurement under equal total budgets

15 December 2026. [Pilot and complete definitions](switch_acquisition.md) · [Theory](switch_active.md) · [Round bound](switch_adaptation.md)

The original pilot's 800 scores are descriptive. For the six ordinary systems, all clean Active Full and Weighted predictions on Probe were within numerical error of their targets. Several clean fixed designs failed on Sign and Damping. On the unit step with training noise it appeared useful to concentrate repeats on a small set of selected words. On Dense, measuring every word appeared more competitive. Results at .35 were substantially worse in some instances. We will test the design and clock effects together.

## Numerical correction

A raw-array replay of draw 57649 stopped at a rate difference $9.72\times10^{-16}$ or smaller. On the same stored discrete matrix at time .35 in Decay, budget 4,840, Path Full, changing only NumPy's legacy random seed changed the low bits of SciPy's matrix logarithm. In 96 seeded calls on its second matrix there were two different logarithms, with maximum difference $5.56\times10^{-17}$ or smaller. Repeating each seed gave bitwise agreement. A seeded refit also reproduced the precise discrepancy in the rates with zero difference in the fitted discrete matrices. The independently drawn observation noise uses a separate generator.

Keep the original pilot and the deterministic rerun separately. Set the NumPy legacy seed to the draw number before the entire procedure on **every** draw, for both acquisition and replay. Compare every array of the original pilot with the seeded run and disclose differences, including any changes to decisions. Require exact replay of the seeded pilot and replication excluding elapsed times. Neither pilot counts among replication draws.

## Design

Use 32 fresh draws 57701 through 57732. Reuse the full pilot grid with identical measurement budgets, noise, prediction times, truth distributions, step size bounds and optimization tolerances. Each draw includes ten systems. Report all scores and paired decompositions. Use five panels, Sign, Damping, Dense (Rotation with Decay), Grid Sign and Grid Damping. Pool the two RMSEs by RMS **within** each draw before computing a mean or a contrast. The statistical unit is the paired draw. A draw qualifies only if both systems at each participating setting meet the Repeat criterion on their first complete attempt. Keep all disqualified outcomes. The two ordinary hidden pairs have different probe definitions from each other. Repeats also depend on the design being compared. Use these as controlled diagnostics.

No formal decisions on the clean readings. These have unequal total counts. Three noisy budgets are included. Within each of six combinations of budget and clock, use 24 ordered method comparisons.

1. Weighted versus Active Full, Fork Full, Path Full and Complete Full (four).
2. Active Full versus Fork Full, Path Full and Complete Full (three).
3. Rotation versus Weighted, Active Full, Active Skew, Fork Skew, Path Skew and Complete Skew (six).
4. Active Skew versus Fork Skew, Path Skew and Complete Skew (three).
5. Skew versus Full at each of Active, Fork, Path and Complete (four).
6. Complete versus each of Fork and Path within each of Skew and Full (four).

Also compare unit time to .35 within every noisy budget and method (30), and all three unordered noisy budget pairs, more readings as candidate, within every clock and method (60). With 144 method comparisons this gives 234 contrasts per panel.

## Endpoints and decisions

Test Probe as primary, its difference beyond Repeat, Chain and Far on all five panels. Also test the error in the predicted **half difference on the unit-duration test** for the four hidden pairs. This fifth statistic measures response to changing the world under the same measurement-noise draws. It cannot replace accuracy on a single unknown world. There are $234(5\cdot4+4)=5616$ comparisons.

Within each of the four hidden panels compare Probe and the unit-duration test directly with the blind floor, half the distance of the two true columns, for every method and noisy setting. This adds 480 comparisons. The criterion is lower RMSE to beat the floor. A reverse decision means excess error. This diagnostic uses a benchmark determined by the two worlds. It is not a lower bound once the training responses can differ.

For each of Weighted and Active Full versus each of Fork Full, Path Full and Complete Full, compare the Probe gain on each hidden pair with the gain on Dense at the same budget and clock (144 differences of differences). The reference direction is greater benefit on the hidden pair. These interactions concern these specific test distributions and can reflect the sizes of the signals as well as their identifiability.

One Holm family across **6,240** two-sided paired sign tests. Follow the [prior decision rule](motifs_replication.md#tests) with no ties counted, probability one on complete ties or any qualification failure, a strict majority out of 32, Holm-adjusted probability at most .05 and a same-direction marginal 95% paired Student interval excluding zero. For ordinary RMSEs require absolute mean gap at least .001 and at least 10% of the larger mean. For the extra improvement beyond Repeat require .001 absolute and the same decision on Probe. For comparisons with Dense require absolute difference .01. Apply all rules in either direction. A small reference such as the Grid Damping floor cannot support a positive decision if it falls below the absolute cutoff. Report the raw size in those cases.

## Resources and contingencies

Each draw takes around 21 seconds per pass on one CPU thread on the pilot. Allow up to five minutes of one CPU worker for the seeded pilot and its comparisons with the original. Allow two low-priority single-threaded CPU workers up to 40 minutes each for the replication including replay, and 4 GiB of private space. Stop and diagnose any failure before continuing, preserving the input and failed attempt. No GPU or holdout use.
