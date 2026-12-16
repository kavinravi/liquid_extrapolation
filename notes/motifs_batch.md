# Do small batches obscure the effect of observation noise?

15 December 2026. [Original fits](motifs_gauss.md) · [Paired comparisons](motifs_gauss_replication.md)

The first 24 completed draws of the development comparison showed very small clean errors from Direct on all exposed probes, but substantial scatter on the corresponding noisy labels. That estimator ends by fitting a batch of just 256. A forecast can be sensitive to the last batch or to projection onto the cone of dissipative matrices. This follow-up uses the **same** previously generated noisy labels at standard deviation .1. Each record supplies exactly one reading in its original position. Use the original 56991 pilot and the planned 57101–57132 replication draws. This is a development analysis motivated by these same observations.

## Four variants

Start at the existing trajectory of the **cold** Direct fit with damped steps on 128 batches of size 256. Do not use the clean labels for fitting, and do not choose settings from validation. Each rule is executable in one pass with fixed-sized accumulators. Use the same projection, cap, double precision, Jacobians and final 52-parameter model. Check import into the unmodified PyTorch model as in the pilot.

1. **Mean** averages parameters after the last 64 batches, including repetitions on a rejection, and projects the average. It uses the full original trajectory.
2. **Proposals** averages the last 64 proposed parameters *before* feasibility projection, with the length cap but regardless of acceptance, then projects this average once.
3. **Large** keeps the first 64 original updates, then fits four batches of 4,096 instead of 64 batches of 256. Reset damping to .0001 on each of the four. Keep strict same-batch loss acceptance.
4. **Growing** matches Large but with sizes 1,024, 2,048, 4,096 and 9,216. The last batch accounts for about 28% of all labels.

Retain all previous archives. Store all new proposals, residuals, damping and decisions, the coordinates entering each average or update and every resulting prediction. Require bitwise agreement of the individual starting state with the appropriate archived trajectory and identical final parameters on blind pairs. Preserve the original observation checks, pair decomposition and command subdivision tests. Check that all 1,368 archives on the four draws interrupted at the score export step are identical to the frozen originals before using their summaries.

## Decisions and budget

Apply the earlier 32-draw scoring and practical criteria to Probe, gain beyond ID, Swap and Chain on all three panels and half-difference error on Sign and Damping. At each order compare each new rule with the original noisy Cold Direct and with noisy integral Full (Control Peel). Also compare Proposals with Mean, Growing with Large and Growing with Proposals. Use all three order contrasts within each new rule. This gives $3(8+3)+12=45$ pairs. Add the five location tests and three comparisons with the blind bound for each new rule. Apply one Holm correction across $45\cdot14+4\cdot8=662$ tests. Report any failure despite ID qualification. No tests on the pilot.

72 scores per draw and 24 decompositions, using the same banks as the curvature analysis. Allow 8 minutes for the pilot and 30 minutes each on two further single-threaded low-priority CPU workers, including replay. Private storage at most 3 GiB. No GPU or new held-out task.
