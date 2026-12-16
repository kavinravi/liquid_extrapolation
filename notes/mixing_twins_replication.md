# Replication of the command replacement check

16 December 2026 UTC. [Pilot procedure](mixing_twins_pilot.md) · [Original fits](mixing_replication.md)

Draw 59091 gave a four-command replacement score of .0076 for Liquid, .0134 for SwiGLU, .9999 for Tied and .862 for the privileged additive predictor on Mild. This was consistent with ignoring most command dependence despite passing the original short-length error threshold. Use the same procedure on all 1,152 first-attempt models in the earlier 32-system study. All test inputs are new and use an independent random generator per system with the original phases. These are **additional diagnostics on previously seen fitted systems**, with no updated training or model selection.

## Planned decisions

Each comparison averages one paired result per system. For each original architecture and both amplitudes, test the full replacement score against a fixed floor of .10 at four commands. Also compare against Start (score zero). A model below .10 has failed to capture even one tenth of the change in the squared-loss sense. This is a task-specific minimum desired effect. The primary comparison is Mild Liquid against .10. These tests check short-task learning itself. Do not condition them on meeting the old ID rule. Show original ID counts alongside.

For both amplitudes compare Liquid with each other general model (eight pairs), Tied with every other physical model (eight), Tied with each general model (nine) and Additive with each of the 18 fitted models (18). Additive knows all phases. Compare full and one-command scores at 4, 16 and 32 commands, using the first model as candidate. This gives $2(18\cdot2+43\cdot6)=588$ two-sided sign tests with one Holm adjustment. For a learned pair to be interpreted as an extrapolation comparison at 16 or 32, require both learned models to pass the original ID test and to explain at least .10 of full command changes at four on **every** draw. Additive is an analytical comparison, exempt from qualification. No failed parent fit is eligible for any positive or reverse decision. Every parent remains in descriptive tables, including supplementary results for numerical failures. The Walsh decomposition, other comparisons and secondary lengths are descriptive.

Use adjusted probability at most .05, all 32 eligible draws, strict majority, marginal paired Student 95% interval excluding zero in that direction and an absolute mean gap of at least .01. Use the same conditions for reverse effects. Assign disqualified comparisons probability one in the adjustment.

## Resources

The pilot used 80 MiB privately and took 40 seconds with replay. Expect 1,472 diagnostics including the controls, 13,248 scores and 7,360 order rows. Four low-priority single-thread workers up to 20 minutes each including replay. Allow 4 GiB privately and 15 minutes for verification. No GPU or original locked test conditions.
