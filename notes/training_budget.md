# Do the forecasting and ordering gains survive extra training of the baselines?

16 December 2026 UTC · [Task](../budgets/__init__.py) · [Analysis](../scripts/training_budget.py) · [Checks](../tests/test_training_budget.py) · [Original experiment](schedule_confirmation.md)

The main comparison controls the number of examples and optimizer steps. These have different costs. Can an ordinary Transformer or the same Transformer with a GRU in the final feedforward slot reach the performance of the timed grafts if given about as much training time? We fix this additional analysis before inspecting either cohort's performance. It reuses all 32 parameter draws and outcomes. It is a sensitivity check on the original comparison.

## How much longer?

Use only training seconds from the [compute ledger](../results/telemetry/models.csv) for schedule_confirm_a. Over 160 attempts per method at 768 updates, mean training costs in seconds are about 1.65 for ordinary SwiGLU, 1.84 for GRU, 4.17 for the two-stage graft in both blocks and 5.81 for the full feedback graft. Choose the following approximate training budgets. We use the same update count for both inexpensive baselines at each budget.

| Target at 768 updates | Extra training study | Total baseline updates | Ratio of updates |
|---|---|---:|---:|
| Two-stage in both blocks | [Shorter](../configs/schedule_budget_stage.json) | 1,920 | 2.5 |
| Timed feedback | [Longer](../configs/schedule_budget_feedback.json) | 2,688 | 3.5 |

Measure the actual mean training seconds of every model on every task over the same 32 draws. For each direct comparison divide the baseline mean by the graft mean. Call a comparison time matched only within [.85,1.15]. Also show the same ratio over all ten tasks and the spread of the individual ratios. Treat seconds as specific to this code and host. Every report still includes training and evaluation timers separately, forward FLOP estimates, allocations and inference latency. These runs change training work only. Model calls at test time are identical to those in the primary study.

## Two ways to use the extra updates

Retain all ten original tasks and seeds 71327–71358. Each fit starts again from the same initialization for that model and draw. Use the original simulator coefficients, evaluation banks, 48 channels, batch size 32, peak rate .003, 64-step warmup and cosine schedule over the new total step count. In particular the schedule after warmup differs from the original even during the first 768 steps. All tasks start with the exact same 24,576 training histories as the 768-update study. In both arms and both budgets all evaluations have identical inputs and outcomes at every grid. Verify these identities on CPU. Reject a comparison if matched signal scales or decision spans differ.

* **Retrain.** Repeat those 24,576 paths in the same order as often as necessary. This changes optimization with no new examples.
* **Extend.** Append new, independently sampled ordinary histories of the same system. Generate command, mode and duration with independent streams [68318, seed, j], j from 0 to 2, then simulate in double precision with the commands and durations first rounded to the model's precision, as in the original task. This keeps the shorter budget an exact prefix of the longer one. The difference from Retrain is the extra training data and its order. Neither arm trains on long commands, a choice of orders, or any performance signal from the test questions.

## Decisions

Reuse all 15 original measures and the [same sign, confidence, size and eligibility rules](schedule_confirmation.md), with a separate Holm family over all comparisons here. For each budget and each baseline compare the intended graft against Retrain and Extend, each of those against its 768-update baseline, and Extend against Retrain. This gives $2 \times 2 \times 5 \times 10 \times 15=3{,}000$ tests. Also compare the graft advantage over each longer-trained baseline between hidden and visible for all four laws and between hidden and direct for Lag and Valve. Use Longer, Longer minus ID, longer regret and longer regret minus ordinary regret. This adds $2 \times 2 \times 2 \times 6 \times 4=192$ tests. All **3,192** share the correction. Preserve negative results, failed ID checks and time mismatches.

For a time-matched forecast advantage over one of the two baseline families on an individual system, require both Longer and Longer minus ID to improve against both extra training arms, with the two time ratios in range. For a time-matched decision advantage use the corresponding two regret measures. An advantage over both baselines requires both families to pass. When matching fails, report the actual ratio and qualify the result. Further training of a fixed baseline tests a specific alternative available to a practitioner. It cannot certify an optimal implementation or the limit of what that architecture could learn.

Each budget has 1,280 fits on the four free ML2 RTX PRO 6000 GPUs, up to 90 minutes per worker plus 30 for replay per study. Stop on contention. Reserve 85 GiB scratch and 55 GiB for compressed archives for the pair. Record every fit, update, prediction, failure, checkpoint, replay and board reading. Combine both budgets before inspecting their scores. Restore and check every comparison with local GPU access disabled.
