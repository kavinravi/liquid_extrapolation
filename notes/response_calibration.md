# Direct curve learning on ordinary recorded events

16 December 2026 UTC. [Source and split](array_data.md) · [Residual model protocol](array_calibration.md) · [Configuration](../configs/response_cal.json)

The residual models struggled to predict ordinary validation events, even though many attained low one-step error. At .001 and .003 respectively only 14 and 19 of 160 passed both validation checks. The [fixed curve regressions](array_baselines.md) were considerably more accurate there. One possible cause is training with the benefit of every previous true reading and having none after the first at test time.

Use the same training examples, query times and labels. Repeat the very first reading throughout each sequence and predict the change from that reading at every point. A model now receives exactly the same information in training and at test time. Use the regular Transformer head without the residual addition or duration multiplier. Retain the same 16 outputs, mean squared loss, optimizer, batch, training budget and common .003 rate selected on validation. This intervention changes the prediction target as well as the need to feed forecasts back into the model. Treat comparisons to one-step training as comparisons of methods.

Cross 12 feedforward choices with the following three input conditions. Give every model a 22-column embedding including the initial reading, current pair of settings and interval. Fill inactive columns with zero, so paired models share initial weights for each seed.

* Plain uses no additional inputs.
* Elapsed adds the cumulative time since the beginning of the event divided by 48 seconds.
* Known adds the previous setting as well, copied from the first token. It is available to the caller for every simulated query. The switch happens at one quarter of the total time in every example.

The feedforward choices are SwiGLU, decaying and state-dependent SwiGLU, GRU, power-GRU, affine relaxation, feedback relaxation with and without a physical clock, CfC, low-rank feedback, two-stage in both blocks and its constant-time counterpart. All are grafts inside the original attention trunk except the unchanged SwiGLU control.

Use four earlier seeds 69001, 69002, 69003 and 69007 and four further seeds 69008, 69010, 69022 and 69035, the first lexicographic combination from 69008–69047 balancing hardware assignments over both records. Keep the validation set fixed. Report mean event RMSE and the direct task's usual validation gate, full path RMSE below half that of predicting zero change. This gate differs from the one-step and rollout gate on the previous method. The common endpoint errors are comparable. Rank settings only on ordinary validation. Seek to understand the contribution of time and access to the old setting. No test events are in this study.

Run 576 first fits and check every prediction again on the four available RTX PRO 6000 GPUs on ML2, allowing 20 minutes per worker plus 10 minutes for verification. Allow up to 6 GiB of scratch and 5 GiB of compressed data. Stop if another user needs the cards. Keep all inputs, forecasts, checkpoints, losses, times and hardware data private. Release compact summaries only after identity and checksum checks.
