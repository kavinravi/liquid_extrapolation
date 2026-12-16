# Liquid extrapolation · 16 December 2026

**The best lead is forecasting delayed measurements when a model has one update per command.** We kept the attention blocks of a causal Transformer and replaced a feedforward layer with recurrent state. An elapsed-time gate controls how fast that state moves toward a learned target. On three simulated sensors downstream of a hidden actuator, the timed feedback model beat ordinary SwiGLU on all 32 new training draws per system. Mean error fell 58%, 66% and 50% on holds roughly twice as long as in training. The gain shrank on every system when training included the actuator measurement.

The same criterion failed for ordering three commands. A smaller decision proved informative. Imagine a spring crossing a target position. Should we increase or decrease the setting to stay close to the target? With eight prior measurements, the feedback model picked the wrong direction in 2.25% of cases versus 10.07% for SwiGLU. Even a rule allowed to know both possible histories but unable to tell them apart would have made at least 7.98% errors in this test. Giving the model the partner's recurrent state more than doubled normalized forecast error.

A timed GRU was competitive. Two ordinary updates often caught up to one feedback update. A fitted physical equation solved the spring problem. The scientific question is when we can predict the value of a clocked recurrence from an ordinary training record. A stronger test is whether the same weights can use a short calibration record on an unfamiliar device. No action needed during the break.

[Working paper](../paper/one_update.pdf) · [What we tested](capabilities.md) · [One corrective move](sweeps.md#can-history-tell-us-which-way-to-move) · [Explore the six orders offline](../results/sweeps/requests.html) · [GPU usage](../results/telemetry/README.md)

## Earlier update · 14 December 2026

**We found one strong interval-extrapolation result and a more general problem with how we test length.**

With 12 matched seeds, giving the recurrent update access to its own state reduced switching-system rollout error from 0.1782 for an input-only relaxation to 0.0908. A GRU hybrid reached 0.1685. Giving the models four smaller steps per observation brought feedback and GRU to 0.0157 and 0.0159. This makes the advantage conditional on how much computation is allowed between observations. The predeclared two-family criterion failed. On measured circuit data, temporal convolution won.

The more interesting finding came from tracking a vertex through a sequence of operations. All 16 pointwise GRUs got every final answer right on random active sequences of length 192. A repeating pattern broke every one of them, sometimes within the training length of 24. For 16 pointwise CfCs on those two small tasks, an invariant-region calculation supports correctness at arbitrary length under explicit numerical assumptions. Simpler cells also did well. On three harder actions the neural differences weakened, and a transition table learned from dense labels solved all three. We have no evidence that the behavior is unique to CfC.

My proposed next question is whether a short-sequence test can predict which learned transitions survive arbitrary repetition. We should compare simple recurrences, local attention and table controls, require short-task learning first, and reserve fresh actions and encodings for confirmation. We now have a common evaluator that accepts a complete network or a replacement cell, pairs examples across architectures, and preserves the data needed to replay each trial.

[Results and uncertainty](study_results.md) · [Verification assumptions](real_certificate.md) · [Model interface](harness.md) · [Initial pilot](pilot_update.md)
