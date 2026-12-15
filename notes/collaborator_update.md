# Liquid extrapolation · 14 December 2026

**We found one strong interval-extrapolation result and a more general problem with how we test length.**

With 12 matched seeds, giving the recurrent update access to its own state reduced switching-system rollout error from 0.1782 for an input-only relaxation to 0.0908. A GRU hybrid reached 0.1685. Giving the models four smaller steps per observation brought feedback and GRU to 0.0157 and 0.0159. This makes the advantage conditional on how much computation is allowed between observations. The predeclared two-family criterion failed. On measured circuit data, temporal convolution won.

The more interesting finding came from tracking a vertex through a sequence of operations. All 16 pointwise GRUs got every final answer right on random active sequences of length 192. A repeating pattern broke every one of them, sometimes within the training length of 24. For 16 pointwise CfCs on those two small tasks, an invariant-region calculation supports correctness at arbitrary length under explicit numerical assumptions. Simpler cells also did well. On three harder actions the neural differences weakened, and a transition table learned from dense labels solved all three. We have no evidence that the behavior is unique to CfC.

My proposed next question is whether a short-sequence test can predict which learned transitions survive arbitrary repetition. We should compare simple recurrences, local attention and table controls, require short-task learning first, and reserve fresh actions and encodings for confirmation. We now have a common evaluator that accepts a complete network or a replacement cell, pairs examples across architectures, and preserves the data needed to replay each trial.

[Results and uncertainty](study_results.md) · [Verification assumptions](real_certificate.md) · [Model interface](harness.md) · [Initial pilot](pilot_update.md)
