# Does training on changed commands teach a reusable update?

16 December 2026 UTC. [Motivation](mixing_twins_replication.md) · [Data](../impact/__init__.py) · [Models](../impact/models.py) · [Config](../configs/impact_pilot.json)

Use system 60091. The earlier Mild results show that a pass based only on short error can mask near-zero response to replacing all four commands. Test the roles of pairing, loss weighting, input features, summing displacements and evaluating motion at the current state. No significance tests on this pilot.

## Same 32,768 terminal readings

Use [the two amplitudes](mixing_pilot.md) with shared underlying random numbers, numerical references and the same model initialization per task. Pack two independent command words into the two channels of each training example. No communication is possible between them before scoring the loss. Each ends with its own noisy scalar, with noise standard deviation .2. Never supply an intermediate state.

* **IID** has independent starting points and terminal questions.
* **Paired** copies the first starting point and question to the second path. Commands and noise agree exactly with IID. This halves the number of distinct resets.
* **Focus** uses the exact Paired inputs and the same answers. On the terminal error pair $(e_1,e_2)$ the loss is $(\bar e^2+9(e_1-e_2)^2/4)/5$. This reweights the response relative to the mean and preserves the scale for independent equal-variance zero-mean errors. For the unmodified MSE harness apply $(2I-S)/\sqrt5$ to the labels and training predictions, with $S$ swapping channels. The untransformed labels are stored in Paired. Evaluation always returns the two individual predictions.

Use 512 AdamW steps, 32 pairs per batch, width 32 and 32 warmup steps. The harness counts 65,536 paired positions per fit. This corresponds to 131,072 physical commands and 32,768 scalar labels. The computational probes similarly operate on a pair, with a single forward pass counting operations on both paths. Every architecture uses the same known terminal projection.

## Changing only one part at a time

Compare the two-block SwiGLU, Liquid, GRU and CfC causal Transformers at six levels. All have the same four-head ALiBi attention, first block and position-independent width. Every level after Raw starts by predicting zero displacement through a zeroed last linear layer. The changed input and output dimensions affect parameter counts. Counts for these 24 networks are 21,778–22,882.

1. **Raw** is the original model receiving sine and cosine of the start once. It predicts sine and cosine components at each token.
2. **Reset** broadcasts those start features and predicts two angular displacements from the start. These changes introduce a strong skip connection and guarantee bounded projection.
3. **Cross** adds all products of the four start features, the four command type indicators and the two controls. This makes control interactions explicit without specifying the affected coordinate.
4. **Sum** uses exactly the same network as Cross but predicts velocity. Integrate by summing velocity times duration. Both heads can depend on the ordered history of commands.
5. **Fixed** sends only the command type and duration through the network. The output is a matrix per position with 16 coefficients mapping the eight products of two controls and four start features to two velocities. Sum velocity times duration. The matrix may depend on all earlier types and times.
6. **Live** has the exact weights and operations of Fixed except that it evaluates those four periodic features at the current **predicted** position. Neither network is told which coordinate moves. Both can also model self-coupling and change with history.

Include two learned **Table** controls that replace the last two networks with four constant 16-coefficient tables (64 parameters), one per type. Initialize at zero and multiply by four before use. Finally include the earlier **Tied** control given the affected coordinate, phase structure and correct integration rule (8 parameters). All of these are learned from the same terminal observations. Differences across the six levels need not be attributable to the recurrent cell. Use within-level comparisons to address that question.

## Evaluation

Test each system on 512 pairs with a shared reset and question, across the three designs. Keep both the original absolute RMSE criterion and the [response score](mixing_twins_pilot.md) with original-length minimum .10. Use 4 commands for ID, 2, 8, **16** and 32 for transfer, 16 commands each split into two halves (Fine), 4 commands at the other amplitude (Other) and 16 at the other amplitude (Joint). Evaluate response on all conditions, including failures at ID. Fine discrepancy compares predictions directly to the unsplit path. Check the analytic table solution, gradients, paired label transforms, independence of the two channels and matched noise. When reporting extrapolation require both short checks to pass. Log failures and keep the first attempt as the outcome.

A separate random-label timing exercise on draw 59990 gave .28–1.59 s per fit for training. Check all 162 cases before fitting. Use two low-priority one-thread CPU workers for at most ten minutes each, ten further minutes for checks and replay, and at most 1 GiB private output. No GPU or original held-out split.
