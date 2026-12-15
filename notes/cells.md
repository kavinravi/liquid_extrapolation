# Which part of the update actually composes?

Written on 13 December 2026 Pacific after the [composition study](composition.md) and the first continuous-state searches. This is a matched, exploratory experiment motivated by a strong result for the attention-free CfC. It uses the **same** 16 task-seed pairs, training examples, target actions and evaluation inputs. It is a mechanism comparison and does not add independent seeds to the preceding estimates. Use all previous point and global results for context, including ID failures. The held-out bank for the original three tasks is unrelated.

## Could a simpler nonlinear map do it?

Each pointwise-context model sees only the current one-hot symbol and carries a state to the next step. Every interval is 0.24, so there is no variation to identify a continuous clock. Use one post-input LayerNorm and the residual symbol readout of the original composition study. No action lookup table is hard-coded in a learned network.

- **Elman.** The state is tanh of a linear recurrence plus a two-layer SiLU input drive with middle width 160. **LSTM** has 48 state coordinates plus the cell memory and a learned projection to 64 outputs.
- **Direct, average, multiply, carry, gate.** Concatenate the 64 input and 64 state values, pass through a SiLU layer, then a linear map with one, two or three output vectors. The middle width is the nearest integer to 384 divided by two plus the number of vectors, giving approximately 24,576 matrix entries in all cases. Write the candidate(s) as tanh of their logits and the gate as a sigmoid. Direct uses only one candidate. Average means two candidates with equal weights. Multiply gates one candidate against zero. Carry interpolates between the previous state and one candidate. Gate interpolates between two candidates with a learned gate. Gate removes the redundant split of the constant-time CfC logits into an intercept and slope.
- **Liquid.** The existing exponential feedback relaxation in pointwise context sees a normalized duration of one. It is algebraically a carry cell with a sigmoid write gate because one minus exp of negative softplus equals sigmoid. This training run differs in its initialization and order of operations. Do not count that parameterization as a separate mechanism.

## Does the length of the attention history matter?

For both attention layers allow either two or four keys, including the current key. Keep every other operation of the full Transformer, including ALiBi, normalization, time channel and residual paths. The output immediately before recurrence sees at most three or seven symbols respectively. The transition still uses the entire recurrent history. Compare CfC and GRU with the **same initial weights** as their full-context versions. Also fit the direct nonlinear update with global attention and each window. Test the equivalence of the large-window and global implementations and verify the suffix lengths.

## Decisions

For each fit check 95% final accuracy at 24 tokens. Report the old Act, End and Space outcomes at 48, 96 and 192 and the number of seeds with all paths entirely correct in every view. A simpler model can refute the need for interpolation, and a finite window can refute the need to remove attention. A test-set ceiling does not prove all-length correctness. Exhaustive and numerical checks are secondary. Correctness of the fitted real-valued equations makes no claim about convergence of another training run.

The [grid](../configs/cells.json) adds 240 fits, 15 arms, eight seeds and two tasks. A [30-fit check](../configs/cellcheck.json) is excluded. Use at most two GPU-hours in the 16 GPU-hour study budget. Preserve every fit record exactly as in the preceding comparison.
