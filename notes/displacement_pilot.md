# Extrapolating to a third displacement

15 December 2026 UTC. The [first memory experiment](keyed_pilot.md) increased the length of a final hold after observing the same number of pulses as in training. Here reduce supervision to one position per physical command, with two pulses in every training history. Ask for the result of **three** pulses on distinct queries and a long release. The anchor law is $f(P)=.82+1.47P$. Use it to check the architecture, signal and resource cost before considering other families. The three additional families in the source have seen simulator checks only. No new hyperparameter selected using their scores.

## Task

Use the same four randomly ordered dictionary entries, gains and unknown key assignment. All clocks are zero through the four dictionary entries. Then alternate one pulse and one free release, each a single token. The first pulse lasts .8 to 1.9 with gain 1. Each subsequent pulse lasts .4 to .8 with gain .5. Every ordinary free period is uniform from .5 to 1. All times are independent. Pick a random permutation of four queries per history, use it in order, and cycle if more are needed. The input holds a value only during dictionary tokens. All targets are positions after a token, including zeros in the dictionary. At test time every prediction uses the input alone.

For one through four and twelve pulses, append one free period of duration $64D$ to the last displacement with $D$ uniform from .5 to 1. Reuse prefixes and $D$ within each test history. Test ordinary release $D$ on three and twelve, $16D$ and $256D$ on three, then the $64D$ period subdivided into 64 equal steps. Repeat with the first query used again on the third pulse at $64D$. ID uses an independent draw of two displacements at training durations. The main endpoint is terminal RMSE on the third distinct displacement followed by a $64D$ wait, with full-path ID required below half the ID RMS target. The ordinary-duration case isolates composition. Other tests isolate duration, additional steps and repetition.

## Cells

Keep 19 learners. The [centered read](centered_pilot.md) uses strength .25 throughout. It was chosen from a one-seed development result. For read comparisons use the original softmax, the fourfold sharper softmax, and simplex projection where indicated in the [config](../configs/displacement_pilot.json). Within the Transformer compare ordinary SwiGLU, GRU, state-dependent liquid and a learned rotation in 16 planes with input, estimated or true state feedback inside the model. All share the centered read and the same attention and residual structure. The word true here refers to the model's own current state. None sees any simulator state. In the specialized arms skip the four initial exact zero-time identity steps of the motion model. The attention read still uses the full dictionary. Compare the affine rate, the [Gaussian basis](routing_pilot.md) and their input or two-pass estimates against feedback.

The damping control adds one positive rate $d=10^{-5}+.12\,\mathrm{sigmoid}(6v-1.1)$ with $v$ initialized at zero. For $r=z-u$ and $P=|r|^2$, use $\dot r=(-d+i(w+gP))r$. The endpoint after time $h$ is
$$
 u+r\exp\left(-dh+i\left[wh+gP(1-e^{-2dh})/(2d)\right]\right).
$$
This follows by exponential decay of $P$ at rate $2d$. The model infers $d,w,g$ solely from training positions. In the two-pass control first estimate the trajectory by using $u^2$ as the entry radius squared everywhere, and then the squared displacement from the preceding estimate. Freezing the rates within each pass makes the updates affine. The two methods have the same parameter count. Small $d$ can matter enormously at a long hold. Always include zero prediction on the terminal position as a control.

Use width 32 where applicable, 768 updates, 128 histories of eight tokens per update, 48 warmup updates and the previous optimizer. One CPU worker, 30 minutes and 1 GiB. Use a single seed 17101 and 128 fresh cases per split. Verify full replay, reset, gradients, right-time labels against numerical integration, input matching, prediction consistency across subdivisions, and equivalence of the zero-duration skip.
