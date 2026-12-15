# Liquid extrapolation · 13 December

**The most promising lead is memory across gaps.** A small Transformer with a closed-form continuous-time (CfC) cell kept a bit through 24 extra distractors in 507 of 512 cases. An equally sized SwiGLU Transformer got 437 right and a GRU hybrid got 491. All three reached 100% on ordinary sequences.

Only the final feedforward sublayer changed. Attention, position bias, training examples and optimizer schedule stayed fixed. The time interval was constant in the memory task. When we reset the trained CfC state at every token, accuracy on the long gaps fell from 99.0% to 72.5%. That points to recurrent memory. The role of continuous time remains open.

The broader hypothesis missed its two-task threshold. SwiGLU had the lowest rollout error when we changed pendulum stiffness and when we lengthened the sampling interval of a switching system. GRU led when we changed regime duration alone. The explicit time input helped CfC relative to suppressing it in the same checkpoint, yet the model still trailed both controls when sampling slowed.

A [published language-model paper](https://doi.org/10.1177/18758967261494074) already describes replacing feedforward layers with CfC. The useful contribution would be finding when the additional state helps and which simpler mechanisms reproduce it.

**Suggested next decision.** Keep the final conditions sealed. If we continue, first repeat the memory comparison over paired seeds and add an input-only affine gate. Separate longer sequences from longer gaps by matching the last-write distance. If the advantage disappears against simpler gates, focus the paper on that boundary. The current evidence gives no reason to scale up or optimize kernels.

This was a one-seed development screen on a local RTX 5090. No action is needed during vacation.

[Curves and results](pilot_results.md) · [Protocol](benchmark_protocol.md) · [Related work](literature.md)
