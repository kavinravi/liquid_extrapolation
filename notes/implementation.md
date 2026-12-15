# Implementation and cost record

## Plan before training

1. Build three CPU generators and exact/reference transitions in `src/tasks.py`. No downloads. Generate complete independent rows with a local RNG. Keep the reserved test laws out of the executable pilot.
2. Implement the common trunk and three interchangeable last sublayers in `src/models.py`. Initialize common modules before the differing sublayer. Match [the published PyTorch CfC](https://github.com/raminmh/CfC/blob/main/torch_cfc.py#L55-L146), using a stacked linear projection with the same row groups. Verify against four separate affine maps and gradients.
3. Implement teacher forcing, history-safe rollout and simple controls in `src/evaluate.py`. Exercise causal masking, row resets, scalar dynamics, split isolation and counterfactual perturbations in `tests/`. No segment packing, scan, custom kernel, language pretraining or RL.
4. Use `python -m src.pilot` with a JSON configuration. Save metric records, checksums and ignored local final weights. Time CPU smoke first. Use measured CUDA smoke throughput to budget the predeclared register pilot, then reassess against the cap before the remaining two tasks. All performance estimates will be labeled by machine and measurement scope.
5. Write a collaborator summary and log failed as well as successful comparisons. Stop after the screen. Document future tuning choices before evaluating the held-out shifts.

## Accounting

For input width $F$, output width $Q$, hidden width $d$ and two blocks, the SwiGLU and CfC networks have $20d^2+(29+F+Q)d+Q$ learned scalars. GRU has $d$ additional biases. This is checked against the actual PyTorch parameter totals.

Dense matrix forward FLOPs per batch count one multiply-add as two operations. Input and output projections, QKV, attention output and both sublayers give $2BT[20d^2+d(F+Q)]$. Both layers' score and value products contribute $8BT^2d$ at full square size. This is an algorithmic count at actual shapes. It excludes special functions, gates, normalization, bias, optimizer and data generation. Causal kernels may skip some masked entries. Hardware counters and backward FLOPs are unmeasured. A fused GRU and a Python-loop CfC can have quite different runtimes at this same count.

Synchronize CUDA around timing. Report train-only tokens/s, elapsed fit time, end-to-end time, batch-one full 24-token forward latency after warm-up and peak allocated CUDA memory. CPU RSS is process-wide. In particular, latency of this full-prefix implementation includes Python dispatch and does not measure cached decoding. Controls use the same floating-point policy and the same examples.

## Measured costs on the local RTX 5090

The 16-update [CPU smoke run](../results/smoke_cpu/register/metrics.json) on one CPU thread measured 113.0k, 105.3k and 101.5k training tokens/s for SwiGLU, GRU and CfC. The corresponding [GPU smoke run](../results/smoke_cuda/register/metrics.json) gave 4.45k, 24.75k and 23.21k. The first CUDA arm alone took 5.52 s. Multiplying these three training times by 32 to estimate 512 steps gave 242.31 s for the first three fits, against a 300 s cap. Actual register training took 18.64 s. Short cold-start measurements were a poor predictor.

All nine pilot fits used seed 17. Dense MFLOPs are per 24-token forward example. Memory is peak allocated MiB during training and across the whole arm. The last column is median synchronized batch-one forward time in milliseconds over 25 trials after five warm-ups.

| Task | Arm | Parameters | MFLOPs | Train s | Tokens/s | Train MiB | Peak MiB | Median ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Register | SwiGLU | 84,610 | 4.2670 | 5.01 | 157,120 | 80.0 | 156.9 | 2.66 |
| Register | GRU | 84,674 | 4.2670 | 3.22 | 244,295 | 95.1 | 231.7 | 0.67 |
| Register | CfC | 84,610 | 4.2670 | 10.42 | 75,478 | 79.9 | 156.9 | 5.82 |
| Pendulum | SwiGLU | 84,226 | 4.2486 | 6.07 | 129,568 | 85.7 | 111.7 | 2.77 |
| Pendulum | GRU | 84,290 | 4.2486 | 2.53 | 310,920 | 100.8 | 154.0 | 2.41 |
| Pendulum | CfC | 84,226 | 4.2486 | 13.57 | 57,971 | 85.7 | 111.7 | 6.33 |
| Switching | SwiGLU | 84,097 | 4.2424 | 3.98 | 197,651 | 82.7 | 110.9 | 0.71 |
| Switching | GRU | 84,161 | 4.2424 | 2.98 | 264,111 | 97.8 | 153.2 | 1.51 |
| Switching | CfC | 84,097 | 4.2424 | 10.89 | 72,242 | 82.6 | 110.9 | 4.17 |

Sources are the [register](../results/pilot/register/metrics.json), [pendulum](../results/pilot/pendulum/metrics.json) and [switching](../results/pilot/switching/metrics.json) records. Each JSON contains each arm's measured training time, gradient norms, clipping count, quarter losses, latency, metrics and checkpoint checksum.

The three CfC training loops took 34.87 s in total vs 15.05 s for SwiGLU and 8.73 s for GRU. These are single-process observations with fixed order (SwiGLU first), GPU startup effects, eager dispatch and different library kernels. They are useful for budgeting. They cannot establish a general speed ranking. Input generation is outside training time, while transferring each minibatch is inside it.

The runner measured 65.39 seconds end to end across all three tasks, including 58.65 s training. Process launch, imports and the separate audit are excluded. A linear estimate for three new seeds at this exact size is about 196 seconds of runner time plus startup and inspection. No follow-up jobs were launched. There is no basis for extrapolating these numbers to a different GPU, model size, context length or cluster.

**Precision caveat.** The models and data used float32 and deterministic algorithms. PyTorch on this host allows TF32 in cuDNN RNN operations while ordinary matrix multiplication used the highest precision setting. The precise kernel arithmetic was not traced. Cross-backend replay discrepancies are reported in the [log](research_log.md). A future compute study should explicitly set the backend policy, counterbalance arm order, warm up training kernels and repeat timings.
