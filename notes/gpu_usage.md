# Counting GPU-hours

[Current ledger](../results/telemetry/README.md) · [One row per study](../results/telemetry/studies.csv) · [Totals](../results/telemetry/totals.csv) · [Collector](../scripts/ml2_telemetry.py) · [Rebuild](../scripts/gpu_usage.py) · [Checks](../tests/test_gpu_usage.py)

## How much compute did the work take?

One GPU-hour means one worker on one GPU for one hour of elapsed time. Four concurrent workers each running for fifteen minutes contribute one GPU-hour. Every reported number concerns the project's ML2 jobs. Only the four RTX PRO 6000 Blackwell boards were used for the new GPU studies. The small local pilot and smoke measurements in the repository on 13 December UTC predate the move to ML2 and are excluded. Local analysis now runs with CUDA hidden.

For the ML2 estimate in a program, read `estimate_h` from the `Total` row of [totals.csv](../results/telemetry/totals.csv). This adds the recorded `worker_h` and the separately estimated `auxiliary_h`. The auxiliary work belongs to the earlier or current sweeps, based on the start of each log. The same row gives the scope of power measurements in `covered_h`. Where this is zero, `board_kwh` is blank. Only add disjoint rows. The group rows add up to the total, including for hours and energy, which the rebuild checks independently.

**Historical local work.** Before the move to ML2 the original 5090 [smoke run](../results/smoke_cuda/register/metrics.json) and [register](../results/pilot/register/metrics.json), [pendulum](../results/pilot/pendulum/metrics.json) and [switching](../results/pilot/switching/metrics.json) pilots report 9.679, 19.528, 24.959 and 20.904 seconds in `elapsed_seconds`. Together these are 75.069 seconds or 0.02085 GPU-hours, outside the school ledger. The [local replay](../results/pilot/audit_cuda.json) reports no elapsed time and has no estimate. Rechecking these files only requires reading JSON.

* **Recorded time** sums trial timers and distinct GPU replay timers. Timers include time the worker spends waiting, doing CPU work and checking data while it holds a GPU. They are neither kernel busy time nor a bill from the cluster. Training and evaluation are subintervals of a trial. Adding either of them again would overcount the job. Hardware sampling overlaps these timers too.
* **Other trial time** includes saving, setup, validation and any latency tests inside the timer. Older experiments included evaluation in the overall time without a separate timer. A zero under explicit evaluation in their rows means it was included elsewhere. For the six failed original trials without an overall timer, use recorded UTC end minus start. The fraction attributed that way is identifiable in timestamp_s. Every attempted fit counts, including failures. Throughput, parameter counts, measured latency and PyTorch peak allocations are preserved in the individual study tables. The memory columns in these tables describe the allocator, whereas the hardware samples include the board's other allocations.
* **Worker spans** count time from the first start to final finish on each worker within a study, including intervening gaps. A resumed worker in the original studies keeps its own label. Add replay times once. This gives a second way to estimate GPU occupancy. Startup outside the first trial, interruptions that left no record, scheduling delays and cleanup outside timers can differ. Reports after workers stop and CPU-only data processing, controls and archives are excluded.
* **Auxiliary estimates** come from [25 distinct logs](../results/telemetry/auxiliary.csv) in the project scratch directory. They cover ten GPU preflight checks, four filter workers, four cached-graft timing workers, rollout benchmarking, both attempts at the earlier cached benchmark, two score recomputations, and the observed and corrected timing runs. The duration is the log's creation through its last write. This can include startup and miss trailing work. Such estimates are shown separately from the trial timers. Never add the same benchmark again from its list of repeated timing samples.

The early studies use the archived JSON in results/study, including diagnostic runs, held-out inference and the four distinct replay jobs. The inventory table summarizes a subset of those fits. Each integration catalogue contributes its own trials and four replay records. For later ML2 sweeps, read attempts.csv **once** and verify the study identity, table hash, replay file hashes and successful replay count. trials.csv and the study index are derived from the same trials. Count only CUDA workers. Historical files provide the elapsed time of the replays, with no timestamp in some cases. The session boundary in the summary is 16 December at 02:46:53 UTC. Both the earlier and current sweep rows include replay corresponding to their own trials. All totals use unrounded seconds before conversion.

Rebuilding also checks for overlaps in the trial timestamps on each ML2 card across studies. For early runs each shard maps to its recorded GPU index, including a resumed worker that uses a different name. For later runs the [launcher](../scripts/ml2_sweep.sh) assigns each shard to the card with the same number. This check covers trials with both timestamps. Verification durations and the separate auxiliary logs do not enter the overlap test. The current-session subtotal includes auxiliary logs created since the session boundary.

## Comparing the cost of two architectures

Open the [interactive ledger](../results/telemetry/usage.html) locally in a browser. The single file embeds the checked tables and makes no network requests. Choose the full project or the period since the restart. Search for a study and select it to see costs by model. The study bars show relative worker hours within the filtered list, including replay. The model bars use the largest trial total in the chosen study as the reference. A search filters the list without changing the time range of the summary. Replays count each verification of a fit, including multiple checks of the original studies. The summary labels when power sampling began.

Use the [model table](../results/telemetry/models.csv) to compare rows **within the same study**. Match task mix, steps, token counts and failures before interpreting speed. Each row groups the original arm or later model label. The same label can refer to a different width, cell or placement in another study. Training tokens are simulator or sensor steps as recorded by the corresponding task. Repeating a trial repeats its workload.

`trial_h` covers every attempt, including failed ones. These rows sum to the total before replay. Throughput divides summed reported tokens by summed training seconds. A blank means the denominator is absent or zero. Peak MiB is the largest reported allocation across the attempts. The replay timers cover a whole worker, and a ten-second hardware interval can span several short trials. Neither time nor energy from those sources is assigned to individual models.

For a single ordinary input, `median_forward_ms` takes the median across the available synchronized trial medians. This measures a forward pass. Autoregressive rollouts, updating a cache, training backward passes and optimization have different costs. Use the minimum and maximum recorded parameter and forward FLOP counts to detect mixed tasks or widths before comparing methods. Each `_n` gives the number of contributing trial records. We leave missing measurements blank. The [counter](../harness/cost.py) covers supported operators, with no correction for elementwise operations, so multiplying by training examples would give an incomplete account of total work. For the original experiments the separate [inventory](../results/study/inventory.csv) reconstructs costs that were absent from those trial records.

## How much power was actually measured?

Per-board sampling began at **07:36:22 UTC on 16 December**, partway through schedule_confirm_b. Previous GPU status snapshots do not support reconstructing energy over past runs. The collector observes the lifetime of a single worker launcher, with a limit tied to that invocation. It samples every ten seconds while the process is alive and exits afterward. It checks process ancestry and the launcher's identity locally. The record stores GPU indices and occupancy flags. It omits GPU UUIDs, PIDs and details of other users' work.

Read energy deltas from the [NVIDIA NVML total energy counter](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html). Divide millijoules by 3,600,000,000 for kWh, or by 1,000 times elapsed seconds for mean watts. The raw files contain time relative to the first sample and counters relative to their initial value. Other fields include UTC, instantaneous observations of utilization, memory usage and temperature, the reported average power, and SM clock. [NVIDIA's field definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html) describe the sampling windows.

Include a ten-second interval only when both ends show our process active and no other compute process on that board. Reject backward counters, exclude gaps over 25 seconds and use the monotonic clock for interval lengths. Average the two endpoint utilization readings with interval length as the weight. Brief events between observations can be missed. These data count board energy over the covered windows, including board overhead. Whole-server energy, cooling, CPU, network and facility overhead are outside the measurement. Never extrapolate the covered energy to the unmeasured history. Use raw per-card files to check coverage, shared windows and maximum temperature.

## Reproduce the ledger

From the checked export run the following with CPU Python. Rebuilding the summaries uses only the standard library.

~~~sh
python -m scripts.gpu_usage
~~~

On ML2 the second command below inspects a single in-progress run. Supply the PID of the existing job leader to the first command at launch, using a different output for each study and phase. The collector refuses existing files and unexpected machines or GPUs. A bounded independent observer on the project host continues through a WSL disconnect.

~~~sh
python scripts/ml2_telemetry.py "$leader" "logs/$study-fit.gpu.csv"
python scripts/gpu_usage.py --live "sweeps/$study"
~~~

The live view counts finished trial records and completed replay workers. It checks trial digests and matches every replay input to a distinct record. It omits an unfinished fit or replay worker. Read `worker_h` for the live trial and replay total. Keep this number separate from the checked ledger once that study is exported. In the ledger, both fit and replay sample files are verified against their transfer hashes. A record of the initial inspection and timing is in the [research log](sweep_log.md).
