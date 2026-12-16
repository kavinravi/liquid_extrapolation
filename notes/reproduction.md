# Reproduce or audit the experiments

Use **[the harness](harness.md)** for new models. The older drivers below exist to reconstruct the recorded research. The H1/H2 and additional circuit validation sets were evaluated after local protocol freezes. They have since been inspected. Keep them out of new model selection and use fresh conditions for independent confirmation.

## Check GPU usage and the newer sweeps

Run `python -m scripts.gpu_usage` on the exported repository. It verifies the ML2 trial hashes, replay coverage, per-card time conflicts, auxiliary log metadata and sample receipts used in the [compute ledger](../results/telemetry/README.md). The [offline viewer](../results/telemetry/usage.html) updates with the CSVs. The [method](gpu_usage.md) explains the separately estimated time and which intervals have power readings. Local pilot and CPU-only studies are outside the ML2 totals.

For the post-pilot studies use `CUDA_VISIBLE_DEVICES="" python -m scripts.sweep_audit` for read-only checks on the compact export. Use `bash scripts/reproduce_sweeps.sh` on a disposable copy for a full rebuild of derived tables and figures. It includes the compute ledger. Raw weights, prediction archives and most third-party data are kept separately. The sections below describe the original experiments.

### Reusing saved Transformer weights

The [frozen clock](folding.md), [reference population](cohorts.md), [branch](retrofit.md) and [long-hold](hold_pilot.md) experiments all depend on private source weights. Compact analysis only requires their verified summaries. To evaluate again on ML2, the working directory for each package is a sibling of `sweeps/`. Preserve the original `sweeps/<study>/trials/<task>/<seed>/<model>/attempt-001/` layout. Verify the corresponding source package and input hashes before reusing it.

| Config prefix | Run with | Original folders | Check of the source models |
|---|---|---|---|
| fold | `python -m blends` | blend_a, blend_b | `python -m scripts.fold_weights` |
| cohort | `python -m cohorts` | share_a, share_b | `python -m scripts.cohort_weights` |
| retro | `python -m retrofits` | blend_a for the pilot and retro_a, blend_b for retro_b | `python -m scripts.retro_verify retro_pilot` |
| hold | `python -m retrofits` | blend_a for the pilot | `python -m scripts.hold_verify hold_pilot` |

The `plan` and `check` subcommands expect the full configuration path, such as `configs/retro_pilot.json`. Use a new output directory for a new run. The original frozen and branch verifiers also accept `--verify` after completion. This option expects the named historical outputs in the original layout. The branch test reuses the original task names so that each job has an unambiguous source checkpoint. Its own module supplies the training stream, post-training branch and additional longer tests.

The independent [peer information bound](peer_scale.md) has no model weights. To regenerate its Monte Carlo evidence on a clean CPU copy, create `results/sweeps/private/` and use `CUDA_VISIBLE_DEVICES="" python -m scripts.peer_scale --record`. The private peers folder must be absent when recording. With the original private draws available, omit `--record` to verify the arrays and scores. The compact rebuild checks the exported risk table and renders the figure without the multi-gigabyte draws.

## Rebuild the report without weights or a GPU

Run from the repository root on Linux or WSL. The local analysis used Python 3.12.3 and [these packages](../requirements.txt). Install the appropriate PyTorch build for your machine. The CUDA machine used Python 3.14.4, [these training packages](../results/study/requirements-ml2.txt) and a separate SciPy 1.16.1 installation for harness reporting. The [cluster log](cluster_log.md) records the actual environment and exceptions. Leave Python assertions enabled.

```sh
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
bash scripts/reproduce.sh
```

The [rebuild script](../scripts/reproduce.sh) writes 45 research CSVs and four figures to [results/study](../results/study/), updates the [harness verification summary](../results/study/harness/verification.json) and regenerates 36 dense transition tables under the ignored `private/` directory. It overwrites derived files. Use a disposable copy if you have changed those files. We rebuilt all 50 outputs from an export without those derived files and compared SHA-256 digests. All agreed in the tested local environment. Versions of BLAS, fonts and plotting libraries can affect other environments.

The script checks the compressed ledgers, expected task/seed/arm combinations, source and configuration hashes, held-out links to training records, stored graph transitions and replay transcripts. It reproduces the analysis from recorded outputs. Testing that the saved networks actually predict those arrays is a separate operation below. Early attempts and their errors in the first historical replay transcript are expected. The last pass is named `verified`.

The optional measured-data test requires the exact [Parallel Wiener–Hammerstein ZIP](measured.md). On a clean copy without the ZIP, 307 tests passed and only that check skipped. With the file the local suite passed 308 tests. The research table rebuild works offline without it. The original ZIP is excluded from the portable copy.

```sh
export PARWH_ZIP=/absolute/path/to/ParWHFiles.zip
printf '%s  %s\n' 9d01efe9264a921f83b326ee72fdd1ba0e87063cb67265b750efb8e04a4b385d "$PARWH_ZIP" | sha256sum -c -
CUDA_VISIBLE_DEVICES="" python -m pytest -q
```

## Where the evidence lives

| Question | Inputs and drivers |
| --- | --- |
| Which runs finished, and how much did they cost? | [Every original attempt](../results/study/inventory.csv), [study totals](../results/study/inventory_summary.csv), [inventory builder](../scripts/inventory.py). Trial IDs reference raw record hashes. FLOPs cover supported forward operators on a single nominal ID example. |
| Which hypotheses passed? | [Frozen rules](confirmation.md), [per-seed scores](../results/study/heldout.csv), [12 primary comparisons](../results/study/heldout_contrasts.csv), [secondary checks](../results/study/heldout_secondary.csv) |
| Which conditions were shared? | Each `results/study/<name>.json.xz` contains a `data` map, trial data keys, source hashes, device metadata and `runs`. The [version snapshots](../results/study/versions/) preserve the old model and extension runners. |
| Which numerical problems occurred? | [Recovery traces and summaries](../results/study/recovery.json), [prefix tie](../results/study/shape_probe.json), [all four replay passes](../results/study/replay.csv) |
| How was the evaluator exercised? | [CPU smoke](../results/study/harness/smoke/), [checkpoint-only](../results/study/harness/checkpoint/), [ml2 catalog](../results/study/harness/ml2/), [earlier fixture](../results/study/harness/v4/), [integration audit](../scripts/harness_audit.py) |
| What is the scientific interpretation? | [Results](study_results.md), [invariant argument](real_certificate.md), [timeline](cluster_log.md), [prior work](literature.md) |

The study index counts original attempts exactly once. It excludes pilots, probes, recovered fits, counted transition tables and all short integration fixtures. An ID pass is a basic learnability check. A significant paired difference, an ID pass and a practical effect threshold are different criteria.

## Inspect a new harness run

Use the [five-task smoke and checkpoint walk-through](harness.md#first-run). For a run you already generated, the checks below first verify input, log and output bytes and rescore the saved arrays. Replay then loads each trusted state dict and runs the model again. It requires a new output filename.

```sh
export CUDA_VISIBLE_DEVICES=""
run=results/local/harness-smoke
python -m harness audit "$run"
python -m harness replay "$run" --config configs/harness_smoke.json --out "$(mktemp -d)/replay.json"
```

Use `report/study.json` for CSV hashes. To inspect an individual loss or prediction from the smoke example, the training array indexes update, example within batch and token. The original input row is `update * batch_size + example`. Scores on observed dynamics distinguish a direct one-step forward pass from the free rollout stored under the `_path` key.

```python
import json
from pathlib import Path
import numpy as np

root = Path("results/local/harness-smoke")
trial = root / "trials/switching/11/decay/attempt-001"
record = json.loads((trial / "record.json").read_text())
trace = np.load(trial / "training.npy", mmap_mode="r")
print(trace["token_loss"][0, 0, 0], trace["grad_norm"][0])
key = record["data"]["dt2"]["key"]
with np.load(root / "data" / f"{key}.npz") as d, np.load(trial / "predictions.npz") as pred:
    print(d["x"][0, 0], d["y"][0, 0], pred["dt2_path"][0, 0])
    err = pred["dt2_path"].astype(float) - d["y"]
    np.testing.assert_allclose(np.sqrt(np.mean(err**2)), record["primary"])
```

## Check every built-in pairing

The [ml2 CPU transcript](../results/study/harness/ml2/native.log) records 471 supported model–task pairs, including 2,116 distinct length checks counted across those pairs. The small width and single initialization test compatibility. To repeat it, set `PARWH_ZIP` as above and run the following from the project root. The check includes a backward pass and makes no optimizer updates.

```python
from harness import TASKS, available
from harness.plan import resolve_config
from harness.runner import check

for name in TASKS:
    models = {arm: arm for arm in available(name)}
    cfg = resolve_config(dict(tasks=[name], models=models, baseline="gru",
                              seeds=[41], case_seed=88447, training=dict(width=16)))
    check(cfg, device="cpu")
```

## Verify the private raw archive on ml2

The original files are private to the project owner on ml2 under `~/liquid-extrapolation/2026-12-13/`. The [29 checksums](../results/study/archives.txt) cover 33,966,990,588 compressed bytes. Each archive also has a colocated checksum. From a copy of this project on that machine, verify before extraction. A full extraction needs over 53 GiB. The scratch path used by the workers is temporary. The archive directory in the owner's home is the durable copy.

```sh
index="$PWD/results/study/archives.txt"
archives="$HOME/liquid-extrapolation/2026-12-13"
(cd "$archives" && sha256sum -c "$index")
```

For example, extract just the original replication trials into an empty working directory on a sufficiently large filesystem. The first command below uses the current directory as the parent. Keep the project root as the working directory for all Python commands.

```sh
mkdir -p results/local
work=$(mktemp -d "$PWD/results/local/audit.XXXXXXXX")
tar --zstd -xf "$archives/replication.tar.zst" -C "$work" runs/replication
python -m scripts.study_audit configs/replication.json "$work/runs" "$work/replication.json.xz"
```

The audit checks all raw data hashes, inputs, labels, weights, predictions, losses and recomputed scores. Original trials have `training.npz`, `weights.pt`, `predictions.npz` and `record.json`. Each failed polar trial has an `error.json`. The archive for that study is `structured.tar.zst`, with diagnostics and retries in `recovery.tar.zst`. Each training archive contains a study directory under `runs/`. Use the corresponding study name from the index. The preserved source bundles in the archives and [matching earlier files](../results/study/versions/) account for source changes between stages. In the absence of a Git commit, these byte hashes identify the code.

**Older ledger format.** Keep the original compressed ledgers as the hash references. The first exporter stored `shard` as an integer and wrote `record_sha256` last. After supporting resumed workers it used string shard IDs and moved that field. This affects replication, sensitivity, grids, composition and measured. In an archive restoration test, all 200 replication trials and 176 distinct data banks passed. Restoring the original shard type and field order reproduced the compressed replication ledger byte for byte. The following check works on the new export without changing either file.

```sh
python - "$work/replication.json.xz" <<'PY'
import json, lzma, sys

with lzma.open(sys.argv[1]) as f:
    current = json.load(f)
with lzma.open("results/study/replication.json.xz") as f:
    original = json.load(f)
for row in current["runs"]:
    row["shard"] = int(row["shard"])
assert current == original
PY
```

To rerun inference on the **original hardware** select one free assigned card, one process per card. This single-worker example covers the extracted replication data. The full stored replay used all 12 study paths in the [listed order](../scripts/replay_results.py) with four workers, distinct `--shard` indices 0–3, `--shards 4` and separate output files. The replay command loads saved arrays, so it needs no dataset download. The stored raw replay archives are `full_replay`, `recheck`, `release` and `verified`. `harness_tests` holds the final GPU integration run, while `harness_catalog` preserves the earlier version. Keep each archive's source and logs separate when restoring multiple versions.

```sh
CUDA_VISIBLE_DEVICES=0 python -m harness replay "$work/runs/replication" --device cuda --out "$work/check.json"
```

For the current evaluator alone, `report_guard.tar.zst` contains the two source bundles `qabase.tgz` and `harness6.tgz` plus the [report check](../results/study/harness/ml2/guard-tests.log). Extract both inner bundles into the same new folder. With the environment installed, that folder is sufficient for the smoke command. The current [reporter](../harness/report.py) adds a guard against repeated checkpoints. The archived GPU fixture and historical replay used [the earlier reporter](../results/study/versions/report-v5.py.txt). Their other ten harness files match the current ones. Re-exporting every GPU fixture table with the guard produced byte-identical results. Use the original source snapshot for replaying a run under its recorded identity.

The [historical verifier](../harness/replay.py) checks every stored discrete decision and uses `atol=1e-5, rtol=1e-4` for predictions and `atol=1e-5, rtol=2e-4` for metric comparisons. Maximum absolute prediction error on the original hardware was zero, stronger than the tolerance. A CPU or different kernel can differ numerically. The [causality and independence probes](harness.md#tensor-contract) are additional diagnostics and use a different rule.

### Recheck the final banks from raw outputs

In another new `work` directory, extract each named subdirectory from the corresponding archive. Use the original compact training ledgers from this project for the cross-references. The held-out audit rewrites only the copy in the temporary directory. The validation audit also needs `PARWH_ZIP` as described above.

```sh
export CUDA_VISIBLE_DEVICES=""
mkdir -p results/local
work=$(mktemp -d "$PWD/results/local/final-audit.XXXXXXXX")
for name in confirmation position mechanism measured circuit; do
    tar --zstd -xf "$archives/$name.tar.zst" -C "$work" "runs/$name"
    cp "results/study/$name.json.xz" "$work/"
done
tar --zstd -xf "$archives/heldout.tar.zst" -C "$work" heldout
tar --zstd -xf "$archives/validation.tar.zst" -C "$work" validation
python -m scripts.heldout "$work" --audit
python -m scripts.audit_validation "$work"
```

The [held-out driver](../scripts/heldout.py) without `--audit` is the original one-time scoring path. The [circuit driver](../scripts/validation.py) originally scored another 128 neural models plus two fitted FIR references. The commands above inspect existing predictions. Reusing known data gives no new statistical replication.

## Independent state checks

Run `python -m scripts.closures` on the compact export for the graph structure and labels at 17 levels. For a separate re-evaluation from the fitted tensors, the owner's local workspace also contains `results/study/private/proof-check.tgz`. Its SHA-256 is `a5b367df58f2bcbc499de8b1220cb215704fa327171c57ceabbcf8267e27b8b0`. This private package includes the 16 weight sets and covers and is excluded from the source export.

```sh
sha256sum -c results/study/private/proof-check.tgz.sha256
proof=$(mktemp -d)
tar -xzf results/study/private/proof-check.tgz -C "$proof"
(
    cd "$proof"
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -m scripts.closures --weights results/study/private/cfccheckpoints.npz
    python -m verification.recheck
)
```

Expected counts are 31,353 reachable labeled states, 94,131 edges including initialization and 484,113 numerical enclosure checks. The latter command writes a new `continuous.json` inside the extracted package, including fresh runtimes. The [assumptions and evidence](real_certificate.md) limit what follows from those checks. To inspect the original searches, see [rounded graphs](../scripts/certify.py), [extended state limits](../scripts/cap_check.py), [region search](../verification/cover.py) and [the independent graph evaluator](../scripts/certcheck.py).

## Earlier fitting drivers

For new comparisons, prefer `python -m harness run`. The following is a reconstruction map for reading historical experiments. It uses the original training loops, which have different instrumentation and failure handling.

| Stages | Module | Protocols |
| --- | --- | --- |
| replication, sensitivity | `study.run` | [Replication](replication.md), [sensitivity](sensitivity.md) |
| confirmation, position, mechanism | `study.run` | [Lock and ablations](confirmation.md) |
| grids, structured | `extension.run` | [Paired resolutions](grids.md), [physical priors](structured.md) |
| composition, cells, transfer | `extension.run` | [Actions](composition.md), [local context](cells.md), [larger actions](transfer.md) |
| measured, circuit | `extension.run` | [Measured data](measured.md), [additional controls](circuit.md) |

The following small CPU example exercises both old schemas. The `check` and `gridcheck` configurations have no scientific role. Audit writes to the new directory. A full historical grid substitutes the matching [configuration](../configs/), an allocated device and measured time and storage budgets. The GPU runners require a single numeric `CUDA_VISIBLE_DEVICES` per process, `--device cuda`, a distinct zero-based `--shard` and the worker count as `--shards`. Every worker sees the same output root and protocol version. Use separate output directories for different source snapshots.

```sh
export CUDA_VISIBLE_DEVICES=""
mkdir -p results/local
work=$(mktemp -d "$PWD/results/local/legacy.XXXXXXXX")
python -m study.run configs/check.json --out "$work/runs" --device cpu
python -m scripts.study_audit configs/check.json "$work/runs" "$work/check.json.xz"
python -m extension.run configs/gridcheck.json --out "$work/runs" --device cpu
python -m scripts.study_audit configs/gridcheck.json "$work/runs" "$work/gridcheck.json.xz"
```

The original structured workers stopped on overflow. [Continuation](../scripts/continue_grid.py) recognizes only matching recorded numerical errors. [Failure reconstruction](../scripts/replay_failure.py) and [recovery](../scripts/recover.py) use original card indices and separate outputs. The [endpoint intervention](../scripts/grid_probes.py), [identity-word control](../scripts/rewrites.py), [finite witnesses](../scripts/witnesses.py) and [expanded motif tests](../scripts/word_probes.py) consume frozen models and verified training ledgers. Never merge their predictions with independent training runs.

### Original local pilot

[Three pilot files and curves](../results/pilot/) predate the cluster studies. The [pilot analysis](pilot_results.md) records one seed per task. To rerun only the 16-update CPU smoke example, start a fresh output directory.

```sh
CUDA_VISIBLE_DEVICES="" python -m src.pilot register --device cpu --out results/local/pilot-smoke
```

For the original 512-update schedule, substitute `--config configs/pilot.json` and run each of `register`, `pendulum` and `switching` into its own new folder. The pilot used CUDA. `python -m scripts.plot` draws the original figure from the saved JSONs. `python -m scripts.audit` needs the ignored original pilot state dictionaries in their original folders. The historical [CPU](../results/pilot/audit_cpu.json) and [GPU](../results/pilot/audit_cuda.json) summaries remain available without those files.
