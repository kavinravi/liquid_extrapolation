#!/usr/bin/env bash
# Recompute the compact research tables and figures. Does not use GPUs or raw weights.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
python -c 'if not __debug__: raise RuntimeError("Rebuilding requires Python assertions")'
python -m scripts.compare
for study in grids composition cells measured probes; do
    python -m scripts.extension_results "$study"
done
for module in structured_results circuit_results state_results confirmation_results transfer_results \
              closures replay_results harness_audit inventory study_figures; do
    python -m "scripts.$module"
done
