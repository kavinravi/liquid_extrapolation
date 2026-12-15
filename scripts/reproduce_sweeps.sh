#!/usr/bin/env bash
# Run on a clean compact copy. Rebuild derived files from exported scores, without training.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
python -c 'if not __debug__: raise RuntimeError("Rebuilding requires Python assertions")'

python -m scripts.sweep_audit
for module in sweep_summary alias_bound balance_summary order_contrasts fractional_contrasts \
              sign_witness check_signs check_tableau half_cycle check_collocation \
              implicit_cost root_floor smooth_check radial_contrasts; do
    python -m "scripts.$module"
done
for study in resonance_replication driven_replication; do
    python -m scripts.resonance_contrasts "$study"
done
for study in hybrid_pilot stage_check hybrid_cpu; do
    python -m scripts.sweep_contrasts hybrid "results/sweeps/$study/report"
done
python -m scripts.sweep_contrasts placement results/sweeps/placement_cpu/report
python -m scripts.sweep_contrasts clock results/sweeps/clock_pilot/report
python - <<'PY'
from scripts import delay_scores, lift_scores, multiples, offgrid_scores
for module in offgrid_scores, multiples, lift_scores, delay_scores:
    module.analyze()
PY
python -m scripts.sweep_figures
python -m scripts.sweep_audit
