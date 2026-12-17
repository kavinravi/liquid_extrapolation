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
              implicit_cost root_floor smooth_check radial_contrasts transfer_summary \
              bridge_summary precision_summary timing_summary volume_contrasts \
              vote_contrasts rearrangement_contrasts exposure_contrasts \
              alignment_contrasts memory_contrasts exchange_contrasts \
              interference_contrasts conditional_contrasts interaction_contrasts; do
    python -m "scripts.$module"
done
python -m scripts.exposure_contrasts --variable
python -m scripts.memory_contrasts --displacement
for study in evidence_replication innovation_replication feature_replication harmonic_replication \
             signed_replication; do
    python -m scripts.evidence_contrasts "$study"
done
python -m scripts.surface_contrasts
python -m scripts.orbit_contrasts
python -m scripts.orbit_diagnostics
python -m scripts.orbit_diagnostics --bridge
python -m scripts.torus_contrasts
python -m scripts.torus_diagnostics
python -m scripts.turn_contrasts
python -m scripts.broad_comparisons
python -m scripts.rotation_memory
python -m scripts.rotation_order
python -m scripts.storage_summary
python -m scripts.endpoint_summary
python -m scripts.endpoint_noise_summary
python -m scripts.endpoint_select_summary
python -m scripts.endpoint_budget_summary
python -m scripts.readout_contrasts
python -m scripts.readout_transition_summary
python -m scripts.readout_path_summary
python -m scripts.speed_summary
python -m scripts.readout_noisy_summary
python -m scripts.readout_allocation
python -m scripts.planar_contrasts
python -m scripts.planar_context_summary
python -m scripts.planar_phase_summary
python -m scripts.planar_recovery_summary
python -m scripts.readout_routing_summary
python -m scripts.unitary_summary
python -m scripts.retiming_summary
python -m scripts.motifs_summary
python -m scripts.motifs_recovery_summary
python -m scripts.motifs_gauss_summary
python -m scripts.motifs_batch_summary
python -m scripts.motifs_validation_summary
python -m scripts.encoders_summary
python -m scripts.encoders_identification_summary
python -m scripts.mixing_summary
python -m scripts.mixing_identification_summary
python -m scripts.mixing_precision_summary
python -m scripts.mixing_active_summary
python -m scripts.mixing_grid_summary
python -m scripts.mixing_jitter_summary
python -m scripts.mixing_offsets_summary
python -m scripts.mixing_twins_summary
python -m scripts.impact_summary
python -m scripts.impact_reduction_summary
python -m scripts.impact_radius
python -m scripts.curves_summary
python -m scripts.graft_tuning
python -m scripts.graft_replication
python -m scripts.graft_cost_report
python -m scripts.held_summary
python -m scripts.schedule_contrasts
python -m scripts.training_budget
python -m scripts.budget_outcomes
python -m scripts.budget_figure
python -m scripts.request_contrasts
python -m scripts.request_view
python -m scripts.history_contrasts
python -m scripts.pause_contrasts
python -m scripts.splice_contrasts
python -m scripts.horizon_contrasts
python -m scripts.response_identity
python -m scripts.context_summary context_pilot context_basis context_time
python -m scripts.early_contrasts
python -m scripts.early_affine
python -m scripts.response_contrasts
python -m scripts.deadlines_contrasts
python -m scripts.inversion_contrasts
python -m scripts.detour_contrasts
python -m scripts.rest_contrasts
python -m scripts.array_contrasts
python -m scripts.voltage_contrasts
python -m scripts.regrid_contrasts
python -m scripts.gap_contrasts
python -m scripts.commission_contrasts
python -m scripts.erlang_contrasts
python -m scripts.commission_inputs
python -m scripts.tank_contrasts
python -m scripts.rig_contrasts
python -m scripts.crossover_contrasts
python -m scripts.crossover_limit
python -m scripts.stair_contrasts
python -m scripts.joint_contrasts
python -m scripts.share_contrasts
python -m scripts.cohort_contrasts
python -m scripts.joint_information
python -m scripts.ratio_bound
python -m scripts.ranking_contrasts --compact
python -m scripts.learning_contrasts
python -m scripts.sector_contrasts
python -m scripts.spin_contrasts
python -m scripts.slot_contrasts
python -m scripts.arrival_contrasts
python -m scripts.bits_contrasts --compact
python -m scripts.sensing_contrasts
python -m scripts.blend_contrasts
python -m scripts.fold_contrasts
python -m scripts.wiring_contrasts --compact
python -m scripts.mixture_contrasts --compact
python -m scripts.retro_summary retro_pilot retro_a retro_b
python -m scripts.hold_summary hold_pilot hold_a hold_b
python -m scripts.hold_filters pilot
python -m scripts.hold_filters confirm
python -m scripts.retro_contrasts
python -m scripts.hold_contrasts
python -m scripts.settle_summary
python -m scripts.span_summary
python -m scripts.peak_bound
python -m scripts.buffer_bound
python -m scripts.stick_summary
python -m scripts.stick_mechanism
python -m scripts.stick_plot
python -m scripts.ring_summary
python -m scripts.rate_floor
python -m scripts.gain_probe
python -m scripts.transient_bound
python -m scripts.affine_obstruction
python -m scripts.four_bounds originals
python -m scripts.four_bounds limits
python -m scripts.probe_curve
python -m scripts.check_curve
python -m scripts.probe_physical
python -m scripts.curve_panel physical
python -m scripts.return_witness
python -m scripts.return_basis
python -m scripts.return_orders
python -m scripts.flux_summary --compact
python -m scripts.field_summary --compact
python -m scripts.field_effects --compact
python -m scripts.flux_anchor --compact
python -m scripts.flux_contrasts --compact
python -m scripts.flux_history --compact
python -m scripts.flux_tables
python -m scripts.magnetic_view
python -m scripts.wiring_tolerance
python -m scripts.wiring_view
python -m scripts.device_view
python -m scripts.curves_identification_summary
python -m scripts.curves_active_summary
python -m scripts.curves_window_summary
python -m scripts.mixing_kicks_summary
python -m scripts.mixing_tail_summary
python -m scripts.count_spectrum
python -m scripts.count_weights
python -m scripts.switch_orders
python -m scripts.switch_scalar
python -m scripts.switch_multiscale
python -m scripts.switch_metric
python -m scripts.switch_smooth
python -m scripts.switch_repeat_summary
python -m scripts.switch_cover
python -m scripts.switch_depth
python -m scripts.switch_acquisition_summary
python -m scripts.motifs_geometry
for study in resonance_replication driven_replication; do
    python -m scripts.resonance_contrasts "$study"
done
for study in hybrid_pilot stage_check hybrid_cpu hybrid_sweep; do
    python -m scripts.sweep_contrasts hybrid "results/sweeps/$study/report"
done
for study in placement_cpu placement_sweep; do
    python -m scripts.sweep_contrasts placement "results/sweeps/$study/report"
done
for study in clock_pilot clock_sweep clock_replication; do
    python -m scripts.sweep_contrasts clock "results/sweeps/$study/report"
done
python -m scripts.sweep_decisions hybrid_sweep hybrid_cpu placement_sweep placement_cpu \
    clock_sweep clock_replication action_sweep vote_replication
python - <<'PY'
from scripts import delay_scores, lift_scores, multiples, offgrid_scores
for module in offgrid_scores, multiples, lift_scores, delay_scores:
    module.analyze()
PY
python -m scripts.sweep_figures
python -m scripts.gpu_usage
python -m scripts.gpu_revisions --check
python -m scripts.sweep_audit
