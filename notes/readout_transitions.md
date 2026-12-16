# Fitting a shared map or a shared velocity

15 December 2026. Reuse the training and evaluation banks of the [24-draw replication](readout_replication.md). This is an auxiliary study on the same draws, planned after the two transition pilots and before examining the replication contrasts. The ten tasks, reading functions, qualification, Switch endpoint and seven panels stay the same. Compare all 13 estimates from [pointwise maps and fields](readout_maps.md) and [shared maps](readout_shared.md), unchanged. The pilot suggests that a common spatial representation helps and that a single time weight can still fail even when ID is good. In both pilots the motions fit a two-mode dictionary exactly.

For each panel compare Shared to the other 12 estimates, and Field to Map, First and Field4. These last three test fitting velocity directly against local inversion, the smaller velocity dictionary and a wider deployment bandwidth. Keep all 24 draws, with p set to one if any contributing fit fails the ID gate. Use one family of 210 two-sided paired sign tests on Switch RMSE and Switch minus ID, with the Holm, interval and effect rules in the replication protocol. Diagnostics and remaining splits are descriptive. The table concerns algorithms that use many float64 operations and calibrate on the whole training sample. No architecture comparison or cross-study hypothesis test is included.

Use the stored projections and verify their hashes before fitting. Verify the Blind pair and exact non-timing replay. Run the following code for worker numbers 0 and 1 with replay false, then true. Each worker uses one low-priority CPU thread for at most 30 minutes total. Allow 4 GiB private. No GPU.

    from scripts.readout_replication import SEEDS
    from scripts.readout_shared import run, PILOT, maps
    for seed in SEEDS[worker::2]:
        run(seed, replay, maps.METHODS + PILOT, "readout_transitions")
