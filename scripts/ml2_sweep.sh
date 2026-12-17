#!/usr/bin/env bash
# One bounded study. Launch in an allocated shell on ml2 from the repository root.
set -euo pipefail
umask 077
cfg=${1:?JSON configuration}
out=${2:?study output root}
minutes=${3:?worker minutes}
module=${4:-harness}
[[ $minutes =~ ^[1-9][0-9]*$ && $minutes -le 180 && -f $cfg ]]
case $module in
    harness|research.evaluate|volume|exposure|cadence|displacements|exchange|interference|feature|curved|interactions|signed|surfaces|plants|transients|scheduling|responses|retrofits|settling|spans|probes|switchpaths|workload|capacitance|latching|rings|stiction|cohorts|regrid|shares|flux|twins|joint|ranking|early|budgets|commission|dwell|chains|differentials|curricula|blends|voltages|contexts|observables) ;;
    *) exit 2 ;;
esac
[[ $(hostname -s) == fowler-lpw-ml-2 ]] || { echo 'Expected the authorized ml2 host' >&2; exit 2; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cards=(0 1 2 3)
for gpu in "${cards[@]}"; do
    label=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
    [[ $label == *"RTX PRO 6000 Blackwell"* ]] || { echo "Unexpected GPU $gpu $label" >&2; exit 2; }
    busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
    [[ -z $busy ]] ||
        { echo "Card $gpu already in use" >&2; exit 2; }
done
python -m "$module" plan "$cfg"
mkdir -p -- "$(dirname "$out")"
logs=$(mktemp -d "$out.logs.XXXXXXXX")
echo "logs $logs"
date -u
pids=()
for gpu in "${cards[@]}"; do
    CUDA_VISIBLE_DEVICES="$gpu" timeout -s INT -k 45s "$((minutes+2))m" \
        python -u -m "$module" run "$cfg" --out "$out" --device cuda --shard "$gpu" \
        --shards 4 --minutes "$minutes" --resume > "$logs/worker-$gpu.log" 2>&1 &
    pids+=("$!")
done
failed=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then code=0; else code=$?; failed=1; fi
    printf 'worker %s status %s\n' "$i" "$code"
done
date -u
python -m "$module" report "$out" || failed=1
echo "complete status $failed"
exit "$failed"
