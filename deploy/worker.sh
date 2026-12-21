#!/bin/bash
set -eu
umask 077
export PATH=/usr/local/bin:/usr/bin:/bin
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 SLURM_EXPORT_ENV=ALL
python=$1
work=$2
image=$3
model=$4
if [[ -n "$image" ]]; then
    exec srun --ntasks=1 --container-image="$image" \
        --container-mounts="$work:$work,$model:$model:ro" \
        --container-workdir="$work" --no-container-mount-home \
        "$python" "$work/worker.py" "$work"
fi
exec "$python" "$work/worker.py" "$work"
