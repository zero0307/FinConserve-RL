#!/usr/bin/env bash
# Portable entry point for a fresh run under the final training configuration.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: bash scripts/train.sh RUN ARM" >&2
    exit 2
fi
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
run="$(realpath -e "$1")"
arm="$2"
attempt="${ATTEMPT:-a1}"
[[ "$attempt" =~ ^a[1-9][0-9]*$ ]] || { echo 'Use a1, a2, ... for ATTEMPT' >&2; exit 2; }
nodes=1
case "$arm" in
    b2a|b2b|b2-single)
        size=7
        if [[ -e "$run/checkpoints/$arm/final" ]]; then
            echo "SFT adapter exists. Use a fresh run directory." >&2
            exit 1
        fi ;;
    a1-7b|a2-7b|b3-7b|m2-7b) size=7 ;;
    m2-3b) size=3 ;;
    a2-14b|m2-14b)
        size=14
        nodes=2
        : "${MASTER_ADDR:?Set the address of the head node}"
        export NODE_RANK="${NODE_RANK:-${RANK:?Set NODE_RANK to 0 or 1}}"
        [[ "$NODE_RANK" == 0 || "$NODE_RANK" == 1 ]] || exit 2 ;;
    *) echo "Unknown or incomplete arm: $arm" >&2; exit 2 ;;
esac
export VERL_SOURCE="$run/preflight/verl-upstream"
if [[ "$arm" != b2* ]]; then
    [[ "$(git -C "$VERL_SOURCE" rev-parse HEAD)" == "$(cat "$root/records/verl.commit")" ]] || {
        echo "Check the pinned verl checkout" >&2
        exit 1
    }
fi
export VERL_REMOVE_PADDING=False VERL_ATTN_IMPLEMENTATION=sdpa
export VERL_SAVE_FREQ=10 VERL_TOTAL_EPOCHS=350 VERL_MAX_NUM_GEN_BATCHES=0
export PYTHONUNBUFFERED=1 RAY_DEDUP_LOGS=0
export FINCONSERVE_LOG_DIR="$run/logs/$arm-$attempt"
export FINCONSERVE_RAY_DONE="$run/checkpoints/$arm/ray.finished-$attempt"
exec bash "$root/scripts/cloud_arm.sh" "$run" "$arm" "$size" "$nodes" fit
