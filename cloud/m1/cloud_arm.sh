#!/usr/bin/env bash
set -euo pipefail
RUN_DIR="$1"
ARM="$2"
SIZE="$3"
export N_NODES="${4:-1}"
ACTION="${5:-all}"
export N_GPUS=8
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export TMPDIR="${FINCONSERVE_LOCAL_TMP:-/tmp}/finconserve-${ARM}"
LOG_DIR="${FINCONSERVE_LOG_DIR:-$RUN_DIR/logs}"
mkdir -p "$TMPDIR" "$LOG_DIR" "$RUN_DIR/checkpoints" "$RUN_DIR/eval"
cd "$(dirname "$(dirname "$(realpath "$0")")")"
source storage.env
rank="${NODE_RANK:-${RANK:-0}}"
set -o noclobber
exec >"$LOG_DIR/${ARM}-${ACTION}-node${rank}.log" 2>&1
set +o noclobber
nvidia-smi -L
nvidia-smi --query-gpu=name --format=csv,noheader | awk 'BEGIN { n=0 } /H200/ { n++ } END { exit n != 8 }'

export HF_HUB_OFFLINE=1
export NCCL_SOCKET_IFNAME='=lo' GLOO_SOCKET_IFNAME=lo
if [ -x "$RUN_DIR/preflight/runtime/bin/python" ] && [ -f "$RUN_DIR/preflight/runtime-ready" ]; then
    export PATH="$RUN_DIR/preflight/runtime/bin:$PATH"
    export VERL_REMOVE_PADDING=False VERL_ATTN_IMPLEMENTATION=sdpa
fi
export PYTHONPATH="$PWD:${VERL_SOURCE:?}:$RUN_DIR/preflight/verl-runtime:${PYTHONPATH:-}"
export CHECKPOINT_DIR="$RUN_DIR/checkpoints"
export DATA_DIR="$RUN_DIR/phase1/verl_etr"
export EXP_NAME="$ARM"
export MODEL_PATH="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["path"])' "$RUN_DIR/preflight/qwen-${SIZE}b.json")"
export VERL_LENGTH_NORM=1 VERL_FILTER_GROUPS=1 VERL_TRAINER_MODULE=recipe.dapo.main_dapo
TP=2
if [ "$SIZE" -eq 32 ]; then TP=4; fi

transfer_eval() {
    local model="$1" adapter="${2:-}"
    local args=()
    local dataset="${RUN_DIR}/../../data/external/Fin-RATE/284b1b4f6cd1e58574f1f1d17c29b35c6aa72cce"
    if [ -n "$adapter" ]; then args+=(--adapter "$adapter"); fi
    if [ -s "$dataset/company_tickers.json" ]; then args+=(--sec-tickers "$dataset/company_tickers.json"); fi
    python3 -m src.eval_external_finrate --model-path "$model" --dataset-dir "$dataset" \
        --tp-size "$TP" --out-json "$RUN_DIR/eval/finrate-$ARM.json" "${args[@]}"
    args=()
    if [ -n "$adapter" ]; then args+=(--adapter "$adapter"); fi
    local tatqa="${RUN_DIR}/../../data/external/TAT-QA/870accc41953dcde885aabeb963d94aabdc0fbc3/tatqa_dataset_test_gold.json"
    python3 -m src.eval_external_tatqa --model "$model" --input "$tatqa" --tp "$TP" \
        --output "$RUN_DIR/eval/tatqa-$ARM.json" "${args[@]}"
}
main_eval() {
    local output="$1" style="$2" model="$3" lora="${4:-}"
    shift 4
    local test="$DATA_DIR/ledger_pot_test.parquet"
    if [ "$style" = free_cot ]; then test="$DATA_DIR/free_cot_test.parquet"; fi
    local args=()
    if [ -n "$lora" ]; then args+=(--adapter "$lora"); fi
    python3 -m src.eval_main --model "$model" --style "$style" --tp "$TP" \
        --input "$test" --output "$RUN_DIR/eval/$output.json" "${args[@]}" "$@"
}

rl_fit() {
    if [ "$N_NODES" -gt 1 ]; then
        : "${MASTER_ADDR:?Instrument platform master address required}"
        : "${NODE_RANK:=${RANK:?Instrument platform node rank required}}"
        interface="$(python3 - "$MASTER_ADDR" <<'PYNET'
import fcntl
import socket
import struct
import sys
from pathlib import Path

with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    sock.connect((sys.argv[1], 6379))
    local = sock.getsockname()[0]
    for path in sorted(Path("/sys/class/net").iterdir()):
        try:
            address = socket.inet_ntoa(fcntl.ioctl(sock.fileno(), 0x8915,
                                                 struct.pack("256s", path.name.encode()))[20:24])
        except OSError:
            continue
        if address == local and path.name != "lo":
            print(path.name)
            break
    else:
        raise RuntimeError("No non-loopback interface routes to the Ray head")
PYNET
)"
        export NCCL_SOCKET_IFNAME="=$interface" GLOO_SOCKET_IFNAME="$interface"
        export RAY_ADDRESS="$MASTER_ADDR:6379"
        if [ "$NODE_RANK" -ne 0 ]; then
            ray start --address="$RAY_ADDRESS" --num-gpus=8 --block &
            worker_pid=$!
            trap 'kill "$worker_pid" 2>/dev/null || true' EXIT
            while [ ! -f "${FINCONSERVE_RAY_DONE:-$RUN_DIR/checkpoints/$ARM/ray.finished}" ]; do
                kill -0 "$worker_pid"
                sleep 10
            done
            return 0
        fi
        ray start --head --port=6379 --num-gpus=8 --include-dashboard=false
        python3 - "$RAY_ADDRESS" "$N_NODES" <<'PYRAY'
import ray
import sys
import time

ray.init(address=sys.argv[1])
for _ in range(180):
    nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU") == 8]
    if len(nodes) == int(sys.argv[2]):
        print("Training Ray GPU nodes:", [(n["NodeManagerAddress"], n["Resources"]["GPU"]) for n in nodes], flush=True)
        break
    time.sleep(5)
else:
    raise RuntimeError("Timed out waiting for all training GPU nodes")
ray.shutdown()
PYRAY
    fi
    export REWARD_MODE="$1"
    bash scripts/03_train_32xh200.sh
    if [ "$N_NODES" -gt 1 ]; then
        touch "${FINCONSERVE_RAY_DONE:-$RUN_DIR/checkpoints/$ARM/ray.finished}"
        ray stop
    fi
}
case "$ARM" in
    b1-32b)
        main_eval b1-32b-cot free_cot "$MODEL_PATH" ""
        main_eval b1-32b-ledger ledger "$MODEL_PATH" ""
        ;;
    base-7b)
        main_eval base-7b free_cot "$MODEL_PATH" ""
        transfer_eval "$MODEL_PATH"
        ;;
    b2a|b2b|b2-single)
        sft_args=()
        style=ledger
        case "$ARM" in
            b2b) sft_args+=(--magnitude-weighted) ;;
            b2-single) sft_args+=(--single-period); style=single ;;
        esac
        if [ "$ACTION" != eval ]; then
            python3 -m torch.distributed.run --standalone --nproc-per-node=8 -m src.train_sft_baseline \
                --model-name "$MODEL_PATH" --train-parquet "$DATA_DIR/ledger_pot_train.parquet" \
                --output-dir "$CHECKPOINT_DIR/$ARM" "${sft_args[@]}"
        fi
        if [ "$ACTION" = fit ]; then exit 0; fi
        main_eval "$ARM" "$style" "$MODEL_PATH" "$CHECKPOINT_DIR/$ARM/final"
        if [ "$ARM" = b2a ]; then transfer_eval "$MODEL_PATH" "$CHECKPOINT_DIR/$ARM/final"; fi
        ;;
    *)
        style=ledger
        scaling=(--ipac)
        case "$ARM" in
            m2-7b|m2-14b|m2-3b) mode=finconserve_full ;;
            m1-7b) mode=ablation_no_vec ;;
            a1-7b) mode=ablation_no_gate ;;
            a2-7b|a2-14b) mode=ablation_no_kappa; scaling=() ;;
            b3-7b) mode=free_cot_outcome; style=free_cot; scaling=() ;;
            *) echo "Unknown arm $ARM" >&2; exit 2 ;;
        esac
        step="$CHECKPOINT_DIR/$ARM/global_step_350/actor"
        if [ "$ACTION" != eval ]; then
            rl_fit "$mode"
            if [ "$rank" -ne 0 ]; then exit 0; fi
            python3 -m verl.model_merger merge --backend fsdp --local_dir "$step" --target_dir "$step/huggingface"
        fi
        if [ "$ACTION" = fit ]; then exit 0; fi
        main_eval "$ARM" "$style" "$step/huggingface" "" "${scaling[@]}"
        case "$ARM" in
            m2-7b|m2-14b|b3-7b) transfer_eval "$step/huggingface" ;;
        esac
        ;;
esac
