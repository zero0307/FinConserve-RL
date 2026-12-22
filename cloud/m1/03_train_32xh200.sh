#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
source ./storage.env

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
REWARD_MODE="${REWARD_MODE:-finconserve_full}"
EXP_NAME="${EXP_NAME:-m2_finconserve_7b}"
N_GPUS="${N_GPUS:-8}"
N_NODES="${N_NODES:-1}"
DATA_DIR="${DATA_DIR:-data/verl_etr}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints}/${EXP_NAME}"
PYTHON="${PYTHON:-python3}"
export FINCONSERVE_REWARD_MODE="${REWARD_MODE}"
# Ray workers on the remote node receive the same arm identifier.
runtime_env="+ray_kwargs.ray_init.runtime_env.env_vars.FINCONSERVE_REWARD_MODE=${REWARD_MODE}"

case "$REWARD_MODE" in
    free_cot_outcome) DATA_STYLE=free_cot ;;
    finconserve_full|ablation_no_gate|ablation_no_vec|ablation_no_kappa) DATA_STYLE=ledger_pot ;;
    *) echo "Unknown reward mode: $REWARD_MODE" >&2; exit 2 ;;
esac

# Only enable the optional settings when the selected trainer implements them.
TRAINER="${VERL_TRAINER_MODULE:-verl.trainer.main_ppo}"
runtime=()
if [ -n "${FINCONSERVE_RESUME_CHECKPOINT:-}" ]; then
    runtime+=(trainer.resume_mode=resume_path "trainer.resume_from_path=${FINCONSERVE_RESUME_CHECKPOINT}")
fi
if [ -n "${VERL_ATTN_IMPLEMENTATION:-}" ]; then
    runtime+=("+actor_rollout_ref.model.override_config.attn_implementation=${VERL_ATTN_IMPLEMENTATION}")
fi
if [ "${VERL_LENGTH_NORM:-0}" = 1 ]; then
    runtime+=(actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm)
fi
if [ "${VERL_FILTER_GROUPS:-0}" = 1 ]; then
    runtime+=("hydra.searchpath=[file://${VERL_SOURCE:?}/verl/trainer/config]")
    runtime+=(algorithm.filter_groups.enable=True algorithm.filter_groups.metric=seq_reward
              "algorithm.filter_groups.max_num_gen_batches=${VERL_MAX_NUM_GEN_BATCHES:-10}" data.gen_batch_size=128)
fi
if [ -n "${VERL_TOTAL_EPOCHS:-}" ]; then runtime+=("trainer.total_epochs=${VERL_TOTAL_EPOCHS}"); fi
if [ -n "${RAY_ADDRESS:-}" ]; then
    runtime+=("+ray_kwargs.ray_init.address=${RAY_ADDRESS}")
fi

"$PYTHON" -m "$TRAINER" \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=False \
    data.train_files="${DATA_DIR}/${DATA_STYLE}_train.parquet" \
    data.val_files="${DATA_DIR}/${DATA_STYLE}_val.parquet" \
    data.train_batch_size=128 \
    data.filter_overlong_prompts=True \
    data.max_prompt_length=1536 \
    data.max_response_length=1024 \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding="${VERL_REMOVE_PADDING:-True}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=12288 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.65 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    custom_reward_function.path="$(pwd)/src/ledger_reward.py" \
    custom_reward_function.name=compute_score \
    trainer.critic_warmup=0 \
    'trainer.logger=[console]' \
    trainer.project_name=FinConserve-RL \
    trainer.experiment_name="${EXP_NAME}" \
    trainer.default_local_dir="${CHECKPOINT_DIR}" \
    trainer.n_gpus_per_node="${N_GPUS}" \
    trainer.nnodes="${N_NODES}" \
    "trainer.save_freq=${VERL_SAVE_FREQ:-50}" \
    trainer.test_freq=25 \
    trainer.total_training_steps=350 \
    "$runtime_env" "${runtime[@]}" "$@"
