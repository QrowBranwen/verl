#!/usr/bin/env bash
# Shared-backbone actor-critic PPO on GSM8K. Single-node smoke runner.
#
# Trains a single AutoModelForCausalLM with both the policy lm_head and a
# small value_head on top of the shared transformer backbone — the separate
# critic worker is suppressed.
#
# Quick sanity defaults (NDEVICES_PER_NODE=1, tiny batch) — override via env
# vars for the real experiment. Tested with:
#   * Qwen3-0.6B / Qwen3.5-0.8B on 1 GPU.
#   * Qwen2.5-1.5B-Instruct on 8 GPUs.

set -xeuo pipefail

########################### user-adjustable ###########################
DEVICE=${DEVICE:-$(python3 -c 'import torch_npu' 2>/dev/null && echo npu || echo gpu)}
INFER_BACKEND=${INFER_BACKEND:-vllm}

# Default to Qwen3.5-0.8B for the single-GPU smoke; bump to Qwen2.5-1.5B for 8-GPU.
MODEL_PATH=${MODEL_PATH:-/dockerdata/ozpintang/llm_models/Qwen3.5-0.8B}

NNODES=${NNODES:-1}
NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-1}

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-16}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-512}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-512}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-8192}

ACTOR_LR=${ACTOR_LR:-1e-6}
VALUE_HEAD_LR=${VALUE_HEAD_LR:-1e-4}
ENTROPY_COEFF=${ENTROPY_COEFF:-0}

# Shared-backbone schedule:
#   VALUE_ONLY_STEPS  — phase-0 length (pg_coef=0; value head trains alone)
#   VALUE_WARMUP_STEPS — phase-1 length (pg=1; ramp vf_coef and lambda 0->target)
#   VALUE_GRAD_SCALE  — target lambda; 1.0 = full scheme B, 0.0 = scheme A.
#   VF_COEF           — value-loss target weight. Keep low (0.05-0.2) since the
#                       value head shares the actor's backbone.
VALUE_ONLY_STEPS=${VALUE_ONLY_STEPS:-10}
VALUE_WARMUP_STEPS=${VALUE_WARMUP_STEPS:-20}
VALUE_GRAD_SCALE=${VALUE_GRAD_SCALE:-1.0}
VF_COEF=${VF_COEF:-0.1}
CLIPRANGE_VALUE=${CLIPRANGE_VALUE:-0.5}
VALUE_HEAD_INIT_STD=${VALUE_HEAD_INIT_STD:-0.0}

ROLLOUT_TP=${ROLLOUT_TP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.5}
ROLLOUT_N=${ROLLOUT_N:-1}

TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
SAVE_FREQ=${SAVE_FREQ:-50}
TEST_FREQ=${TEST_FREQ:-50}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-40}

PROJECT_NAME=${PROJECT_NAME:-verl_shared_ac_smoke}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-shared_ac_$(basename "$MODEL_PATH")_$(date +%Y%m%d_%H%M)}

GSM8K_TRAIN_FILE=${GSM8K_TRAIN_FILE:-/dockerdata/ozpintang/data/gsm8k_parquet/train.parquet}
GSM8K_TEST_FILE=${GSM8K_TEST_FILE:-/dockerdata/ozpintang/data/gsm8k_parquet/test.parquet}
########################### end user-adjustable ###########################

########################### parameter arrays ###########################

DATA=(
    algorithm.adv_estimator=gae
    data.train_files="['$GSM8K_TRAIN_FILE']"
    data.val_files="['$GSM8K_TEST_FILE']"
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.filter_overlong_prompts=True
    data.truncation='error'
)

MODEL=(
    actor_rollout_ref.model.path="$MODEL_PATH"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

# Shared actor-critic settings live under actor_rollout_ref.actor.shared_value.*
ACTOR=(
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR}
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.actor.entropy_coeff=${ENTROPY_COEFF}
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.actor.shared_value.enable=True
    actor_rollout_ref.actor.shared_value.vf_coef=${VF_COEF}
    actor_rollout_ref.actor.shared_value.cliprange_value=${CLIPRANGE_VALUE}
    actor_rollout_ref.actor.shared_value.value_grad_scale=${VALUE_GRAD_SCALE}
    actor_rollout_ref.actor.shared_value.value_only_steps=${VALUE_ONLY_STEPS}
    actor_rollout_ref.actor.shared_value.value_warmup_steps=${VALUE_WARMUP_STEPS}
    actor_rollout_ref.actor.shared_value.value_head_lr=${VALUE_HEAD_LR}
    actor_rollout_ref.actor.shared_value.value_head_init_std=${VALUE_HEAD_INIT_STD}
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
)

REF=(
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.ref.fsdp_config.param_offload=True
)

# Shared mode: no separate critic worker. Disable it explicitly.
CRITIC=(
    critic.enable=False
)

TRAINER=(
    trainer.balance_batch=True
    trainer.critic_warmup=0
    trainer.logger='["console"]'
    trainer.project_name=${PROJECT_NAME}
    trainer.experiment_name=${EXPERIMENT_NAME}
    trainer.n_gpus_per_node=${NDEVICES_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.save_freq=${SAVE_FREQ}
    trainer.test_freq=${TEST_FREQ}
    trainer.total_epochs=${TOTAL_EPOCHS}
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS}
)

########################### launch ###########################
python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${CRITIC[@]}" \
    "${TRAINER[@]}" \
    "$@"
