#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

: "${MODEL_CHECKPOINT:?Set MODEL_CHECKPOINT to the local Qwen3.5-4B Hugging Face checkpoint}"
: "${ALFWORLD_DATA:?Set ALFWORLD_DATA to the ALFWorld data directory}"
: "${TEMPO_RUN_DIR:?Set TEMPO_RUN_DIR to a directory for this run}"
: "${RAY_ADDRESS:?Set RAY_ADDRESS to the Ray cluster dedicated to this run}"

export MODEL_CHECKPOINT="$(realpath "$MODEL_CHECKPOINT")"
export ALFWORLD_DATA="$(realpath "$ALFWORLD_DATA")"
mkdir -p "$TEMPO_RUN_DIR"
TEMPO_RUN_DIR="$(realpath "$TEMPO_RUN_DIR")"
export TEMPO_WARMUP_UPDATES="${TEMPO_WARMUP_UPDATES:-4}"
export TEMPO_WARMUP_GAMES="${TEMPO_WARMUP_GAMES:-4}"
export TEMPO_MACRO_ROUNDS="${TEMPO_MACRO_ROUNDS:-10}"
export TEMPO_MAX_STEPS="${TEMPO_MAX_STEPS:-40}"
export ALFWORLD_HISTORY_LENGTH="${ALFWORLD_HISTORY_LENGTH:-2}"
export TEMPO_ALGORITHM="${TEMPO_ALGORITHM:-tempo}"
export TEMPO_ACTOR_PROTOCOL="${TEMPO_ACTOR_PROTOCOL:-}"
export TEMPO_PREFIX_WEIGHT_CAP="${TEMPO_PREFIX_WEIGHT_CAP:-5}"
export TEMPO_STATE_CAPACITY="${TEMPO_STATE_CAPACITY:-256}"
export TEMPO_ENDPOINT_SAMPLES="${TEMPO_ENDPOINT_SAMPLES:-1}"
export TEMPO_CRITIC_TOKENS="${TEMPO_CRITIC_TOKENS:-512}"

python - "$TEMPO_RUN_DIR/tempo_config.json" <<'PYCONFIG'
import json
import os
import sys
from pathlib import Path

fields = {
    "warmup_updates": "TEMPO_WARMUP_UPDATES",
    "warmup_games": "TEMPO_WARMUP_GAMES",
    "macro_rounds": "TEMPO_MACRO_ROUNDS",
    "max_steps": "TEMPO_MAX_STEPS",
    "actor_history_length": "ALFWORLD_HISTORY_LENGTH",
    "capacity": "TEMPO_STATE_CAPACITY",
    "endpoint_samples": "TEMPO_ENDPOINT_SAMPLES",
    "critic_tokens": "TEMPO_CRITIC_TOKENS",
}
config = {
    "data": os.environ["ALFWORLD_DATA"],
    "algorithm": os.environ["TEMPO_ALGORITHM"],
    "critic_reward": "squared",
    "prefix_weight_cap": float(os.environ["TEMPO_PREFIX_WEIGHT_CAP"]),
    **{key: int(os.environ[var]) for key, var in fields.items()},
}
path = Path(sys.argv[1])
if path.exists():
    payload = json.loads(path.read_text())
    existing = payload.get("tempo_config", payload)
    existing.setdefault("actor_protocol", "relax")
    default_protocol = existing["actor_protocol"]
else:
    existing = None
    default_protocol = "datawhale"
config["actor_protocol"] = os.environ["TEMPO_ACTOR_PROTOCOL"] or default_protocol
if config["actor_protocol"] not in {"datawhale", "relax"}:
    raise SystemExit("TEMPO_ACTOR_PROTOCOL must be datawhale or relax")
if existing is not None and existing != config:
    raise SystemExit(f"Existing TEMPO run uses a different config at {path}; use a new TEMPO_RUN_DIR to change protocols")
path.write_text(json.dumps({"tempo_config": config}, indent=2) + "\n")
PYCONFIG

ALFWORLD_RECIPE=examples/on_policy_distillation/agentic_opd/alfworld
CATALOG="$TEMPO_RUN_DIR/catalog"
TRAIN_DATA="${ALFWORLD_TRAIN_DATA:-$CATALOG/train.parquet}"
EVAL_DATA="${ALFWORLD_EVAL_DATA:-$CATALOG/test.parquet}"
for manifest in "${ALFWORLD_TRAIN_DATA:-}" "${ALFWORLD_EVAL_DATA:-}"; do
  if [[ -n "$manifest" && ! -r "$manifest" ]]; then
    printf 'Missing ALFWorld manifest: %s\n' "$manifest" >&2
    exit 1
  fi
done
if [[ ! -r "$TRAIN_DATA" || ! -r "$EVAL_DATA" ]]; then
  python "$ALFWORLD_RECIPE/prepare_data.py" --output-dir "$CATALOG" \
    --eval-dataset eval_out_of_distribution --train-size 2048 --eval-size -1
fi

source scripts/models/qwen35-4B.sh
GPU_COUNT="${TEMPO_GPU_COUNT:-2}"
TP_SIZE="${TEMPO_TP_SIZE:-2}"
BATCH_GROUPS="$((2 * ${TEMPO_STATES_PER_BATCH:-4}))"
GROUP_SIZE="${TEMPO_GROUP_SIZE:-4}"
CONTEXT_LENGTH="${TEMPO_CONTEXT_LENGTH:-32768}"
ACTOR_TOKENS="${TEMPO_ACTOR_TOKENS:-2048}"
TOTAL_UPDATES="$((TEMPO_WARMUP_UPDATES + ${TEMPO_TD_UPDATES:-4}))"
GRPO_ARGS=(--advantage-estimator grpo)
if [[ "$TEMPO_ALGORITHM" != grpo ]]; then
  GRPO_ARGS+=(--disable-grpo-std-normalization)
fi
if [[ "$TEMPO_ALGORITHM" == tempo_is ]]; then
  GRPO_ARGS+=(--custom-reward-post-process-path examples.tempo.rollout.apply_prefix_importance_weights)
fi

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

python -m relax.entrypoints.train \
  --resource "{\"actor\": [1, $GPU_COUNT], \"rollout\": [1, $GPU_COUNT]}" \
  --colocate --max-staleness 0 --num-data-storage-units 1 \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$MODEL_CHECKPOINT" --ref-load "$MODEL_CHECKPOINT" \
  --megatron-to-hf-mode bridge \
  --custom-config-path "$TEMPO_RUN_DIR/tempo_config.json" \
  --load "$TEMPO_RUN_DIR/checkpoints" --save "$TEMPO_RUN_DIR/checkpoints" \
  --save-interval "${TEMPO_SAVE_INTERVAL:-4}" --max-actor-ckpt-to-keep 2 \
  --rollout-function-path examples.tempo.rollout.generate_rollout \
  --eval-function-path relax.engine.rollout.sglang_rollout.generate_rollout \
  --custom-generate-function-path examples.tempo.rollout.generate_eval_episode \
  --prompt-data "$(realpath "$TRAIN_DATA")" --metadata-key extra_info --input-key prompt --label-key label \
  --eval-prompt-data alfworld_unseen "$(realpath "$EVAL_DATA")" --eval-interval "${TEMPO_EVAL_INTERVAL:-4}" \
  --n-samples-per-eval-prompt 1 --eval-temperature 0.4 --eval-top-p 1.0 \
  --eval-max-response-len "${TEMPO_EVAL_ACTOR_TOKENS:-$ACTOR_TOKENS}" \
  --rollout-shuffle --num-rollout "$TOTAL_UPDATES" \
  --rollout-batch-size "$BATCH_GROUPS" --n-samples-per-prompt "$GROUP_SIZE" \
  --global-batch-size "$((BATCH_GROUPS * GROUP_SIZE))" \
  --rollout-temperature 1 --rollout-top-p 1 --rollout-seed "${TEMPO_SEED:-42}" \
  --rollout-max-context-len "$CONTEXT_LENGTH" --rollout-max-response-len "$ACTOR_TOKENS" \
  --save-debug-rollout-data "$TEMPO_RUN_DIR/rollouts/{rollout_id}.pt" \
  --rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.65 \
  --sglang-context-length "$((CONTEXT_LENGTH + 64))" \
  --tensor-model-parallel-size "$TP_SIZE" --sequence-parallel --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 \
  --use-dynamic-batch-size --max-tokens-per-gpu "$CONTEXT_LENGTH" \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --no-rope-fusion --attention-backend flash --attention-dropout 0 --hidden-dropout 0 \
  "${GRPO_ARGS[@]}" --use-rollout-logprobs \
  --eps-clip 1 --eps-clip-high inf --calculate-per-token-loss \
  --kl-coef 0 --entropy-coef 0 \
  --optimizer adam --lr 1e-6 --lr-decay-style constant \
  --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0 --clip-grad 1 \
  --use-clearml --use-metrics-service \
  --tb-project-name tempo-alfworld-exp --tb-experiment-name "$(basename "$TEMPO_RUN_DIR")" \
  "$@"
