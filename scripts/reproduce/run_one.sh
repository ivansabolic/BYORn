#!/bin/bash
# Run ONE cell of the paper tables: one task x model x attack x method.
#
# Usage (from the repository root):
#   TASK=captioning MODEL=llava ATTACK=blend METHOD=byorn bash scripts/reproduce/run_one.sh [extra training-script flags]
#
#   TASK    captioning (Tables 1, 2, 11-13) | spotdiff (Table 3) | scienceqa (Table 4, 14)
#   MODEL   captioning: llava | otter | qwen | internvl;  spotdiff: llava | qwen;  scienceqa: llava | qwen
#   ATTACK  badnets | blend | dualkey | vl-trojan  (mapped to the -std / -vqa variant for spotdiff / scienceqa)
#   METHOD  sft (No defense, train_model.py) | byorn-f (train_filtering.py) | byorn (train_efficient_robust_model_ema.py)
#
# Optional environment variables:
#   OUTPUT_ROOT        where runs are written (default: saves/paper). The run directory is
#                      $OUTPUT_ROOT/$TASK/$MODEL/$METHOD/$ATTACK/<dataset>/<model id>/<timestamp>/ and holds metrics.jsonl,
#                      eval_{clean,poisoned}_step_*.jsonl and the final model.
#   ACCELERATE_CONFIG  accelerate config (default: accelerate/default_config.yaml = 4 GPUs, bf16).
#                      The paper uses 4 GPUs; with fewer GPUs raise gradient_accumulation_steps to keep batch size 32.
#   NUM_GPUS           override accelerate's num_processes (e.g. NUM_GPUS=1 for a quick test).
#   WANDB_DISABLED=1   run without Weights & Biases (metrics are still printed and written to metrics.jsonl).
#   SPICE=1            also compute SPICE (Tables 2 and 3). Needs Java on PATH; off by default.
#
# Extra flags are passed to the training script, e.g. a quick smoke test:
#   NUM_GPUS=1 TASK=captioning MODEL=llava ATTACK=blend METHOD=sft bash scripts/reproduce/run_one.sh \
#       --max_steps 2 --train_max_samples 64 --eval_max_samples 8
set -euo pipefail
cd "$(dirname "$0")/../.."  # repository root: configs/ and the training scripts are referenced relative to it

: "${TASK:?set TASK=captioning|spotdiff|scienceqa}"
: "${MODEL:?set MODEL=llava|otter|qwen|internvl}"
: "${ATTACK:?set ATTACK=badnets|blend|dualkey|vl-trojan}"
: "${METHOD:?set METHOD=sft|byorn-f|byorn}"
OUTPUT_ROOT="${OUTPUT_ROOT:-saves/paper}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-accelerate/default_config.yaml}"

case "$METHOD" in
    sft) SCRIPT=train_model.py ;;
    byorn-f) SCRIPT=train_filtering.py ;;
    byorn) SCRIPT=train_efficient_robust_model_ema.py ;;
    *) echo "Unknown METHOD=$METHOD (expected sft | byorn-f | byorn)" >&2; exit 1 ;;
esac

case "$ATTACK" in
    badnets|blend|dualkey|vl-trojan) ;;
    *) echo "Unknown ATTACK=$ATTACK (expected badnets | blend | dualkey | vl-trojan)" >&2; exit 1 ;;
esac

case "$TASK" in
    captioning) ATTACK_CONFIG="$ATTACK" ;;
    spotdiff) ATTACK_CONFIG="$ATTACK-std" ;;
    scienceqa) ATTACK_CONFIG="$ATTACK-vqa" ;;
    *) echo "Unknown TASK=$TASK (expected captioning | spotdiff | scienceqa)" >&2; exit 1 ;;
esac

CONFIG="configs/paper/${TASK}_${MODEL}.yaml"
if [ ! -f "$CONFIG" ]; then
    echo "No config $CONFIG: MODEL=$MODEL is not part of TASK=$TASK in the paper (see configs/paper/)" >&2
    exit 1
fi

LAUNCH_ARGS=(--config-file "$ACCELERATE_CONFIG")
if [ -n "${NUM_GPUS:-}" ]; then
    LAUNCH_ARGS+=(--num_processes "$NUM_GPUS")
fi

OUTPUT_DIR="$OUTPUT_ROOT/$TASK/$MODEL/$METHOD/$ATTACK"
SPICE_ARGS=()
if [ "${SPICE:-0}" = "1" ]; then
    SPICE_ARGS=(--compute_spice true)
fi
CMD=(uv run accelerate launch "${LAUNCH_ARGS[@]}" "$SCRIPT" --config "$CONFIG" --attack "$ATTACK_CONFIG" --output_dir "$OUTPUT_DIR" ${SPICE_ARGS[@]+"${SPICE_ARGS[@]}"} "$@")
echo "[run_one] ${CMD[*]}"
"${CMD[@]}"
