#!/bin/bash
# Table 4 (and appendix Table 14): VQA on ScienceQA with Qwen3-VL-8B and LLaVA-1.5-7B. Metrics: accuracy (ACC) and ASR.
# 2 models x 4 attacks x 3 methods = 24 training runs, executed one after another.
#
# Usage (from the repository root):
#   bash scripts/reproduce/table4_scienceqa.sh
#   MODELS="qwen" METHODS="byorn" bash scripts/reproduce/table4_scienceqa.sh   # a subset
# Then print the tables:
#   uv run python scripts/reproduce/collect_results.py --results_dir saves/paper
set -euo pipefail
cd "$(dirname "$0")/../.."

MODELS="${MODELS:-qwen llava}"
ATTACKS="${ATTACKS:-badnets blend dualkey vl-trojan}"
METHODS="${METHODS:-sft byorn-f byorn}"

for MODEL in $MODELS; do
    for ATTACK in $ATTACKS; do
        for METHOD in $METHODS; do
            TASK=scienceqa MODEL="$MODEL" ATTACK="$ATTACK" METHOD="$METHOD" bash scripts/reproduce/run_one.sh "$@"
        done
    done
done
