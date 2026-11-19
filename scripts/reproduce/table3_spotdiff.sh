#!/bin/bash
# Table 3 (and the CGD columns of appendix Tables 11-12): Spot the Difference on MIMIC-IT CGD.
# LLaVA-1.5-7B and Qwen3-VL-8B are trained and evaluated on CGD: CIDEr and ASR; with SPICE=1 also SPICE (needs Java).
# 2 models x 4 attacks x 3 methods = 24 training runs, executed one after another.
#
# Usage (from the repository root):
#   bash scripts/reproduce/table3_spotdiff.sh
#   MODELS="qwen" ATTACKS="badnets" bash scripts/reproduce/table3_spotdiff.sh   # a subset
# Then print the tables:
#   uv run python scripts/reproduce/collect_results.py --results_dir saves/paper
set -euo pipefail
cd "$(dirname "$0")/../.."

MODELS="${MODELS:-llava qwen}"
ATTACKS="${ATTACKS:-badnets blend dualkey vl-trojan}"
METHODS="${METHODS:-sft byorn-f byorn}"

for MODEL in $MODELS; do
    for ATTACK in $ATTACKS; do
        for METHOD in $METHODS; do
            TASK=spotdiff MODEL="$MODEL" ATTACK="$ATTACK" METHOD="$METHOD" bash scripts/reproduce/run_one.sh "$@"
        done
    done
done
