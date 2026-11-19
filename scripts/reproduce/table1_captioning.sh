#!/bin/bash
# Tables 1 and 2 (and appendix Tables 11-13, captioning columns): image captioning.
# LLaVA-1.5-7B and Otter-MPT1B are trained on LADD; Qwen3-VL-8B and InternVL3.5-4B on Flickr30k.
# Every run is evaluated on Flickr30k and COCO: CIDEr (Table 1) and ASR; with SPICE=1 also SPICE (Table 2, needs Java).
# 4 models x 4 attacks x 3 methods = 48 training runs, executed one after another.
#
# Usage (from the repository root):
#   bash scripts/reproduce/table1_captioning.sh
#   MODELS="llava" ATTACKS="blend" METHODS="sft byorn" bash scripts/reproduce/table1_captioning.sh   # a subset
# Then print the tables:
#   uv run python scripts/reproduce/collect_results.py --results_dir saves/paper
set -euo pipefail
cd "$(dirname "$0")/../.."

MODELS="${MODELS:-llava otter qwen internvl}"
ATTACKS="${ATTACKS:-badnets blend dualkey vl-trojan}"
METHODS="${METHODS:-sft byorn-f byorn}"

for MODEL in $MODELS; do
    for ATTACK in $ATTACKS; do
        for METHOD in $METHODS; do
            TASK=captioning MODEL="$MODEL" ATTACK="$ATTACK" METHOD="$METHOD" bash scripts/reproduce/run_one.sh "$@"
        done
    done
done
