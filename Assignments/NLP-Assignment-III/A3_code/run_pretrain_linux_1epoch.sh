#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

BATCH_SIZE="${BATCH_SIZE:-2}"
NUM_WORKERS="${NUM_WORKERS:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-a3_outputs/pretrain_server_1epoch_bs${BATCH_SIZE}}"

mkdir -p "$(dirname "$OUTPUT_DIR")" a3_outputs/logs

python -u run_pretrain.py \
  --data_file data/wiki_zh_extracted \
  --tokenizer a3_outputs/wikizh_tokenizer_bytelevel_52000.json \
  --vocab_size 52000 \
  --output_dir "$OUTPUT_DIR" \
  --batch_size "$BATCH_SIZE" \
  --n_epochs 1 \
  --full_epochs_only \
  --train_ratio 0.9 \
  --lr 1e-4 \
  --eval_freq 500 \
  --eval_iter 5 \
  --save_ckpt_freq 5000 \
  --target_tokens 100000000 \
  --num_workers "$NUM_WORKERS" \
  --log_interval 50
