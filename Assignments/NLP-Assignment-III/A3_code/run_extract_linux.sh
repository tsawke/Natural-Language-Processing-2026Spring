#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

mkdir -p a3_outputs/logs data

python -u extract_wikizh.py \
  --zip_path wiki_zh_2019.zip \
  --output_dir data/wiki_zh_extracted \
  --summary_output a3_outputs/extraction_summary.json
