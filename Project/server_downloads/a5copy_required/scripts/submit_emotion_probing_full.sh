#!/usr/bin/env bash
# Submit full-data emotion probing for qwen2.5 + OLMo-1B-hf (SLURM array 0-1).
# Usage (on cluster, from repo root):
#   bash scripts/submit_emotion_probing_full.sh
#   bash scripts/submit_emotion_probing_full.sh --dry-run

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

for sub in qwen2.5 OLMo-1B-hf; do
  if [[ ! -d "model/${sub}" ]]; then
    echo "ERROR: missing model/${sub}/ — copy weights into repo/model/ first."
    exit 1
  fi
done

mkdir -p logs/slurm

CMD=(sbatch scripts/slurm/emotion_probing_full.slurm)
echo "Submitting: ${CMD[*]}"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  exit 0
fi

"${CMD[@]}"
