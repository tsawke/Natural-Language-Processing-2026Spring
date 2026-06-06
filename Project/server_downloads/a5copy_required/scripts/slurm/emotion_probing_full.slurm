#!/bin/bash
# Full enVent pipeline (no causal steps): in-domain filter + hidden states + emotion probing.
#
# Submit from repo root:
#   mkdir -p logs/slurm
#   sbatch scripts/slurm/emotion_probing_full.slurm
#
# Single model (override array):
#   sbatch --array=0 scripts/slurm/emotion_probing_full.slurm   # qwen2.5 only
#   sbatch --array=1 scripts/slurm/emotion_probing_full.slurm   # OLMo-1B-hf only
#
# Before first run on the cluster, copy the local model/ directory to the repo on the cluster, e.g.:
#   rsync -avP model/ user@cluster:/path/to/emo-llm/model/

#SBATCH --job-name=emo_probe_full
#SBATCH --array=0-1
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.err
#SBATCH --time=72:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
## Edit partition / account for your site:
#SBATCH --partition=gpu

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${REPO_ROOT}"

MODEL_DIRS=("model/qwen2.5" "model/OLMo-1B-hf")
MODEL_NAMES=("qwen2.5" "OLMo-1B-hf")
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
MODEL_PATH="${REPO_ROOT}/${MODEL_DIRS[$TASK_ID]}"
MODEL_LABEL="${MODEL_NAMES[$TASK_ID]}"

mkdir -p logs/slurm "outputs/${MODEL_LABEL}"

if [[ ! -f "${MODEL_PATH}/model.safetensors" && ! -f "${MODEL_PATH}/pytorch_model.bin" ]]; then
  echo "ERROR: weights not found under ${MODEL_PATH}"
  echo "Copy models into repo/model/ before submitting (see script header)."
  exit 1
fi

# --- Optional: load modules (uncomment and edit for your cluster) ---
# module purge
# module load cuda/12.1
# module load python/3.10

# --- Python environment ---
if [[ -n "${VENV_PATH:-}" && -f "${VENV_PATH}/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "${VENV_PATH}/bin/activate"
elif [[ -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/.venv/bin/activate"
fi

# Hugging Face / torch caches (optional; set in .env or export before sbatch)
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/.env"
  set +a
fi
export CACHE_ROOT="${CACHE_ROOT:-${REPO_ROOT}/.cache}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TORCH_HOME="${TORCH_HOME:-${CACHE_ROOT}/torch}"

BATCH_SIZE="${BATCH_SIZE:-4}"

echo "=============================================="
echo "Job ID:      ${SLURM_JOB_ID:-local}"
echo "Array task:  ${TASK_ID}"
echo "Model:       ${MODEL_LABEL}"
echo "Model path:  ${MODEL_PATH}"
echo "Repo:        ${REPO_ROOT}"
echo "Batch size:  ${BATCH_SIZE}"
echo "GPU:         ${CUDA_VISIBLE_DEVICES:-none}"
echo "Start:       $(date -Is)"
echo "=============================================="

python main.py \
  --local_model_path "${MODEL_PATH}" \
  --in_domain \
  --extract_hidden_states \
  --emotion_probing \
  --bs "${BATCH_SIZE}"

echo "Done ${MODEL_LABEL} at $(date -Is)"
echo "Outputs: outputs/${MODEL_LABEL}/"
