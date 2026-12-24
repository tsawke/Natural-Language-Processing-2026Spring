#!/bin/bash
#SBATCH -o a3_pretrain.%j.out
#SBATCH -e a3_pretrain.%j.err
# If the cluster page shows another GPU queue for your account,
# replace the next two lines before submitting.
#SBATCH --partition=titan
#SBATCH --qos=titan
#SBATCH -J a3_pretrain
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00

set -euo pipefail

cd "$HOME/nlp-a3-work"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-nlp-a3}"

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV_NAME"
else
  source activate "$CONDA_ENV_NAME"
fi

echo "=== Slurm job info ==="
echo "HOSTNAME: $(hostname)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-unset}"
echo "SLURM_CPUS_PER_TASK: ${SLURM_CPUS_PER_TASK:-unset}"
echo

echo "=== Environment preflight ==="
echo "PWD: $(pwd)"
echo "CONDA_ENV_NAME: ${CONDA_ENV_NAME}"
echo "CONDA_DEFAULT_ENV: ${CONDA_DEFAULT_ENV:-unset}"
echo "CONDA_PREFIX: ${CONDA_PREFIX:-unset}"
command -v python || true
python -V || true
test -f run_pretrain.py && echo "Found run_pretrain.py" || { echo "Missing run_pretrain.py"; exit 1; }
test -f a3_outputs/wikizh_tokenizer_bytelevel_52000.json && echo "Found tokenizer JSON" || { echo "Missing tokenizer JSON"; exit 1; }
test -d data/wiki_zh_extracted && echo "Found extracted data dir" || { echo "Missing data/wiki_zh_extracted"; exit 1; }
echo

nvidia-smi
echo

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"device_{i}:", torch.cuda.get_device_name(i))
PY
echo

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BATCH_SIZE="${BATCH_SIZE:-2}"
export NUM_WORKERS="${NUM_WORKERS:-4}"

echo "BATCH_SIZE=${BATCH_SIZE}"
echo "NUM_WORKERS=${NUM_WORKERS}"
echo

srun bash ./run_pretrain_linux_1epoch.sh
