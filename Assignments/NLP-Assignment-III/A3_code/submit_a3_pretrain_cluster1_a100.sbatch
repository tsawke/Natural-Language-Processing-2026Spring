#!/bin/bash
#SBATCH -o a3_pretrain_cluster1_a100.%j.out
#SBATCH -e a3_pretrain_cluster1_a100.%j.err
#SBATCH --partition=a100
#SBATCH --qos=a100
#SBATCH -J a3_pretrain_c1_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00

set -euo pipefail

cd "$HOME/nlp-a3-work"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-nlp-a3}"

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV_NAME"
else
  source activate "$CONDA_ENV_NAME"
fi

echo "=== Cluster1 A100 training ==="
hostname
nvidia-smi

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

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device_0:", torch.cuda.get_device_name(0))
    print("total_memory_gb:", round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2))
PY

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BATCH_SIZE="${BATCH_SIZE:-4}"
export NUM_WORKERS="${NUM_WORKERS:-8}"

python -u run_pretrain.py \
  --data_file data/wiki_zh_extracted \
  --tokenizer a3_outputs/wikizh_tokenizer_bytelevel_52000.json \
  --vocab_size 52000 \
  --output_dir "a3_outputs/pretrain_cluster1_a100_bs${BATCH_SIZE}" \
  --batch_size "${BATCH_SIZE}" \
  --n_epochs 1 \
  --full_epochs_only \
  --train_ratio 0.9 \
  --lr 1e-4 \
  --eval_freq 500 \
  --eval_iter 5 \
  --save_ckpt_freq 5000 \
  --target_tokens 100000000 \
  --num_workers "${NUM_WORKERS}" \
  --log_interval 50
