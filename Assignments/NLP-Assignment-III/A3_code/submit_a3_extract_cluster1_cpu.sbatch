#!/bin/bash
#SBATCH -o a3_extract_cluster1.%j.out
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH -J a3_extract_c1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00

set -euo pipefail

cd "$HOME/nlp-a3-work"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-nlp-a3}"

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV_NAME"
else
  source activate "$CONDA_ENV_NAME"
fi

export PYTHONUNBUFFERED=1

bash ./run_extract_linux.sh
