#!/bin/bash
#SBATCH -o a3_extract.%j.out
# Cluster 2 has no standalone CPU partition.
# This extraction job is CPU-only, but it must still run on an available compute queue.
# Default to titan; override with sbatch -p/-q if a100 or another queue is more appropriate.
#SBATCH --partition=titan
#SBATCH --qos=titan
#SBATCH -J a3_extract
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

bash ./run_extract_linux.sh
