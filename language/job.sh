#!/usr/bin/env bash
#SBATCH --job-name=qserve-heldout-text
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
project="$(cd .. && pwd)"
module load miniforge/24.3.0-0 cuda/12.9.1
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libstdc++.so.6)"):${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 PYTHONNOUSERSITE=1
py="$project/env/bin/python"
sha256sum -c language/inputs.sha256
mkdir -p language-raw
scontrol show job "$SLURM_JOB_ID" > "language-raw/job-$SLURM_JOB_ID.txt"
"$py" src/identity.py "$project" "language-raw/identity-$SLURM_JOB_ID.json"
"$py" -u language/run.py "$project/checkpoint"
"$py" src/export_evidence.py language-output language-raw
date -Is
