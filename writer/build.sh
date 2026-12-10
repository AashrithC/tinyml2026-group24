#!/usr/bin/env bash
#SBATCH --job-name=qserve-writer-build
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
project="$(cd .. && pwd)"
module load miniforge/24.3.0-0 cuda/12.9.1
export PATH="$project/env/bin:$PATH"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libstdc++.so.6)"):${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2 OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1
date -Is
sha256sum -c writer/build-inputs.sha256
"$project/env/bin/python" -u writer/build.py "$project/omniserve" writer-build
date -Is
