#!/usr/bin/env bash
#SBATCH --job-name=qserve-layer-service
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
stage="${1:?development or confirmation}"
project="$(cd .. && pwd)"
module load miniforge/24.3.0-0 cuda/12.9.1
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libstdc++.so.6)"):${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 PYTHONNOUSERSITE=1
py="$project/env/bin/python"
sha256sum -c service/inputs.sha256
mkdir -p service-evidence layer-service-raw
"$py" service/stage.py . "$stage" > "service-evidence/$stage-start.json"
scontrol show job "$SLURM_JOB_ID" > "service-evidence/job-$SLURM_JOB_ID.txt"
"$py" src/identity.py "$project" "service-evidence/identity-$SLURM_JOB_ID.json"
if test "$stage" = development; then
    "$py" -u service/replay.py "$project/checkpoint" smoke
    "$py" -u service/replay.py "$project/checkpoint" development
    "$py" service/stage.py . confirmation > service-evidence/confirmation-decision.json || test "$?" = 3
elif test "$stage" = confirmation; then
    "$py" -u service/replay.py "$project/checkpoint" confirmation
    "$py" -u service/replay.py "$project/checkpoint" transfer
else
    exit 1
fi
"$py" service/export.py "$stage"
