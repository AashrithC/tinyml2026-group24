#!/usr/bin/env bash
#SBATCH --job-name=qserve-writer-check
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
project="$(cd .. && pwd)"
module load miniforge/24.3.0-0 cuda/12.9.1
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libstdc++.so.6)"):${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 PYTHONNOUSERSITE=1
py="$project/env/bin/python"
sha256sum -c writer/inputs.sha256
mkdir -p writer-raw
scontrol show job "$SLURM_JOB_ID" > "writer-raw/job-$SLURM_JOB_ID.txt"
"$py" src/identity.py "$project" "writer-raw/identity-$SLURM_JOB_ID.json"
for arm in rebuilt owner; do
    cp "writer-build/$arm/build.json" "writer-raw/build-$arm.json"
    cp "writer-build/$arm/obj/build.ninja" "writer-raw/$arm.ninja"
done
"$py" -u writer/probe.py "$project/checkpoint"
"$py" writer/audit.py . writer-raw/audit
"$py" src/export_evidence.py writer-probe-output writer-raw
"$py" -u writer/collision.py "$project/checkpoint"
if test -d writer-collision/layer-raw; then
    cp "writer-raw/identity-$SLURM_JOB_ID.json" writer-collision/layer-raw/
    cp "writer-raw/job-$SLURM_JOB_ID.txt" writer-collision/layer-raw/
    "$py" src/export_evidence.py writer-collision-output writer-collision/layer-raw
fi
date -Is
