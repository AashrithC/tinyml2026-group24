#!/usr/bin/env bash
#SBATCH --job-name=qserve-free-replies
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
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
sha256sum -c freegen/inputs.sha256
mkdir freegen-raw
set -C
export_current() {
    "$py" src/export_evidence.py freegen-output freegen-raw && "$py" freegen/split.py
}
trap 'code=$?; trap - EXIT; export_current || exit 1; exit "$code"' EXIT
scontrol show job "$SLURM_JOB_ID" > freegen-raw/x-slurm.txt
"$py" src/identity.py "$project" freegen-raw/x-identity.json
for rep in 1 2; do
    "$py" -u freegen/run.py "$project/checkpoint" "$rep" freegen-raw
done
"$py" freegen/audit.py freegen/items.json freegen-raw "$project/checkpoint/tokenizer.json" freegen-raw/x-audit.json
date -Is
