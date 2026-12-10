# A write conflict in QServe’s four-bit key cache

Built with Meta Llama 3. The course paper is [report/qserve.pdf](report/qserve.pdf). The package contains the single-owner CUDA patch, both control writers' build records, the exact measured owner module, runnable experiment harnesses, 768 GPU run ledgers and the CPU reconstructions of the reported results.

## Check the paper on CPU

Use Python 3.12 on a POSIX system. On a clean extraction, run the commands below from the archive root. Use new directories outside the extraction for the environment and outputs.

```sh
python3.12 -m venv ../qserve-audit-env
../qserve-audit-env/bin/python -m pip install numpy==2.3.5 tokenizers==0.15.2 pyarrow==17.0.0
PYTHONDONTWRITEBYTECODE=1 ../qserve-audit-env/bin/python reproduce.py . ../qserve-reproduced
```

The check verifies the release manifest, the frozen inputs and source packages, recorded GPU identities, the owner binary, selected corpora, time order of experiment registrations, and the raw traces. It regenerates and compares all 49 expected output files under `tables/`, including `run-index.csv`. A successful run prints the index SHA-256 `17b9bca883e4e385bfcde52c11d713283a2e63f1bc771bf051f3a4f99dcd9845`. A strict byte comparison can report low-order differences in floating-point summaries on other platforms. The reference computation used Python 3.12.14 on arm64 macOS. The runner creates its output directory. Choose a path that does not already exist.

For the quickest numerical check, `python independent/verify_writer.py . ../writer-check` reconstructs the observed quantizer fields with NumPy alone. For the position-specific check, run `python independent/rotation_test.py . ../rotation-check`. These read the same 27 existing GPU captures.

| What was measured | Ledger directory | Runs | What to inspect |
|---|---|---:|---|
| Stock collision numerical gate | `layer-raw/` | 22 | One warm-up, 21 diagnostic schedules. `tables/stock/numerical-comparisons.csv` records the failed pairs. |
| Quantizer field and writer controls | `writer-raw/` | 27 | Three fixtures × three arms × three repeats, with hashed FP16 vector sidecars. See `tables/writer/` and `tables/rotation/`. |
| Repaired collision and admission positions | `writer-collision/layer-raw/` | 265 | One warm-up, 21 numerical schedules, 15 timed controls and 228 whole-prompt placements. See `tables/report-data/collision-positions.csv`. |
| Teacher-forced language evaluation | `language-raw/` | 160 | 32 articles, two repeats in each cached arm and one full-prefix reference. See `tables/language/`. |
| Complete greedy replies | `freegen-raw/` | 192 | 48 GSM8K questions × two writers × two executions. See `tables/free-generation.json` and `tables/report-data/free-reply-pairs.csv`. |
| Scheduler workload and transfer | `layer-service-raw/` | 102 | Four warm-ups, four smoke runs, 16 calibration runs, 72 confirmation runs and six disjoint-transfer runs. See `tables/service/`, `tables/pause/` and retrospective `tables/completion-time.json` and `tables/service-controls.json` (four-arm first-repeat comparison). |

Use the **path** column of `tables/run-index.csv` to identify a run. Stock and repaired collisions reuse 22 run names. Each row preserves the original job, phase, raw SHA, input digest, output digest, schedule digest, frozen plan digest and any writer sidecar digest. The output digest covers ordered token IDs, or the teacher-forced predictions and logit hashes. The schedule digest includes timestamps. The per-position and per-offer files retain both favorable and unfavorable outcomes. The service confirmation has 576 distinct offers, repeated within workload windows.

This selection comes from an independently verified 945-row archival index. All 768 retained rows are byte-for-byte projections of the parent CSV. The 177 excluded ledgers concern earlier allocator, watermark and reference experiments. Stock collision records retain the parent's stage label `original`. The parent SHA-256, index digest and selection are recorded in `receipts/scope.json`. Nested source archives preserve the bytes hashed before individual experiments. `independent/pause-plan.md` was frozen after calibration, before confirmation. The extra-rotation, completion-time and four-arm descriptive analyses are retrospective.

## Repeat the GPU experiments

The CPU route above requires no cluster account. These GPU commands target MIT Engaging with the tested account, modules and L40S Slurm partition. Each job requests one GPU except the writer build, which requests a CPU node. Hardware timing and stock race outcomes vary across executions. Frozen source receipts constrain the runs and may stop later stages when a numerical, timing or eligibility check fails.

### Prepare the project

The original project has sibling directories `env`, `checkpoint` and `omniserve`, and two model manifest JSON files. For that environment, set the paths below and continue with **Run the stages**. On a new host, first prepare an empty project, obtain the pinned checkpoint under its license, and reconstruct the environment. The model weights require several gigabytes of scratch space. Use an allocated Rocky Linux 8 L40S environment with GCC 12.2 and CUDA 12.9.1. The CPU audit and GPU engine use different Python environments.

```sh
ARTIFACT="$(pwd -P)"                         # extracted submission root
PROJECT="$HOME/orcd/scratch/qserve-live-project"   # existing or newly provisioned project
```

For a **new project**, run the following setup from its parent or from the artifact. The build receipt in this package is `environment/first-study-build.zip`. Source and reported binary identities are also in `writer-raw/runtime.json`.

```sh
mkdir -p "$PROJECT"
cp "$ARTIFACT"/environment/model-{blobs,revision}.json "$PROJECT/"
module load miniforge/24.3.0-0 cuda/12.9.1
git clone https://github.com/mit-han-lab/omniserve.git "$PROJECT/omniserve"
cd "$PROJECT/omniserve"
git checkout 02b2925aa6fa3b92b06316a1524b7f38922cd9c8
unzip -p "$ARTIFACT/environment/first-study-build.zip" build-parallelism.patch | git apply -
conda create -p "$PROJECT/env" python=3.10.22 pip -y
conda activate "$PROJECT/env"
python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.0 transformers==4.37.2 sentencepiece einops pillow psutil ninja packaging wheel 'setuptools<70'
unzip -p "$ARTIFACT/environment/first-study-build.zip" pip-freeze.txt | sed -n -e '/^flash-attn @ /p' -e '/^block-sparse-attn @ /p' > "$PROJECT/attention-wheels.txt"
python -m pip install --no-deps -r "$PROJECT/attention-wheels.txt"
python -m pip install --no-deps -e .
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libstdc++.so.6)"):${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=3 OMP_NUM_THREADS=4
(cd kernels && python setup.py install)
python -c 'import torch,flash_attn,block_sparse_attn,omniserve_backend.fused_kernels; print(torch.__version__,torch.cuda.get_device_name())'
python -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download("mit-han-lab/Llama-3-8B-Instruct-QServe-g128",revision="2151d7eaf3be6d2a99677f1369b6a8ca503fa729",local_dir=sys.argv[1])' "$PROJECT/checkpoint"
```

The distributed release includes a hash-verified, x86-64 Linux SM 8.9 owner module from the measured run, with the Torch 2.2.0/CUDA 12.1 build ABI. The separately rebuilt control and stock engine are installed from the pinned source. The unchanged stock extension, decoder and GEMM must also have the three binary identities in `freegen/common.py` for the frozen free-reply run to proceed. On a different installation the byte identities may differ even for the pinned source. The archive supports auditing the original replies in that case. An independent build’s GPU replies would constitute a new experiment with new binary provenance.

### Run the stages

On the configured Engaging login node, set `ARTIFACT` and `PROJECT` as above. Create a new scratch directory, retaining the original raw data separately. Each `--wait` waits for completion and propagates that job’s exit status. Run these commands in Bash. The CUDA writer build, stock repeat and corrected repeat remain separate.

```bash
set -e
RUN="$(mktemp -d "$PROJECT/layer-replication.XXXXXX")"
cp -R "$ARTIFACT"/{src,layers,writer,language,freegen,service} "$RUN/"
cd "$RUN"
sbatch --wait writer/build.sh
sbatch --wait layers/job.sh
sbatch --wait writer/job.sh
sbatch --wait language/job.sh
```

The writer job first runs the matched stock/rebuilt/owner probe. A passing probe enables the corrected numerical test, whose pilot must pass before the 228-placement sweep. For the service comparison, apply the original gate to the resulting collision, then use the calibration-derived allocation forecast. Calibration may declare the new run ineligible.

```bash
"$PROJECT/env/bin/python" service/stage.py . development
sbatch --wait --time=00:18:00 service/job.sh development
if minutes="$("$PROJECT/env/bin/python" -c 'import json,sys; d=json.load(open("service-evidence/confirmation-decision.json")); sys.exit(3) if not d["eligible"] else print(d["wall_minutes"])')"; then
    sbatch --wait --time="$minutes" service/job.sh confirmation
fi
```

For the locked free-generation run, create a separate clean directory. Use the newly built unmodified writer for the common loader and the included measured owner binary/receipt for the tested arm. The four runtime hashes are checked inside each process. Run this stage on the original compatible engine, independently of the workload gate.

```bash
FREE_RUN="$(mktemp -d "$PROJECT/free-replies.XXXXXX")"
cp -R "$ARTIFACT"/{src,writer,freegen} "$FREE_RUN/"
mkdir "$FREE_RUN/writer-build"
cp -R "$RUN/writer-build/rebuilt" "$FREE_RUN/writer-build/"
cp -R "$ARTIFACT/writer-build/owner" "$FREE_RUN/writer-build/"
cd "$FREE_RUN"
printf '%s  %s\n' 3c1d9165bd3a446c4b1b03a52347d7f433e56d25727fec8e30e6c16edc3734f4 writer-build/owner/obj/qserve_writer_owner.so | sha256sum -c -
sbatch --wait freegen/job.sh
```

## Sources and permissions

The single project edit to the CUDA writer is `independent/single-owner.patch`. The capture, scheduling, replay and analysis harnesses are in the source directories listed above, alongside their experiment protocols. Preserve the upstream notices and licenses with redistributed code or inputs.

- **OmniServe.** The unmodified CUDA and Python excerpts come from MIT HAN Lab OmniServe commit `02b2925aa6fa3b92b06316a1524b7f38922cd9c8`. The code retains upstream credits, including vLLM and NVIDIA where applicable. Apache 2.0 text appears in `upstream-source/LICENSE` and `licenses/OmniServe-Apache-2.0.txt`. The included owner binary incorporates the one-predicate modification built by `writer/build.py`. [Pinned source](https://github.com/mit-han-lab/omniserve/tree/02b2925aa6fa3b92b06316a1524b7f38922cd9c8)
- **Model and tokenizer.** The tokenizer and configuration in `corpus-source/` come from the pinned Llama-3-8B-Instruct-QServe-g128 revision. The Meta Llama 3 Community License and notice are in `licenses/`. Weights are obtained separately. [Pinned model](https://huggingface.co/mit-han-lab/Llama-3-8B-Instruct-QServe-g128/tree/2151d7eaf3be6d2a99677f1369b6a8ca503fa729)
- **WikiText-2.** The package includes the raw test split and a tokenized selection with article titles and offsets. `licenses/WikiText-Attribution.txt` describes the redistribution terms and transformations. [Source revision](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
- **GSM8K.** The OpenAI test dataset is redistributed with its MIT license in `freegen/GSM8K-LICENSE.txt`. `freegen/items.json` identifies the 48 selected questions. [Test data and license](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c)
- **Azure.** The conversation trace accompanying Splitwise (P. Patel, E. Choukse, C. Zhang, A. Shah, Í. Goiri, S. Maleki and R. Bianchini, ISCA 2024) provides arrival times and request lengths. The unmodified 19,366-row CSV in `inputs/` has SHA-256 `2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8`. We extracted 112 consecutive rows per window and subtracted the first arrival time. The four calibration and twelve main windows use millisecond rounding, and the three additional windows keep microsecond resolution. The derived windows are in `service/traces/`. Their CC BY 4.0 license is in `licenses/Azure-CC-BY-4.0.txt`. [Pinned release](https://github.com/Azure/AzurePublicDataset/tree/77ed9f007086c68a9780a2091a1259523fef508d)


## Rebuild the paper

The Markdown, corresponding LaTeX and figures are in `report/`. The PDF uses the 2026 NeurIPS preprint style with a course-project footer. The unmodified style file retains its authors’ credits. Tectonic 0.17.0 built the supplied PDF. The first compilation may download TeX resources. [Official style distribution](https://neurips.cc/Conferences/2026/CallForPapers)

After the CPU reproduction above, run the following from the extracted root in Bash to regenerate both figures and typeset a separate copy of the paper. The plots use Matplotlib 3.9.4. Rendering libraries and the PDF creation timestamp can affect file bytes.

```bash
mkdir -p ../qserve-typeset/figures
cp report/{qserve.md,neurips_2026.sty,render_paper.py} ../qserve-typeset/
../qserve-audit-env/bin/python -m pip install matplotlib==3.9.4
../qserve-audit-env/bin/python report/plot_scales.py ../qserve-reproduced/rotation/rotation-fields.csv.gz ../qserve-typeset/figures/key-scales.png
../qserve-audit-env/bin/python independent/plot_collision.py ../qserve-reproduced/corrected/layer-runs.csv ../qserve-typeset/figures/collision.png
(cd ../qserve-typeset && python3 render_paper.py qserve.md qserve.tex && tectonic qserve.tex)
```
