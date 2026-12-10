# QServe research code

This archive contains the original study, its frozen inputs and audit data, and the code for all three Modal follow-ups. The study investigates the single-writer fix for QServe’s four-bit key cache and compares prefill scheduling policies on a pinned OmniServe build.

## Original study

- [Original README](README.md) has the CPU paper-audit instructions and GPU setup.
- [Paper source](report/qserve.md) and [paper PDF](report/qserve.pdf) describe the methods and results.
- [CUDA writer patch](independent/single-owner.patch), [writer harness](writer/), [service replay](service/), [layer tests](layers/), [free generation](freegen/), and [language evaluation](language/) are the original sources.
- [Source notices and licenses](licenses/) cover the included code and data. The launchers fetch the pinned model weights and upstream code during the Modal build.

## Modal follow-ups

Use Python 3.12 with the Modal SDK. From the directory where you extracted the package, set `ARCHIVE` to the path of the original **qserve-research-code.zip** you extracted. The commands below assume it is one directory up. The `--check` option validates the frozen inputs locally. For a GPU run, configure your own Modal profile and use a new output path.

```sh
ARCHIVE=../qserve-research-code.zip

# Compare 1,024- and 1,536-token cutoffs and benchmark the writer’s prefill.
python3 followups/cutoff-and-prefill/launch.py "$ARCHIVE" --check
python3 followups/cutoff-and-prefill/launch.py "$ARCHIVE" --output cutoff-and-prefill-results.zip

# Compare cutoffs at 1.5× and 2×, and compare piece sizes at 1×.
python3 followups/load-and-piece-size/launch.py "$ARCHIVE" --check
python3 followups/load-and-piece-size/launch.py "$ARCHIVE" --output load-and-piece-size-results.zip

# Compare 16-, 8-, and 4-layer pieces at 1.5× and 2×, at the 1,024 cutoff.
python3 followups/piece-size-under-load/launch.py "$ARCHIVE" --check
python3 followups/piece-size-under-load/launch.py "$ARCHIVE" --call-state piece-size-calls.json \
    --output piece-size-under-load-results.zip
```

The last command records the two detached Modal call IDs in `piece-size-calls.json`. If your local connection drops, repeat that command with the same call-state file and output path to collect the existing calls. Use a new call-state filename to submit a new run. If collection already wrote the ZIP, inspect its `status.json` and `summary.json`.

The cutoff and prefill launcher uses one L40S. Each of the other launchers uses two L40S workers, one per suite. Each follow-up directory includes the frozen calendar and a local result-analysis script. The loaded piece-size launcher also saves its paired-window summaries to the result ZIP.
