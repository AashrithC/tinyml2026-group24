# Repairing QServe's Four-Bit KV Cache

**MIT 6.5940 TinyML and Efficient AI Computing · Fall 2026 · Group 24**<br>
Sebastian Acevedo · Grant Hu · Youngwoo (John) Tahk · Aashrith Chejerla

Paper: [PDF](Repairing_QServe_s_Four_Bit_KV_Cache.pdf) · Upstream fix: [mit-han-lab/omniserve#84](https://github.com/mit-han-lab/omniserve/pull/84)

## In short

[QServe](https://github.com/mit-han-lab/omniserve) (now part of OmniServe) serves large language models with 4-bit weights, 8-bit activations and a 4-bit key/value (KV) cache. We set out to test a scheduling idea on it. Before we changed anything, QServe gave **different replies to the same prompt** across runs under greedy decoding.

The cause is in the CUDA kernel that writes keys to the 4-bit cache during prefill. Four GPU blocks share each KV head. All four write the key's scale and zero point. Only one of them, the owner, writes the key itself, and it first overwrites the key in place with its rotary-embedded (RoPE) version. A block that reads the key after that rotates it a second time. When that block's write lands last, the stored scale and zero point describe the wrong vector.

**The fix is one line** ([patch/omniserve-single-writer.patch](patch/omniserve-single-writer.patch)): only the owner block writes the scale and zero point.

```diff
-        if (valid_kv_cache_pos)
+        if (valid_kv_cache_pos && (head_idx == kv_head_idx * qheads_per_kv_head))
```

| Llama-3-8B-Instruct on one NVIDIA L40S | Original | Fixed |
|---|---:|---:|
| Wrong key scale or zero-point fields (of 4,320 sampled) | 764 | **0** |
| GSM8K questions whose greedy reply changed between two runs (of 48) | 44 | **0** |
| WikiText-2 cached predictions whose logits changed between runs (of 1,024) | 1,024 | **0** |

A second rotation predicts all 1,552 wrong fields we found in two builds of the original kernel. The fix adds no measurable prefill time (all six prompt lengths within 1%). It makes no detectable change in accuracy: GSM8K moved −3.1 points, with a 95% interval of −12.5 to +6.25 on 48 questions. An independent rerun on Modal found 779 wrong fields with the original kernel and 0 with the fix.

![Observed scale error against the change a second rotation would cause](results/cache-fix/key-scales.png)

*Each dot is one sampled key scale. With the original kernel (left), each scale is either correct or off by exactly the change a second rotation would cause (dashed line). With the fix (right), every scale is correct.*

## What it means for scheduling

Our original question was whether **layer-interleaved prefill** makes streaming smoother when users share a GPU. When a prompt of at least 1,536 tokens arrives while other replies are streaming, its prefill pauses after layers 8, 16 and 24 (of 32), and the streaming replies get one decode step at each pause. Each request has two deadlines: its first token within 1,000 ms, and no gap above 100 ms between tokens.

With the fix, every schedule produces identical tokens, so timing differences are not differences in work. We replayed 576 requests from Microsoft's Azure LLM conversation trace:

| Whole-prompt prefill → interleaved | Change |
|---|---:|
| Time above the 100 ms gap budget, per request | **−733 ms** (809 → 76) |
| Time to first token | +122 ms (369 → 491) |
| Time to last token | −6 ms |
| Requests meeting both deadlines | +0.26 points (our target was +5, so this missed) |

Streaming got much smoother, but few requests went on to meet both deadlines. Most remaining stalls came from prompts shorter than the 1,536-token cutoff, which were still prefilled whole. In later runs on new trace windows, a cutoff of 1,024 tokens met both deadlines for **386 of 768** requests, against 5 of 768 at 1,536. That cost 248 ms of first-token time.

## Reproduce

Everything above can be re-derived on a laptop CPU from the saved GPU outputs in `results/`:

```sh
./run.sh
```

It needs [uv](https://docs.astral.sh/uv/) or Python 3.12–3.13, and takes about a minute. It creates `.venv` with three pinned packages and re-runs every analysis from the raw run records. It then checks that all 43 tables and 6 follow-up summaries match `results/` byte for byte, redraws both figures into `out/reproduced/`, and prints the headline numbers:

```
Tables identical to results/: 43/43
Follow-up summaries identical to results/scheduling/followups/: 6/6
...
  ok    764 / 788 / 0 of 4320    Key scales off by >1 half-precision step, installed / rebuilt / single writer (of 4,320)
  ok    44/48 vs 0/48            GSM8K replies that changed between processes, installed vs single writer
...
PASS: 0 problem(s); outputs in out/reproduced (36 s)
```

It exits with an error if anything differs. `./run.sh --help` lists every option.

Rerunning the GPU experiments needs a [Modal](https://modal.com) account, and the runs are billed to it:

```sh
pip install modal && modal setup             # once
./run.sh gpu --check                         # dry run: stages the inputs without contacting Modal
./run.sh gpu                                 # cache fix: field checks and 4 × 48 GSM8K replies, one L40S
./run.sh gpu-followup cutoff-and-prefill     # or load-and-piece-size, piece-size-under-load
```

Results go to `out/gpu/`. The cache-fix job is capped at 20 minutes on one L40S. Each follow-up is capped at about an hour on one or two L40S GPUs. Both add a one-time image build. The bug is a race, so the original kernel's error counts change from run to run; with the fix they should be zero.

To apply the fix to your own OmniServe checkout (tested on commit `02b2925`, the current `main`), run this inside it and rebuild the kernels:

```sh
git apply /path/to/this/repo/patch/omniserve-single-writer.patch
```

## What's here

| Path | Contents |
|---|---|
| [run.sh](run.sh) | The push-button script above |
| [patch/](patch) | The one-line fix, as a patch to OmniServe |
| [results/cache-fix/](results/cache-fix) | The bug and the fix: key-field checks, the rotation test, GSM8K and WikiText-2 repeatability, and the raw run records (`cache-fix-raw.zip`) |
| [results/scheduling/](results/scheduling) | The scheduling experiment: collision and trace replays, worst-gap analysis, and the raw run records (`scheduling-raw.zip`) |
| [results/scheduling/followups/](results/scheduling/followups) | The three later experiments on Modal: cutoff and prefill cost, load, and piece size |
| [code/](code) | The code behind the results: GPU harnesses (`writer/`, `language/`, `freegen/`, `layers/`, `service/`, `src/`), CPU analyses (`independent/`), Modal launchers (`qserve_modal_verify.py`, `followups/`), the pinned build and inputs (`environment/`, `inputs/`), and `reproduce.py`, which `run.sh` calls |

## Scope and limits

We tested one model (Llama-3-8B-Instruct, QServe's group-128 checkpoint), one GPU type (L40S), and ample KV-cache capacity. The fix removed every sampled error, but we have not shown that the whole kernel is race-free. The team directed OpenAI Codex agents that designed the controls, implemented the harnesses and ran the GPU experiments. Claude Code helped prepare this release.

## License

Our code is under the Apache License 2.0 ([LICENSE](LICENSE)). Third-party code and data keep their own licenses ([NOTICE](NOTICE)). Built with Meta Llama 3.

## Upstream fix

We submitted the fix to QServe's official repository as a pull request: [mit-han-lab/omniserve#84](https://github.com/mit-han-lab/omniserve/pull/84).
