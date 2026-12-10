# A write conflict in QServe’s four-bit key cache

Sebastian Acevado · Grant Hu · Youngwoo Tahk · Aashrith Chejerla

MIT 6.5940, TinyML and Efficient AI Computing · Fall 2026

**Abstract.** While testing whether a long prompt could yield the GPU to an active chat, we found that QServe could give different replies to the same input under greedy decoding. In its four-bit key cache, four CUDA blocks can write the quantization parameters for a key whose packed values are written by one block. On Llama-3-8B-Instruct, 764 of 4,320 sampled key parameters differed by more than one half-precision step from values computed from the key itself. Restricting these writes to the block that stores the packed key eliminated the sampled discrepancies. Across two processes on one L40S, the original engine changed its reply on 44 of 48 GSM8K questions. The modified engine repeated all 48 replies, with no clear improvement in answer accuracy. The repair also let us compare schedules with matching outputs. Interleaving decoding with prefill met both requests’ deadlines in a selected collision where all 114 whole-prompt placements failed. Across 576 trace-derived requests, interleaving reduced cumulative time above the 100 ms gap budget by 733 ms per request and delayed the first token by 122 ms on average. Joint deadline attainment rose 0.26 percentage points, below our five-point criterion.

## Introduction

When a long prompt arrives at a busy language model, the GPU can process it immediately or keep generating tokens for people already reading a reply. Delaying the prompt costs its sender time to the first token. Processing it in one pass can leave a long silence in another reply. We studied this tradeoff in QServe, an inference engine that uses four-bit weights, eight-bit activations and a four-bit key/value (KV) cache [1].

Before timing a scheduling change, we wanted to check that both schedules generated the same replies. Even the original schedule failed this check on a second run. The two runs agreed on the first token’s entire vector of scores, or logits. They disagreed as soon as decoding read the prompt from the KV cache. An ordinary test on a repeating prompt would have missed the discrepancy because both runs still chose the same tokens.

We narrowed the error to the CUDA kernel that writes quantized keys during prompt processing. We tested a change to that kernel on individual cache entries, then measured its effect on complete replies and on predictions for the same text prefix. Finally, we returned to scheduling. Our proposal called for a cancellable HTTP service and Gradio chat interface. We moved the evaluation to the inference engine to identify which keys changed and which requests actually received a token.

## Competing writes to a shared key

We used the group-128 Llama-3-8B-Instruct checkpoint, OmniServe revision `02b2925`, and one NVIDIA L40S per job [2]. In free-running tests the model always chose its highest-scoring token. During prefill, the model processes the input tokens together. It applies a position-dependent rotary embedding (RoPE) to each key. Prompt attention reads these half-precision keys directly. Later decode steps read the packed four-bit keys from the paged cache. A scale and a zero point translate the 16 possible codes back into approximate key components. An error confined to the cache can therefore appear one token after a seemingly correct prefill.

This model has 32 query heads that share eight KV heads. The kernel launches separate blocks for the four query heads in each group. One block writes the rotated key back in place and stores its packed values. All four can calculate and store the scale and zero point for that same key [2]. If a sibling block loads the key after the first block has rotated it, the sibling can rotate it a second time. Its scale and zero point would then describe a different vector. We changed one condition so that only the block responsible for the packed key computes and stores the quantization parameters.

### Checking individual keys

We compared the installed writer with two local builds compiled with matching options. One rebuilt the original source. The other included the one-condition change. We ran three inputs three times per writer in randomized blocks. The inputs were 513 varied token IDs, a 513-token license excerpt and a 2,304-token repeating sequence. For each run we captured all 128 components of the key and value for eight heads at ten token positions in layers 0, 15 and 31. For a vector with minimum m and maximum M, the expected four-bit scale is (M − m)/15 and the zero point is −15m/(M − m). We rounded both to half precision and counted a field as erroneous if it differed by more than one representable step.

| Input | Installed | Unchanged rebuild | Single writer |
| --- | ---: | ---: | ---: |
| Varied token IDs | 204 | 221 | 0 |
| License excerpt | 205 | 218 | 0 |
| Repeating text | 355 | 349 | 0 |
| Total / 4,320 | 764 | 788 | 0 |

*Table 1. Errors in stored key scales and zero points. Each cell in the first three rows covers 1,440 fields, counting the three repeats. Value fields and keys at position zero all passed.*

The captured half-precision vectors agreed byte for byte across writers. The modified kernel stored every sampled key and value field exactly as calculated. The unchanged rebuild retained the error on all three inputs (Table 1). Values undergo no rotary embedding, and the rotation at position zero is the identity. Both controls behaved as the rotation hypothesis predicted.

After observing the errors, we applied a second forward rotation on CPU to the captured keys. All 1,552 erroneous fields from the two stock builds matched this prediction within one representable step. A reverse rotation matched 13 and a rotation at a different sampled position matched 396. In three vectors the scale and zero point matched different rotation states. The kernel writes the two fields separately. Among the 386 installed scales outside tolerance, the median absolute error was 1.68% and the largest was 34.6% (Figure 1). These measurements support competing writes. We did not observe block execution order or inspect the packed four-bit codes.

![Predicted and observed changes in stored key scales](figures/key-scales.png)

*Figure 1. Each panel contains 2,160 captured key scales. The horizontal line denotes the correct scale. The diagonal shows the error predicted by a second rotation at the same token position. Repeated captures overlap. Both panels use the same inputs, token positions, layers and heads.*

## Does the write conflict change an answer?

We selected 48 of the 1,319 human-written GSM8K test questions by sorting a hash of each question before running the model [3]. We used the checkpoint’s chat template and asked for brief reasoning followed by a final number. Prompts occupied 63–142 tokens without padding. Two fresh processes on the same GPU each ran both writers on every question, one request at a time. We reversed their within-question order in the second process. All 192 generations ended at the native end-of-turn token before the 256-token cap, and all four runs of each question agreed on the first generated token.

| Outcome on the same 48 questions | Installed | Single writer |
| --- | ---: | ---: |
| Different complete reply across processes | 44 / 48 | 0 / 48 |
| Different final numbers, both parseable | 9 / 48 | 0 / 48 |
| At least one reply failed the final-number format | 11 / 48 | 9 / 48 |
| Correct final number, process 1 | 33 / 48 | 29 / 48 |
| Correct final number, process 2 | 28 / 48 | 29 / 48 |

*Table 2. Exact visible-text agreement and strict numerical scoring. The answer parser required the requested final-line format. A formatting failure counted as incorrect. The rows can overlap.*

Of the 44 changed replies, 25 still gave the same parseable number. Nine changed from one parseable number to another, and ten had at least one response that failed the format. On a question about withdrawing $100 a month from $3,000 for two years, the installed writer gave $1,000 and $2,000. The single writer gave the correct $600 twice. On a question about combining two loans with starting capital, the installed writer gave the correct $17,000 once. The single writer gave $15,000 both times. We chose these examples after scoring to illustrate both directions. The paired change in strict accuracy was −3.1 percentage points (95% question-bootstrap interval −12.5 to +6.25). This interval describes variation across questions given the two observed executions.

We also tested whether the disagreement could arise at an identical token history, before an early choice had a chance to compound. We selected 32 WikiText-2 test articles by a fixed hash [4]. With a 512-token prefix per article, we fed both writers the same true continuations and scored 32 cached predictions each, excluding the first prediction from prefill. The installed writer’s full logit vector changed between repeats on all 1,024 targets. Its highest-scoring token changed on 68 targets across 26 articles. The single writer reproduced all 1,024 vectors. Mean next-token loss changed from 2.0508 to 2.0435 nats (paired-article difference −0.0073, 95% interval −0.0242 to +0.0095). Recomputing each full prefix through prompt attention gave 2.0279 nats. That reference uses the same quantized weights but different matrix shapes and attention arithmetic.

## Scheduling with a repeatable cache

Sarathi-Serve divides prefill by tokens so an active stream can keep decoding [5]. Lee et al. divide it by transformer layers and found that token chunking gave lower mean first-token and inter-token latency on dense Qwen3-8B on an H100 [6]. We implemented layer boundaries in QServe to preserve the full prompt shape and quantization path. Its existing chunk-size setting tiles work inside a forward call and gives the scheduler no opportunity to decode between tiles. Our comparison asks when an interruption helps relative to the feasible whole-prompt schedules on this engine.

### One long prompt and one active stream

We released the new prompt immediately after the active request’s fourth output token, while that stream was still within both targets. Our experimental targets required a first token within 1,000 ms of each request’s own arrival and at most 100 ms between any two successive tokens. We timed tokens on their return to the host. The driver kept the stopping lengths private. All schedules used the same 12,000 pages of 64 tokens, drained both requests and returned all pages.

The adapter can pause after layers 8, 16 and 24 of 32. Each pause retains the unfinished prompt’s cache pages and activations outside the active decode batch. We compared four consecutive groups with the same groups separated by one ordinary decode of the active stream. We first checked the newcomer’s first four full logit vectors and both requests’ complete token sequences for newcomer inputs of 513, 2,049 and 2,304 tokens, with 12 incumbent turns remaining. The installed writer failed all 15 paired comparisons, including six comparisons between native repeats. The modified writer passed all 15. The suspended prompt’s cache bytes also agreed before and after each intervening decode.

For timing we removed the numerical probes. We had selected this case because whole-prompt scheduling had failed on it in an earlier experiment. The active request had a 128-token input and 113 more tokens to emit. The new request had a 2,304-token input and an eight-token reply. We timed each whole-prompt start position, from immediate admission through completion of the active stream, in two shuffled blocks. The three interleaved trials and their immediate, wait-to-completion, one-segment and consecutive-group controls ran in separate randomized blocks on the same GPU. Both requests returned the same full token sequences across all 243 timed trials.

![Measured collision outcomes across whole-prompt start positions](figures/collision.png)

*Figure 2. Each blue point is a whole-prompt replay. Moving the prompt later delays the newcomer. Only waiting for completion avoids stalling the active stream. The three interleaved trials overlap at the diamond. Shading marks the two displayed deadline conditions. Qualification also checks the other two request-level deadlines.*

Neither repetition found a qualifying whole-prompt position. Starting before completion always produced a gap of at least 162.7 ms for the active stream. Waiting until completion pushed the new request’s first token past 1,246 ms in both trials. With four consecutive groups, the median of the active stream’s longest gap was 165.0 ms. Interleaving a decode between groups reduced that gap to 50.7 ms and returned the newcomer’s first token in 178.5 ms, versus 152.0 ms for immediate whole prefill. Both requests qualified in all three interleaved trials. During the intervening decodes, the unfinished prompt retained 292.5 MiB of activation workspace and 18 MiB of hidden states. Selecting the case for its prior timing failure leaves its frequency in ordinary traffic unknown.

### Replay of trace-derived requests

We replayed recorded arrival times and paired input and output lengths from Microsoft’s Azure conversation trace [7]. Each window began with an empty engine. We offered 32 lead-in, 48 scored and 32 trailing requests, then drained the queue. The source covers about 58 minutes of aggregate arrivals and gives neither prompt text nor per-GPU routing. We repeated a fixed token sequence to each prompt length and enforced the recorded output length. We tokenized the inputs before starting the clock. All policies returned the same token sequences for every scored request in the main comparison. The GSM8K experiment above used real question text and natural stopping.

The main whole-prompt policy gives the active batch a decode turn after each singleton prefill, even if another prompt is waiting. The interleaved policy retains this rule and also decodes between groups of eight layers when a stream is active and the new prompt has at least 1,536 tokens. It uses the known prompt length and current batch membership. We fixed the cutoff, comparators and success criterion before calibration. Interleaved decodes ran in all four calibration windows, satisfying the rule for proceeding. Only one of 192 scored arrivals qualified under interleaving and none under whole prefill in calibration. The twelve main windows had been used for an earlier admission experiment, but we chose the policy before observing its performance on them. In each window we ran all four policies in random order, then repeated the two main policies in the opposite relative order. Three additional windows used disjoint source rows from the same trace.

| Policy | Both deadlines, repeats 1 / 2 | Goodput, repeats 1 / 2 (req/s) | First token (ms) | Excess gap time (ms) |
| --- | ---: | ---: | ---: | ---: |
| Native batching | 17 / — | 0.053 / — | 324 | 1,397 |
| Consecutive groups | 16 / — | 0.049 / — | 372 | 816 |
| Whole prompt | 21 / 17 | 0.065 / 0.052 | 369 | 811 |
| Interleaved groups | 21 / 20 | 0.064 / 0.061 | 491 | 76 |

*Table 3. Counts are out of all 576 scored arrivals per repeat. Goodput is qualifying scored requests per second of total replay time, including lead-in, trailing requests and drain. The last two columns are first-repeat means. Comparisons to native and consecutive prefill on these measures are descriptive.*

In the first repeat, both policies qualified 3.65% of requests. Interleaving brought six within both deadlines and pushed six others outside. In the second repeat, qualification rose from 2.95% to 3.47%, with five gains and two losses. We averaged the paired differences over repeats within each window and bootstrapped the twelve windows with 10,000 draws. Qualification improved by 0.26 percentage points (95% interval −0.87 to +1.39). The ratio of mean block completion rates was 0.995. Our prespecified practical criterion required a five-point gain with at most a 5% reduction in completion rate. The policy missed the qualification criterion. Under interleaving in the first repeat, 499 requests missed only the gap deadline, four missed only the first-token deadline and 52 missed both.

After seeing how few requests qualified in calibration, we specified a secondary measure before the main replay. For each request we summed the portion of every token gap beyond 100 ms. For instance, gaps of 150 and 170 ms contribute 120 ms in total. Across both repeats, mean excess gap time fell from 809 to 76 ms (paired change −733 ms, 95% window interval −1,213 to −322). Mean time to the first token rose from 369 to 491 ms. Of 576 requests, 463 had less excess gap time in both repeats and 51 had more in both. Merely cutting the prompt into groups gave a first-repeat mean close to whole prefill (Table 3). In a post hoc check, mean arrival-to-last-token time was 5,889 ms for whole prompts and 5,883 ms for interleaving (change −6 ms, 95% window interval −45 to +22). The intervention changed when tokens appeared during a reply, with little measured change in when the reply finished.

One gap over 100 ms is enough to disqualify a request. Each repeat split 242 of 1,344 total arrivals, including 107 scored prompts. The resulting 726 decode turns served 440 distinct scored streams. Even with interleaving, the first-repeat median of each request’s worst gap was 114 ms, down from 263 ms. In 512 of the 551 requests that missed their gap deadline, the worst interval included a whole prompt below the cutoff. For 477 of these 512 the prompt call itself took at most 100 ms. A stream also had to wait for its next emission. In the three additional windows, qualification went from 2 to 3 of 144, excess gap time fell by 685 ms and first-token latency rose by 77 ms. Those three windows each had one paired run. The intervals above describe variation across the twelve selected main windows.

## Discussion

The cache error matters even with just one active request. For an engineer comparing two scheduling implementations, a match on the first prompt logits or on the tokens of a repeating test string can hide a change in the state that the next step will read. Recalculating the scale and zero point from the writer’s own key gave a local regression test with an expected answer for each field. Repeating complete replies to short math questions showed a consequence visible outside the kernel. The same tests also delimit the result. Two executions per question on one GPU give no failure rate for a deployment, and the accuracy interval admits either sign.

Grouped ownership of quantized writes has precedent in TensorRT-LLM [8], and Vosti has formalized exact-logit agreement across schedules [9]. Our evidence identifies a particular error in QServe’s dense KV4 path with zero points. The field experiment includes the unchanged rebuild. The language experiments compare the installed writer directly with the modified build. The patch still permits sibling blocks to load the shared key. Establishing race freedom for the entire kernel would require a separate analysis.

On the repaired engine, layer interleaving can protect an active reply through a long prefill, at a first-token cost to the new arrival. Spare cache capacity was ample throughout the main replay, with at least 10,131 of 12,000 pages free after every recorded step. Three comparison policies reached the separate 64-stream limit in two windows. The results describe scheduling with ample KV capacity. Performance under memory pressure and against tuned token chunking remains open. Estimating delays perceived by a reader would also require a model of text consumption, as in Andes [10].

**Reproducibility and AI assistance.** The accompanying artifact contains the patch, experiment protocols, raw outputs, per-position and per-window tables, and a CPU reproduction command. The project proposal established the streaming question. OpenAI Codex agents designed experimental controls, implemented the changes, ran the GPU experiments, analyzed the measurements, and drafted and edited this report. Separate AI-assisted implementations checked the field predictions and reconstructed the reported outcomes from the same saved observations.

## References

[1] Y. Lin et al. QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving. MLSys, 2025. [Paper](https://arxiv.org/abs/2405.04532)

[2] MIT HAN Lab. OmniServe, revision `02b2925`, and Llama-3-8B-Instruct-QServe-g128, revision `2151d7ea`. [Cache writer, lines 235–452](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_attention/fused_attention_fine_grained/fine_grained_common/applyBiasRopeUpdateKVCache.h#L235-L452) · [Checkpoint](https://huggingface.co/mit-han-lab/Llama-3-8B-Instruct-QServe-g128/tree/2151d7eaf3be6d2a99677f1369b6a8ca503fa729)

[3] K. Cobbe et al. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168, 2021. [Paper](https://arxiv.org/abs/2110.14168) · [GSM8K test data](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c)

[4] S. Merity, C. Xiong, J. Bradbury and R. Socher. Pointer Sentinel Mixture Models. ICLR, 2017. [Paper](https://arxiv.org/abs/1609.07843) · [WikiText-2 test data](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3)

[5] A. Agrawal et al. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. OSDI, 2024, §3.2. [Paper](https://www.usenix.org/conference/osdi24/presentation/agrawal)

[6] G. Lee et al. From Tokens to Layers: Redefining Stall-Free Scheduling for MoE Serving with Layered Prefill. MLSys, 2026, §5.13. [Paper](https://arxiv.org/html/2510.08055v2#S5.SS13)

[7] P. Patel et al. Splitwise: Efficient Generative LLM Inference Using Phase Splitting. ISCA, 2024. [Paper](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/) · [Azure trace](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/AzureLLMInferenceDataset2023.md)

[8] NVIDIA. TensorRT-LLM, revision `921ec5a`. Grouped-head storage of scales and values in a block-scaled FP4 cache. [Kernel, lines 657–702](https://github.com/NVIDIA/TensorRT-LLM/blob/921ec5a63bbac8206274368f85c915d8361261b8/cpp/tensorrt_llm/kernels/unfusedAttentionKernels/unfusedAttentionKernels_2_template.h#L657-L702)

[9] J. Qin, A. Du, D. Zhang, M. Lentz and D. Zhuo. Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference. arXiv:2609.38981, 2026. [Paper](https://arxiv.org/abs/2609.38981v1)

[10] J. Liu et al. Andes: Defining and Enhancing Quality-of-Experience in LLM-Based Text Streaming Services. arXiv:2404.16283, 2024. [Paper](https://arxiv.org/abs/2404.16283)
