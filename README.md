# Qwen4-35B-A3B at 52 tok/s on a DGX Spark with DFlash2 (SGLang)

Qwen4-35B-A3B FP8 on a single DGX Spark (GB10, 128 GB) decodes at about 29 tok/s under SGLang. Adding the DFlash2 draft model for speculative decoding took the same prompt to **52 tok/s (1.8×)**, with no loss of answer quality that we could detect. This page has the recipe, the measurements, how we checked for losslessness, and the things we tried first that did not work.

Measured on 10 December 2026, single stream, one machine. Your numbers will vary with the prompt.

## Recipe

You need:

- Image: `lmsysorg/sglang:dev-cu13` (linux/arm64). We ran the build with SGLang commit `3079fec2`.
- Target: the official Qwen4-35B-A3B **FP8** checkpoint.
- Draft: `RadixArk/Qwen4-35B-A3B-Dflash2` (0.79 GB, 5 layers, block size 8).

```bash
docker run -d --name qwen4-dflash2 --gpus all --ipc=host --shm-size 32g \
  -p 30000:30000 \
  -v /path/to/Qwen4-35B-A3B-FP8:/models/Qwen4-35B-A3B-FP8:ro \
  -v /path/to/Qwen4-35B-A3B-Dflash2:/models/Qwen4-35B-A3B-Dflash2:ro \
  lmsysorg/sglang:dev-cu13 \
  python -m sglang.launch_server --model-path /models/Qwen4-35B-A3B-FP8 \
    --host 0.0.0.0 --port 30000 \
    --served-model-name qwen4-35b-a3b \
    --trust-remote-code --tp-size 1 \
    --ple-offload-backend pinned \
    --mem-fraction-static 0.60 \
    --qsa-indexer-dtype fp8_e4m3 \
    --linear-attn-prefill-backend flashinfer \
    --linear-attn-decode-backend flashinfer \
    --mamba-ssm-dtype bfloat16 \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path /models/Qwen4-35B-A3B-Dflash2 \
    --speculative-dflash-block-size 8 \
    --speculative-draft-kv-cache-dtype bf16 \
    --speculative-use-block-verification \
    --reasoning-parser auto --tool-call-parser auto \
    --enable-metrics
```

The five `--speculative-*` lines are the DFlash2 part. Remove them and you have the plain FP8 serve we used as the control.

**Keep `--speculative-draft-kv-cache-dtype bf16`.** The recipe we were given says CUDA graph capture fails without it. We kept it on every run and did not reproduce the failure ourselves.

Load to healthy takes about 7 minutes. To confirm the draft is engaged, look for these lines in the startup log:

```
Load weight end. ... type=DFlash2DraftModel
DFLASH draft runner ready.
DFLASH aux CUDA graphs captured: bs [...], block 8
```

Two other lines are expected on a GB10 and are not errors: `DFlash2 fused selection disabled: requires SM100`, and a notice that verify falls back to Triton because there is no FlashInfer kernel for it.

## Numbers

Probe: a 1,200-token essay on how heat pumps work, temperature 0.7, thinking on, streamed, one request at a time.

| Configuration | tok/s | Notes |
|---|---|---|
| SGLang FP8, older `qwen4` image (baseline) | 29.2 | |
| SGLang FP8, `dev-cu13`, no draft (control) | 28.6 | 28.7 / 28.4 / 28.7 |
| **SGLang FP8, `dev-cu13` + DFlash2** | **52.2** | 50.9 / 52.0 / 53.6 |

- The control runs the new image without the draft and matches the old baseline, so the gain comes from DFlash2 and not from the newer SGLang.
- The speedup is 1.82× over the control and 1.79× over the baseline.
- The same essay prompt with no token cap ran at 56.2 tok/s (1,940 tokens in 34.7 s) against 28.5 for the control.
- **Accept length was 2.91 on prose** (422 tokens over 145 verify steps, from the native `/generate` endpoint). Across the whole run the server log averaged 2.83, with a range of 1.88–5.85.
- The gain depends on the text. A prompt mixing arithmetic and code ran above 100 tok/s.

DFlash2 costs some capacity at the same `--mem-fraction-static`:

| | DFlash2 | Control |
|---|---|---|
| KV pool (tokens) | 259,456 | 306,112 |
| Max running requests | 13 | 34 |

## Is it lossless?

We saw no loss, but we could not prove it byte for byte.

- **Answers are correct and complete.** Factual and arithmetic checks, a train-timetable problem and Fibonacci(30) gave the same right answers with and without the draft. Long essays finish cleanly.
- **Short answers at temperature 0 are byte-identical** between DFlash2 and the control, reasoning included.
- **Long answers at temperature 0 are not identical, but the control does not match itself either.** This image is not run-to-run repeatable at temperature 0, with or without a draft.

| Common prefix before divergence (chars) | Essay, thinking off | Essay reasoning, thinking on |
|---|---|---|
| Control run 1 vs run 2 | 43 | 88 |
| DFlash2 run 1 vs run 2 | 218 | 88 |
| DFlash2 vs control (4 pairs) | 43–196 | 88–132 |

DFlash2 diverges from the control no earlier than the control diverges from itself. A byte diff therefore cannot separate the draft from the image's own noise.

To check this on your own setup:

1. Run the same temperature-0 prompt twice with the draft and twice without.
2. Measure the common prefix for control vs control first. That is your noise floor.
3. Compare DFlash2 vs control against that floor, not against zero.

We did not read the verification code to confirm exact greedy matching. Tool calling also works: a multi-turn round trip with a chat agent's full tool schema passed, streamed and non-streamed, including an argument-escaping check.

## What didn't work

We tried TensorFold v1.4.2 (CUDA build) before SGLang + DFlash2. All figures use the same probe on the same machine.

| Attempt | tok/s | Verdict |
|---|---|---|
| TensorFold v1.4.2, official FP8 checkpoint | 27.1 | Slower than SGLang's 29.2. The default was 20.9; 27.1 needs `TF_QWEN4_FAST_PROJ=1`. |
| TensorFold v1.4.2, published `TensorFold/Qwen4-35B-A3B-TFQ-4.60` pack (TFP6) | 19.1–19.9 | Slower than FP8. One run reached 24.4 with MTP drafting. |

The TFQ runs shared the machine with an idle SGLang serve, so memory was tight. Treat those figures as a lower bound.

**The 53.3 tok/s headline in the TensorFold changelog is not reproducible from anything published.** The receipt in that PR shows two things you cannot download:

- A self-built **TFQ5** pack with 4-bit dense layers. The published pack is TFP6, and the faster kernels only run on TFQ5. No TFQ5 Qwen4 pack is published.
- A build with `-Dflashnext-qwen4-moe=true`, which is not a default flag.

The `TFQ-Ultra-4.50bpw` repo named in older notes was also renamed and republished as `TFQ-4.60`, and the old pinned revision no longer resolves.

Smaller TensorFold traps, if you go that way anyway:

- It rejects the FP8 repo's `tiktoken.model` on a pinned hash. The pin is for a CRLF copy of the same file.
- The default reply limit is 4,096 tokens including thinking, so hard prompts return empty answers unless you pass `--max-tokens`.
- MTP drafting is refused at launch when free memory is short, and is dropped on any request that resumes from the prompt cache. An agent that resends its system prompt every turn gets the undrafted speed.

## Gotchas

- **One FP8 instance per Spark.** The weights take about 55–56 GB to load, and the whole serve about 77 GB once the KV cache and CUDA graphs are allocated. A second copy for a side-by-side test does not fit in 128 GB. Stop the first serve before starting the second, or the OOM killer will choose for you.
- **Expect an accept length near 3 on prose, not 5.** The draft's model card reports 3.9–5.5 for code and math workloads, with a different target quantisation, on larger hardware. Its own prose figure is 2.8–3.0, which is what we got. If yours is near 1.0, the draft is not working.
- **DFlash2 and MTP do not stack.** DFlash2 uses its own draft model and ignores the checkpoint's MTP head. They are alternative draft sources, and you pick one.
- **No temperature-0 repeatability on `dev-cu13`.** The older `qwen4` image gave byte-identical repeats; this one does not, and a fixed seed does not make temperature-0.7 runs repeat either. Don't build regression tests on exact output.
- **Thinking eats your token budget.** With thinking on, a small `max_tokens` can be spent entirely on reasoning and return empty content.
- **One harmless startup error.** `post-warmup freeze_gc failed` (a 10 s timeout) appeared once with DFlash2. The server came up normally.

## Not tested

Concurrency, vision, long context, parallel tool calls in one turn, and any quality benchmark beyond the handful of prompts described above.
