# Results summary

DiffusionGemma's sampler builds a self-conditioning hint at every denoising step: a full 262,144-token softmax multiplied by the embedding table. The DiffusionGemma paper reports sampling at 24% of a step (1 × H100, FP8, batch size 1) and suggests top-k truncation would help at larger batches. We built that inside vLLM 0.31.0 as a plugin. A fused Triton kernel computes vLLM's exact argmax, sample and entropy plus a streaming top-64 in one pass over the logits, using an online softmax and never writing the full softmax. The hint is then built from those 64 tokens, and an optional exact top-k sampler drops the per-logit random numbers while keeping the same token distribution.

In isolation, on real logits on one A100, the fused kernel is 1.6-2.6× faster than vLLM's sampler, the exact-sampling variant 1.9-5.5× (batch 1 to 64), with about 45× less sampler memory. Inside `vllm serve`, these gains first did not appear: vLLM ran the sampler one request at a time, had a tensor-parallel tile deadlock, copied whole tiles of logits, and our kernel hit a tie-handling worst case. We fixed each of these; the deadlock fix is prepared as an upstream vLLM PR. On our main setting (one A100, FP8 weights), stock vLLM spends 11-16% of each step in sampling, rising with batch size as the paper predicts. With exact top-k, the sampler is 1.9-2.9× faster per request at concurrency 4-16 and its share drops to 5-6%. On the full GSM8K test (1,319 questions), accuracy is unchanged: the paired differences are +0.23 and −0.38 points, not significant, and the data rules out any loss above 1.1 points. A PyTorch-profiler breakdown of each step confirms the 15-16% share for stock. It also shows the saving coming exactly from the removed hint matmul and the cheaper statistics pass, while MoE, attention and norms are unchanged. Over 3 paired repeats of 256 questions each, serving throughput rose 6-10% (top-k hint: +6.4% at concurrency 8, +9.3% at 16). Top-k beat stock in 11 of 12 paired comparisons, and the gain matches what the sampler speed-up and sampling share predict. With the model split across 2 GPUs (bf16) the sampler is still about 1.9× faster, but less than on one GPU, because vLLM already splits the hint matmul across GPUs. Batch size 1 shows no gain yet. GPQA-Diamond is still to run; HumanEval (optional in the proposal) is skipped because scoring it requires executing generated code in a sandbox.

## Sampler kernel in isolation (1 × A100, real logits, ms per call)

| Batch | vLLM | fused top-k | fused + exact top-k sampling |
|---|---|---|---|
| 1 | 2.88 | 1.78 (1.6×) | 1.51 (1.9×) |
| 16 | 43.7 | 19.3 (2.3×) | 9.66 (4.5×) |
| 64 | 196.5 | 76.5 (2.6×) | 35.9 (5.5×) |

## Inside `vllm serve`, 1 × A100 40 GB, FP8 (main setting)

| Concurrency | stock sampling share | stock sampler (ms / request-step) | top-k (ms) | exact top-k (ms) | exact top-k share |
|---|---|---|---|---|---|
| 4 | 11% | 2.98 | 1.77 (1.7×) | 1.54 (1.9×) | 6% |
| 8 | 13% | 3.09 | 1.59 (1.9×) | 1.14 (2.7×) | 5% |
| 16 | 16% | 3.79 | 1.82 (2.1×) | 1.31 (2.9×) | 6% |

## End-to-end throughput, 1 × A100 FP8 (3 repeats × 256 questions, ratio to stock within each repeat)

| Config | c = 8: mean (min-max) | c = 16: mean (min-max) |
|---|---|---|
| stock (tok/s) | 775 ± 30 | 786 ± 20 |
| top-k hint | **+6.4%** (+4.1 to +9.3) | **+9.3%** (+8.3 to +9.9) |
| exact top-k | **+10.2%** (+6.1 to +15.3) | +5.0% (−6.6 to +11.9); median +9.7%* |
| expected from share × sampler speed-up | +7.6% / +9.8% (top-k / exact) | +9.4% / +11.9% |

\* One run slowed by machine contention: its sampler time was normal, but its forward pass ran 20% slower.

## Per-step GPU time, PyTorch profiler (1 × A100 FP8, concurrency 16, mean of 2 runs)

| ms per engine step | stock | exact top-k |
|---|---|---|
| dense matmuls (incl. stock's hint matmul) | 80.3 | 66.7 |
| sampler statistics pass | 11.2 | 4.0 |
| MoE / attention / norms | 64.1 / 21.5 / 17.4 | 63.8 / 21.5 / 16.3 |
| total GPU kernel time | 200.5 | 179.6 |
| sampler share of GPU time | 15.4% | 8.5% |
| GPU time per request-step | 24.0 | 20.2 (−16%) |

## What each in-server fix contributed (exact top-k, sampler ms / request-step, 2 GPUs bf16)

| Stage | c = 8 | c = 16 | c = 32 | Change |
|---|---|---|---|---|
| stock vLLM | 2.57 | 2.66 | 2.64 | n/a |
| + batching (one tile) | 1.07 | 3.34 | 3.29 | Requests per tile 1 → 6-9; regressed at c ≥ 16 |
| + top-k tie fix | 1.10 | 1.82 | 1.58 | Statistics kernel 2.4 → 1.0 ms at c ≥ 16 |
| + no-copy tiles | 1.26 | 1.40 | 1.40 | Peak memory 2.8 → 0.5 GB; no out-of-memory on 1 GPU |

## Accuracy, full GSM8K test (1,319 questions, 1 × A100 FP8, paired)

| Config | Accuracy | Difference vs stock (95% range) | p |
|---|---|---|---|
| stock | 95.83% | n/a | n/a |
| top-k hint | 96.06% | +0.23 (−0.60 to +1.06) | 0.72 |
| exact top-k | 95.45% | −0.38 (−1.09 to +0.33) | 0.41 |
| paper (thinking mode) | 96.3% | n/a | n/a |

Details and all intermediate numbers: [FINAL_REPORT.md](FINAL_REPORT.md). Corrections along the way: [ISSUES_AND_FIXES.md](ISSUES_AND_FIXES.md).
