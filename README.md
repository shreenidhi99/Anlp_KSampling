The notebooks at a glance (01-11, then the final vLLM experiments)
#	Notebook	Needs the model?	GPU	Answers
01	topk sampling harness	No	1 GPU (T4 or better)	Is sampling expensive, and does top-k fix it?
02	diffusers smoke test	Yes (bf16, multi-GPU split)	2+ A100s	Does the model run, and does my scheduler reproduce the stock decisions?
03	certified topk sampler	No	1 GPU	Does the certified method give identical decisions?
04	bf16 two gpu split	Yes (bf16)	2+ A100s	Does certification hold on real, unquantized logits, and is accuracy unchanged?
05	single gpu speed tests	(superseded by 08)	-	The model does not fit on one 40 GB A100 (experts are not quantized by bitsandbytes)
06	vllm tensor parallel sweep	Yes (bf16)	2 A100s	Where does AR overtake diffusion in real serving?
07	certified full pipeline	Yes (bf16)	2+ A100s	Commit, stop and self-conditioning patched inside the real diffusers pipeline: exactness (shadow test) and GSM8K
08	sampler microbenchmark	No (logits + embedding table)	1 A100	vLLM's fused sampler with the full self-conditioning hint vs. a top-k hint: time and memory vs. batch size
09	vllm end to end	Yes (bf16, vLLM tensor parallel 2 or 4)	2 or 4 A100s	DiffusionGemma served by vLLM, stock vs. top-k self-conditioning (via dg_topk_plugin): throughput, latency, accuracy and peak memory; includes sampler timing and can retain a final stock server until kernel shutdown
09a	plugin smoke test	No (logits + embedding table)	1 GPU (~5 GB)	The dg_topk plugin inside the installed vLLM: loads via vLLM's plugin loader, identical decisions to vLLM's functions, hint within ~0.1%, constrained steps
10	10_probing (profiling)	Parts A/B no; Part C yes (FP8)	1 GPU each	Nsight Compute on the sampler kernels, a noise ablation (random numbers vs logarithms), and (Part C) vLLM's built-in PyTorch profiler on 1 A100 FP8: GPU time per engine step by kernel category, stock vs exact top-k. 10_probing_partC_only.ipynb is the same Part C without A/B
11	vla_roll_outs	Yes (DiffusionGemma bf16; Qwen smoke test)	1 idle GPU, then 2 idle A100s	Waits for an idle GPU for a 10-question smoke test, then two idle GPUs for a 200-question DiffusionGemma GSM8K rollout; keeps the final server loaded until kernel shutdown
09 (VLA)	VLA.ipynb, vla_fixed (09b), vla_fixed2 (09c), vla_passes (09d)	Yes (bf16)	2 or 4 A100s	Earlier vLLM sweeps: crash fixes, tile-deadlock diagnosis and the confirming no-fix run (09c phase C), sampler diagnostics. Superseded by the notebooks below; 09d was never run
12	diagnostics	Yes (bf16, tensor parallel 2)	2 A100s on one socket	Inside vllm serve: sampler GPU time per request-step (CUDA events), requests per tile, sampling share, stock vs stock_cached vs top-k (one tile, tuned kernel, no-copy tiles) at concurrency 1-32
13	single_camera_test	Yes (FP8, 1 GPU)	1 A100	The same measurements on the main setting (1 A100, FP8 weights) at concurrency 1-16: sampler 1.9-2.9x faster, sampling share 11-16% -> 5-6%
14	final_accuracy_test	Yes (FP8, 1 GPU)	1 A100	Full GSM8K test (1,319 questions) for stock, top-k and exact top-k, answers saved per question, paired McNemar comparison
15	repeats	Yes (FP8, 1 GPU)	1 A100	End-to-end throughput with error bars: 3 repeats x 256 questions at concurrency 8 and 16, ratio to stock paired within each repeat
16	lift (GPQA-Diamond)	Yes (FP8, 1 GPU)	1 A100	198 questions x 3 samples per config, options shuffled once per question, paired bootstrap comparison; thinking mode off by default (switch THINKING). Keeping the hint's tail (DG_TOPK_SC_TAIL=mean) brings top-k back to stock accuracy (65.3% vs 65.0%)
17	repeats_tail	Yes (FP8, 1 GPU)	1 A100	Same design as 15 with the tail-kept hint added (topk64_mean, topk64_exact_mean): throughput vs stock and denoising steps per 256 output tokens, to check whether keeping the tail costs extra passes

GPQA-Diamond results (notebook 16, lift; 2026-11-29)

Setup: 198 questions x 3 samples = 594 answers per config, 1 A100, FP8 weights, thinking mode off, 2,048-token answer limit, concurrency 16. Output: runs/gpqa_diamond_fp8_1gpu/answers.csv and stats/<config>/stats_rank0.json.

| Config | Hint tail | Accuracy | Cut off at 2,048 tokens | Accuracy on the 543 answers all configs finished | Paired vs stock (stock-only right / config-only right, McNemar p) | Sampler ms per request-step | Denoising steps per 256 tokens (vLLM counters) |
|---|---|---|---|---|---|---|---|
| stock | full softmax | 65.0% | 3 | 64.3% | - | 3.34 | 14.96 |
| topk64_all | renorm | 62.0% | 24 | 64.1% | 66 / 48, p = 0.11 | 1.86 (1.8x) | 16.27 |
| topk64_exact_all | renorm | 62.5% | 28 | 64.6% | 57 / 42, p = 0.16 | 1.44 (2.3x) | 15.97 |
| topk64_mean | mean | 65.3% | 4 | 65.0% | 47 / 49, p = 0.92 | 1.99 (1.7x) | 15.34 |
| topk64_exact_mean | mean | 65.3% | 6 | 65.2% | 42 / 44, p = 0.91 | 1.62 (2.1x) | 15.04 |

What the hint tail means: the self-conditioning hint is the probability-weighted average of token embeddings. Top-k uses only the 64 most likely tokens, which leaves the rest of the probability (the tail) to handle:
- renorm: the tail mass is given to the top 64 (each weight divided by their sum). The hint looks more confident than the model was.
- mean: the top 64 keep their true weights and the tail mass is spread evenly over the other V - 64 embeddings, using a cached sum of the whole embedding table minus the 64 chosen rows (dg_topk_plugin/__init__.py, tail == "mean"). Cost: about 0.15 ms per request-step.

Findings:
- With renorm, the accuracy gap to stock (about 3 points) comes from answers that never stop (24-28 cut-offs vs 3); on answers that finish, accuracy is the same.
- Keeping the tail (mean) removes the runaway answers (4-6 cut-offs) and matches stock accuracy, with an even paired split (p > 0.9). The sampler is still 1.7-2.1x faster than stock.
- Correction (2026-11-29): an earlier estimate said the mean configs take about 25% more denoising steps. That estimate divided the plugin's step counter by the output tokens in answers.csv, but the mean servers also served the interrupted first lift attempt. vLLM's own counters (committed tokens and denoising steps in the server logs) give 14.96 steps per 256 tokens for stock, 16.27 / 15.97 for renorm and 15.34 / 15.04 for mean: keeping the tail costs no extra steps. Throughput is in the repeats_tail section below.

Throughput with the tail-kept hint (notebook 17, repeats_tail; 2026-11-29)

Setup: same as notebook 15: 1 A100, FP8, GSM8K, 3 repeats x 256 different questions, concurrency 8 and 16, config order rotated, fresh server per (repeat, config). Output: runs/throughput_repeats_tail_fp8_1gpu/runs.csv. The repeat-2 stock server failed to start (another job took the GPU: 22 of 39.5 GiB free), so ratios below are paired over repeats 0 and 1; rerunning the run cell fills in that one run.

| Config | Hint tail | tok/s c=8 | tok/s c=16 | vs stock c=8 (r0, r1) | vs stock c=16 (r0, r1) | Sampler ms per request-step (c=16) | Steps per 256 tokens (c=16) |
|---|---|---|---|---|---|---|---|
| stock | full | 789 | 796 | - | - | 3.85 | 13.48 |
| topk64_all | renorm | 835 | 862 | +6.4% (+7.2, +5.5) | +8.0% (+7.0, +8.9) | 1.76 (2.2x) | 13.38 |
| topk64_exact_all | renorm | 844 | 877 | +8.6% (+8.1, +9.0) | +9.8% (+7.4, +12.2) | 1.29 (3.0x) | 13.40 |
| topk64_mean | mean | 832 | 837 | +6.9% (+9.6, +4.2) | +6.4% (+7.1, +5.7) | 1.96 (2.0x) | 13.54 |
| topk64_exact_mean | mean | 851 | 867 | +6.4% (+9.2, +3.6) | +8.3% (+10.0, +6.6) | 1.49 (2.6x) | 13.40 |

Accuracy (pooled, GSM8K): stock 96.0% (1,024 answers), topk64_all 96.2%, topk64_exact_all 96.3%, topk64_mean 96.6%, topk64_exact_mean 96.3% (1,536 answers each).

Findings:
- Keeping the tail costs no extra denoising steps (13.4-13.5 per 256 tokens for every config, within 1% of stock).
- The tail-kept exact top-k keeps the throughput gain: +6-8% over stock, against +9-10% for exact top-k with renorm. The difference is the extra ~0.2 ms of the tail term (sampler 1.49 vs 1.29 ms) and run-to-run noise (2 paired repeats).
- With the GPQA result, exact top-k with the tail kept (topk64_exact_mean) is the recommended setting: stock accuracy on GSM8K and GPQA, 2.1-2.6x faster sampler, +6-8% throughput.

01: topk sampling harness

Input: synthetic logits with DiffusionGemma’s shape (batch × 256 × 262,144).
Does: implements the full sampler, an optimized full sampler (version B), and several top-k variants. It then:

times each one vs. batch size, with memory
checks whether top-k variants make the same commit and stop decisions
runs the full sampler loop (Algorithm 1) with a toy model, showing that plain top-k stops too early
Output: time and memory table vs. batch size (H1); decision-agreement table (H2, synthetic).
02: diffusers smoke test

Input: the real model, 4-bit, through the diffusers pipeline.
Does:

loads the model and generates one answer
records per-step logits and the exact temperature schedule
swaps in your scheduler and checks that its commits match the stock scheduler’s exactly (gate 1)
runs a 20-question GSM8K comparison
prints where the self-conditioning and stopping code live, which is what you patch next
Output: pass/fail on gate 1, saved logits, first accuracy numbers.
03: certified topk sampler

Input: synthetic logits, plus a replay cell for real ones.
Does: implements your method (entropy ranges, certified commits and stopping, fallback for loose slots) and:

asserts zero decision mismatches against the full sampler across many cases
reports how many slots needed the full-vocabulary fallback (the refinement rate)
checks the self-conditioning error bound
tests the optional exact-sampling branch
Output: proof that certification works (H4, synthetic), refinement rates.
04: bf16 two gpu split

Input: the real model in bf16, split across both GPUs. Slower than one GPU, so it’s not used for speed.
Does: during real generation on math, code, and chat prompts, checks the certified sampler on every denoising step for several k values, then runs GSM8K with stock, certified, and plain top-k.
Output: mismatch counts (must be 0), real refinement rates by step and task (H4), the unquantized accuracy baseline (H2).

05: single gpu speed tests

Input: the real model, quantized, pinned to one GPU.
Does:

Part A: takes real logits from a generation, scales them to batch 1–32, and times the scheduler and the self-conditioning mix separately: full vs. top-k.
Part B: end-to-end generation vs. batch size, stock vs. certified scheduler.
Output: speed and memory savings on real data (H1). Part B is the baseline to rerun after the self-conditioning patch.
06: vllm tensor parallel sweep

Input: stock DiffusionGemma and Gemma 4 AR in vLLM, each split across both GPUs.
Does: measures throughput at batch sizes 1–64 for both models, and optionally records a profiler trace of DiffusionGemma.
Output: the crossover plot (H3 baseline); the share of each step spent on sampling inside vLLM.

dg_sampling

The shared sampler code (certified decisions, top-k mix, the drop-in scheduler, helpers). Notebooks 04 and 05 write it to disk automatically.

How they fit together
01, 03  → method works (synthetic)
02      → model runs, scheduler is correct (gate 1)
04      → method works on real logits; accuracy unchanged
05      → method is faster on real data
06      → where it matters in real serving
Issues log

Problems found while running the notebooks, newest last. Each entry: what happened, the cause, the fix, and what still needs doing.

1. Notebook 02/04: model does not fit on the GPUs as written (2026-11-15)
   - Symptom: Notebook 04 hard-codes two GPUs with 37 GiB each, but on the shared 8 x A100 40GB box no GPU had more than ~14 GB free; ~52 GB of bf16 weights need 4-5 GPUs there.
   - Fix: both notebooks now start with a GPU-selection cell that sets CUDA_VISIBLE_DEVICES before torch is imported (auto-picks the N_GPUS GPUs with the most free memory, or MANUAL_GPUS), and size max_memory from each GPU's real free memory minus 4 GB headroom.
   - Note: setting CUDA_VISIBLE_DEVICES after CUDA has started in a kernel does nothing; restart the kernel first. Free memory changes as other users' jobs grow; raise N_GPUS if loading fails with an offload error.

2. Notebook 02: Colab-only code (2026-11-15)
   - Symptom: the logits-saving cell mounted Google Drive (google.colab), which crashes outside Colab.
   - Fix: USE_DRIVE = False by default; logits go to ./logits.

3. Notebook 02: GSM8K too small to compare variants (2026-11-15)
   - Change: N_GSM = 250 (was 20). Results are appended per problem to ./runs/nb02/gsm8k_250.csv and the cell resumes from it after an interruption.
   - Caveat: scoring takes the last number in the answer and compares strings, so "18.0" vs "18" or a trailing number counts as wrong. Same for all variants, so comparisons are fair; absolute accuracy may read low.

4. Notebook 04/05: certified sampler made wrong commit decisions (2026-11-15)
   - Symptom: Notebook 04 run reported 8 of 400 step checks with commit_mismatch = 1 (k=64: 4/100, k=256: 2/100, k=1024: 2/100, k=16: 0/100; stop mismatches 0/400). Mismatches must be 0.
   - Cause: topk_stats in dg_sampling.py computed the bounds in float32 with (a) the normalizer lse unshifted (large values lose ~1e-6) and (b) tail mass m = 1 - sum(p) (catastrophic cancellation when m is ~1e-7). The resulting [lo, hi] did not contain the true entropy: on the 6 saved logits steps, 77-256 of 256 slots violated the bounds at every k. A mismatch appears only when such a slot sits at the commit threshold, hence the low rate. Notebook 03 had already been fixed for this (commit 6e21297) but the fix was never copied into the %%writefile dg_sampling.py cell of Notebooks 04 and 05.
   - Fix: ported Notebook 03's topk_stats (normalizer shifted by the row max, m = -expm1(logsumexp(lp)), [lo, hi] widened by NUM_EPS) into both %%writefile cells.
   - Margin choice: on the saved logits, NUM_EPS = 2e-4 (Notebook 03's value) gives 0 violations but refines ~47% of slots, because the commit rule sums 256 per-slot margins against a 0.1 budget. 2e-5 gives 0 violations and ~10% refined; 5e-6 and smaller already violate. Set to 2e-5. This is validated on only 6 steps of one prompt; the Notebook 04 rerun checks it on every step of 9 prompts.
   - Old results invalid: runs/nb04/certified_real_bf16.csv, refinement_by_step.png and the "certified k64" rows of gsm8k_bf16.csv were produced with the broken bounds. Rerun Notebook 04 from section 5.
   - Open: even after the shift, float32 leaves ~5e-6 of error (and exact_entropy, the reference, is itself float32). Computing the top-k entropy terms and the reference in float64 may allow a much smaller margin and bring refinement back toward ~1%.
   - Also affected: Notebook 02 has its own inline copy of topk_stats (section 5) with the same float32 bug. Its GSM8K-250 run (runs/nb02/gsm8k_250.csv, finished 2026-11-15) gave stock 96.8%, certified k64 96.4%, topk64 renorm 94.4%; the certified k64 row used the broken bounds. stock and topk64 renorm rows are unaffected. Notebook 02's copy is not yet fixed.

5. Notebook 04: load failed with ValueError in accelerate_dispatch (2026-11-15)
   - Symptom: with N_GPUS = 6 and HEADROOM_GB = 4, max_memory summed to 61 GiB, weights loaded, then from_pretrained raised ValueError while dispatching.
   - Cause: not enough GPU budget. The loaded model takes ~54 GB (Notebook 02's run used ~54 GB), and device_map='auto' places whole decoder layers (~1.5 GB each with experts), so each GPU can waste up to a layer at its budget edge; the overflow went to CPU/disk offload, which the dispatch step rejects.
   - Fix: restart the kernel (the failed load keeps holding GPU memory), then N_GPUS = 7 and HEADROOM_GB = 3. Aim for a max_memory total of ~70 GiB or more.
   - Rerun result (2026-11-15, NUM_EPS = 2e-5, 7 GPUs): 0/400 commit and 0/400 stop mismatches at every k. Refinement ~10% of slots at every k (k=16: 10.8%, k=64/256/1024: 10.0%), flat in k, so it is set by the eps margin rather than the tail mass; reducing it needs the float64 route above. GSM8K-30: stock 96.7%, certified k64 96.7%, topk64 renorm 93.3%.

6. dg_certified.py (notebook 07): same float32 bounds bug (2026-11-15)
   - Found after pulling commit c275708. Its topk_stats still uses the unshifted lse and m = 1 - sum(p), with a pad of 1e-7 + 1e-6 * hi.
   - On the 6 saved logits steps (runs/nb04/step_*.pt), 515-802 of 1536 slots fall outside [lo, hi] (k=16: 515, k=64: 583, k=256: 671, k=1024: 802). The fixed dg_sampling.topk_stats gives 0. Expect non-zero decision mismatches from notebook 07 until it is fixed.
   - Not yet fixed. Port the shifted normalizer and expm1 tail mass; the pad then needs to be about 2e-5 absolute (5e-6 still violated in issue 4's test).
   - Fixed (2026-11-16): topk_stats now computes lse, the top-k terms and the tail mass in float64 (m = -expm1(logsumexp(top-k log-probs))). The pad depends on the reference (dc.PADS): 'stock' = 2e-5 (matches the float32 stock decisions; the stock entropy itself carries ~1e-5 of float32 rounding because logits / T reach ~75), 'exact' = 1e-9 (matches float64 entropies). Notebook 07 has a pad-check cell (dc.pad_sweep on runs/nb04/step_*.pt) to confirm 0 violations before Test B.
   - The 2026-11-16 notebook 07 run (commit 2e1fc06) used the unfixed file: its GSM8K accuracy/steps are usable, its Test B mismatch counts are not. Rerun the pad check and Test B.

7. Notebook 07 checks: ties, argmax and self-conditioning bound (2026-11-16)
   - The LM head runs in bf16, so exactly equal logits and entropies are common. torch.topk orders ties arbitrarily while torch.argmax takes the lowest index; the certified stop now breaks ties like argmax (this caused the sh_argmax_mismatch counts at k=16). The stock commit sort is not stable either: Test B now reports sh_commit_mismatch_ties (mismatches where the differing slots have identical stock entropy, i.e. both choices follow the rule).
   - Test B also reports mismatches against float64 entropies (sh_commit_mismatch_exact, sh_stop_mismatch_exact).
   - sh_sc_bound_violations counted thousands of slots because the stock self-conditioning reference is itself bf16-rounded (~0.2% relative error even when the tail is empty); the check now allows 1% of the reference norm.
   - Test A: on the code and chat prompts the original pipeline does not reproduce itself with the same seed (GPU non-determinism across 4 GPUs), so only the math prompt is a valid check. Open: deterministic mode or a step-level replay test.

8. Notebook 02: certified GSM8K-250 row still from buggy bounds (open)
   - Its inline topk_stats was never fixed (issue 4). Use notebook 07 for the certified GSM8K numbers instead.

9. Fixes across notebooks (2026-11-23)
   - Notebook 02: its inline topk_stats now uses the float64 bounds and the 2e-5 pad (issue 4). Its certified GSM8K-250 row predates this; rerun it or use notebook 07.
   - Notebook 05: marked superseded; speed is measured in notebook 08.
   - Notebook 07: (a) DETERMINISTIC switch (CUBLAS_WORKSPACE_CONFIG + torch.use_deterministic_algorithms(warn_only=True)) so Test A can compare runs token by token; (b) the GSM8K table now records peak_extra_gb, the memory generation adds on top of the loaded model per GPU (peak_gb only showed the model weights, identical for every config).
   - Open: the certified sampler in dg_certified.py loops over sequences in Python with small GPU syncs; fine for correctness at batch 1, but it must be vectorized before any batched timing. Notebook 08 times the top-k self-conditioning path, which has no such loop.

10. vLLM and SGLang already fuse most of the sampler (2026-11-23)
   - vLLM's DiffusionGemma sampler (vllm/model_executor/models/diffusion_gemma_sampler.py) reads each logits row once in a Triton kernel (argmax, Gumbel sample, exact entropy), fuses the commit/stop logic into a second kernel, and tiles requests to fit memory. SGLang (python/sglang/srt/dllm/algorithm/gemma4_renoise.py) uses torch.compile for the statistics and one host sync per step.
   - Both still write the full softmax and run the full self-conditioning matmul (256 x 262,144 x 2,816 per sequence per step). Notebook 08 measures what a top-k hint saves against vLLM's path; that saving, not the certified commit/stop, is the main remaining opportunity in an optimized engine.

Profiling needs (notebook 10)

What each part needs, and what to ask for on a shared machine:

| Part | Tool | Needs | If it is missing |
|---|---|---|---|
| A: kernel profile | Nsight Compute (`ncu`, ships with the CUDA toolkit, e.g. `/usr/local/cuda/bin/ncu`) | 1 GPU with ~4 GB free; **permission to read GPU performance counters** | `ERR_NVGPUCTRPERM` means counters are admin-only. Ask the admin to set the NVIDIA driver option `NVreg_RestrictProfilingToAdminUsers=0` (or run `ncu` with sudo). Otherwise rely on Part B |
| B: noise ablation | none (CUDA-event timing in `profile_kernels.py --ablation`) | 1 GPU with ~4 GB free | always runs |
| C: step breakdown in vLLM | vLLM's built-in PyTorch profiler (`--profiler-config`, `/start_profile`, `/stop_profile`) | `.venv-vllm` with the plugin; 2 GPUs with ~36 GB free each; ~1-3 GB disk per trace in `runs/nb10/` | if this vLLM version names the flag differently: `vllm serve --help \| grep -i profil` |

Optional: Nsight Systems (`nsys`) for timeline views of a whole vLLM run (`nsys profile -o run vllm serve ...`); not required by the notebooks. Traces from Part C open in Perfetto (ui.perfetto.dev) or TensorBoard.

Quick checks before running:

```bash
ncu --version                                   # Nsight Compute present?
nvidia-smi --query-gpu=index,memory.free --format=csv
ls runs/nb04/step_*.pt                          # saved logits (Parts A/B, notebook 09a)
```
