# Top-k self-conditioning for DiffusionGemma: final report working notes

This document follows the path that produced the final results, from the method to the in-server measurements. It explains what we changed and how much each change helped. Corrections and dead ends are in [ISSUES_AND_FIXES.md](ISSUES_AND_FIXES.md); the short summary is in [RESULTS.md](RESULTS.md).

**Main setting:** DiffusionGemma 26B-A4B with **FP8 weights** on **one A100 40 GB**, served by **vLLM 0.31.0**. This is the closest we can get to the paper's one-H100, FP8 setup. Results for bf16 with the model split across 2 GPUs are secondary.

---

## 1. The problem

DiffusionGemma ([tech report](https://arxiv.org/abs/2608.00146)) generates text in **canvases of 256 positions**. A canvas is denoised in about 12-14 steps; we measured 13-14 model passes per request. At every step the sampler does the following for each position:

1. reads that position's logits over the full **262,144-token vocabulary**;
2. computes argmax, a Gumbel-max sample and the **entropy** (these drive which tokens are committed and when to stop: entropy budget 0.1, stop at mean entropy 0.005, temperature 0.8 → 0.4);
3. builds the **self-conditioning hint** for the next step: `hint = softmax(logits / T) @ E`, where `E` is the 262,144 × 2,816 embedding table.

Step 3 is a full-vocabulary softmax plus a 256 × 262,144 × 2,816 matmul per request per step. Its temporary memory grows with batch size: vLLM budgets several fp32 [256 × 262,144] copies per request, 268 MB each.

**What the paper reports (Sec. 6, Fig. 11):** on 1 × H100, FP8, batch size 1, sampling takes **3.06 ms of a 12.63 ms step (about 24%)**. The paper also says that sampling "has not been tuned to scale with batch size" and that top-k truncation "is expected to yield significant throughput gains at higher batch sizes with negligible impact on output quality". Nobody had measured this; that is what we test.

**Our idea:** almost all the probability sits in the top few tokens. Build the hint from the **top k = 64 tokens** only, renormalized, and never create the full softmax. Two variants:

| Variant | What changes | Effect on outputs |
|---|---|---|
| `topk64` (hint only) | Self-conditioning hint built from the top 64 tokens | Commit/stop decisions and sampling identical to vLLM (same random numbers); only the hint is approximate |
| `topk64_exact` | Also samples from the top 64, drawing from the tail with probability = tail mass | Same token **distribution** as stock (different random numbers); argmax and entropies still identical |

---

## 2. Path 1: the Hugging Face / diffusers pipeline (notebooks 01-07)

**What we did:**
- **Prototype on synthetic logits** (01, 03).
  - Implemented the full sampler and top-k variants, and showed that **plain top-k stops too early** when it is also used for the stop decision.
  - Introduced the **certified** variant: entropy bounds computed from the top-k plus a bound on the tail, a commit or stop made only when the bounds prove it matches the full-vocabulary decision, and a full-vocabulary fallback for uncertain positions.
- **Checks on real logits** (04: bf16 model split over 7 GPUs, 9 prompts covering math, code and chat).
  - **0 / 400 commit mismatches and 0 / 400 stop mismatches** at k = 16, 64, 256 and 1024.
  - About **10% of positions** needed the full-vocabulary fallback, independent of k. That rate is set by the float precision of the bounds (padding 2e-5), not by the tail.
- **Patched into the real diffusers pipeline** (07): commit, stop and self-conditioning, run on GSM8K.

**Accuracy on the diffusers path:**

| Run | Questions | stock | certified, full hint | certified, top-k hint (renorm) | naive top-k (renorm) | no self-conditioning (z = 0) |
|---|---|---|---|---|---|---|
| 02 | 250 | 96.8% | 96.4%* | n/a | 94.4% | n/a |
| 04 (bf16) | 30 | 96.7% | 96.7% | n/a | 93.3% | n/a |
| 07 (k = 64) | 50 | 98% | 100% | 98% | 98% | **78%, with 53.8 steps instead of about 11** |

\* This row was computed with the float32 bounds bug (see ISSUES_AND_FIXES.md, issue 4).

**What the diffusers path showed:**
- The method is **correct**: certified decisions matched stock exactly.
- Accuracy is **preserved** within the noise of these sample sizes.
- **Self-conditioning is essential.** Without it accuracy drops 20 points and the model needs about 5× more steps. So the hint has to be kept, and made cheaper.
- The top-k hint's relative error against the full hint is **0.2-0.4% at k = 64** (07) and about 0.1% against vLLM's hint (09a).

**What it did not show: speed.** The certified sampler loops over sequences in Python with small GPU syncs. That was fine for checking correctness, but useless for timing. We also found that **vLLM already fuses most of the sampler** (one Triton pass for argmax, sample and entropy). The certified commit/stop therefore had little left to save in a real engine; the remaining cost was the **softmax write and the hint matmul**. From notebook 08 on, we worked inside vLLM with top-k for the hint (and optionally for sampling). The certified method stays as the exact-decisions result.

---

## 3. Path 2: the sampler kernel (notebook 08, one A100, no model)

Notebook 08 times vLLM's sampler against ours on **real logits** saved from notebook 04 (6 denoising steps of one math prompt, cycled to batch size B) and the real embedding table.

### 3.1 Where vLLM's sampler time goes (B = 16)

| Part | ms |
|---|---|
| statistics pass (argmax, Gumbel sample, entropy) | 13.5 |
| writing the bf16 softmax | 2.7 |
| hint matmul (softmax @ E) | 27.0 |
| **total** | **43.7** |

Using `torch.topk` as a separate pass was barely faster (1.0× at small batch, 1.2× at B = 64). The extra pass over 262k logits cost about as much as the matmul it removed. That is why we wrote a **fused Triton kernel**.

### 3.2 The fused kernel (`dg_topk_plugin/kernel.py`, `_row_stats_topk_kernel`)

One Triton program per row (one canvas position). It streams the 262,144 logits once, in blocks:

- **Online softmax:** it keeps a running maximum `m`, a running normalizer `z = Σ exp((x − m)/T)` and a running `s = Σ exp((x − m)/T)·(x − m)/T`. When a block raises the maximum, the old sums are rescaled (`alpha = exp((m_old − m_new)/T)`). At the end, entropy = `log z − s/z`, exact, with no second pass and no softmax written to memory. This is vLLM's own statistics code, copied (Apache-2.0) with the same random-number scheme, so argmax, samples and entropies are **bit-identical** to vLLM's kernel.
- **Streaming top-k:** it keeps a running list of the 64 best logits as int64 keys: `(order-preserving float bits << 32) | (0xFFFFFFFF − index)`, so larger key = larger logit, with ties going to the lower index like argmax. A block is searched only if its maximum **beats** the current 64th best. After the first few blocks that is rare: about K·(1 + ln(V / BLOCK)) insertions per row.
- **Exact top-k probabilities** at the end: `p_i = exp((x_i − m)/T) / z`, using the full-row normalizer, so they are exact probabilities, not just the top-k renormalized among themselves.
- **Hint:** `F.embedding_bag` over the 64 rows of `E`, weighted by the renormalized top-k probabilities. Under tensor parallelism each GPU uses its own vocabulary slice, followed by one all-reduce, as in vLLM.
- **Exact top-k sampling** (`topk64_exact`): the per-logit Gumbel noise is dropped from the pass. With probability 1 − tail mass, a token is drawn among the top 64 in proportion to their probabilities. Otherwise it is drawn from the full row with the top 64 masked out. Tail mass = `−expm1(logsumexp(log p_topk))` stays accurate even when it is tiny. The result is the same token distribution as `softmax(logits/T)`.
- **Tuned launch settings** (`DG_TOPK_TUNED`): block size and warp count chosen per row count on A100 with real logits.

Removing the per-logit random numbers matters most. vLLM's statistics pass reaches only **313 GB/s** of the A100's ~1,555 GB/s, because it draws a random number and takes two logarithms for every logit. Without them the pass reaches **1,432 GB/s**.

### 3.3 Kernel-level speed-up (one A100, ms per sampler call)

| B (sequences) | vLLM | fused top-k (`topk64`) | fused + exact top-k sampling (`topk64_exact`) | sampler memory: vLLM vs ours |
|---|---|---|---|---|
| 1 | 2.88 | 1.78 (1.6×) | 1.51 (**1.9×**) | 0.13 vs 0.003 GB |
| 4 | 11.1 | 5.37 (2.1×) | 3.09 (**3.6×**) | 0.51 vs 0.012 GB |
| 16 | 43.7 | 19.3 (2.3×) | 9.66 (**4.5×**) | 2.04 vs 0.046 GB |
| 64 | 196.5 | 76.5 (2.6×) | 35.9 (**5.5×**) | 8.17 vs 0.18 GB |

Checks:
- argmax and sample identical to vLLM's kernel;
- top-k sets identical to `torch.topk` (100% of rows after the tie fix, see 4.4);
- the exact sampler's empirical token frequencies match the true distribution as closely as `torch.multinomial` does.

Caveat: one prompt, early steps only. The in-server runs (Section 4) use real traffic and cover this gap for timing.

---

## 4. Path 3: inside `vllm serve` (notebooks 09-09c, diagnostics, single_camera_test)

### 4.1 The plugin (`dg_topk_plugin/`, loaded by vLLM's plugin system)

All options are off unless their environment variable is set.

| Option | What it does | Why |
|---|---|---|
| `DG_TOPK_SC_K=64`, `DG_TOPK_SC_TAIL=renorm` | Replaces vLLM's statistics + softmax + hint matmul with the fused top-k kernel and the k-row hint | The method |
| `DG_TOPK_SAMPLE=topk_exact` | Exact top-k sampling (no per-logit random numbers) | Fastest variant |
| `DG_TOPK_TUNED=1` | Tuned block size and warp count | 1.3-2× faster kernel than the default launch |
| `DG_TP_SAFE_TILES=1` | All GPUs size sampler tiles from the **minimum** free memory | Fixes a vLLM deadlock (4.3) |
| `DG_TILE_ALL=1` | Top-k: one tile holds every request of a step | vLLM sized tiles to ~1 request (4.2) |
| `DG_TILE_CONTIG=1` | Tiles cut only along runs of adjacent, full-width requests | Avoids vLLM copying the whole tile's logits (4.5) |
| `DG_TILE_CACHED=1` | Stock baseline that also counts PyTorch's cached memory as free | A fair "stock's best case" (`stock_cached`) |
| `DG_STATS_DIR`, `DG_STATS_EVENTS=1` | Per-GPU counters and CUDA-event timers (no GPU syncs) | The measurements below |

### 4.2 Change 1: let the sampler batch (`DG_TILE_ALL`)

vLLM processes the sampler in **tiles** sized by `free memory × 0.5 / (3 fp32 [256 × 262,144] copies per request)`. Inside a running server `cudaMemGetInfo` reports about 0.5 GB free (PyTorch's cache is not counted). So **every tile held 1.00 request** in every configuration, and the sampler never ran batched, which is exactly where top-k's advantage comes from. Top-k has no [rows × vocab] softmax, so it can put every request of a step in one tile. **Requests per tile went from 1.0 to 6-9.**

### 4.3 Change 2: fix vLLM's tensor-parallel tile deadlock (`DG_TP_SAFE_TILES`, upstream PR prepared)

Each GPU computes the tile size from **its own** free memory, but every tile ends in an **all-reduce** (each GPU holds a vocabulary slice of `E`, and the hint's partial sums must be added). When free memory differs between GPUs, they cut different numbers of tiles, issue different numbers of all-reduces, and the server **hangs**, possibly after a few steps of silently mismatched sums. We confirmed it on 4 GPUs without the fix: GPU 0 cut 1704 tiles while GPUs 1-3 cut 1698 for the same 1703 request-steps, and all four workers were stuck inside the tile loop. The fix takes the MIN of free memory across GPUs, one tiny CPU all-reduce per step. With it there were zero hangs and identical tile counts in every run. The bug is still on vLLM main, and a fix branch with a 2-GPU regression test is ready.

### 4.4 Change 3: tie-break in the streaming top-k (kernel fix)

The first version broke ties toward the **higher** index. vLLM fills padding positions (short canvases) with **all-zero rows**: 262,144 equal values. With that tie-break, every later block beat the current 64th best, so the kernel rebuilt its list in **every block**, its worst case. Real rows also have many exact ties (16-bit logits). Breaking ties toward the **lower** index (like argmax) and skipping blocks whose maximum only *equals* the 64th best fixed it:

| Batch of 8 requests (real logits) | old | new |
|---|---|---|
| no padding rows | 13.65 ms | **9.17 ms** (1.5×) |
| 64 of 256 rows padded | 36.90 ms | **8.85 ms** (4.2×) |
| 200 of 256 rows padded | 77.00 ms | **8.50 ms** (9.1×) |

argmax, sample and entropy are unchanged. Top-k sets now match `torch.topk` on 100% of rows (47% before, all differences being exact ties). In-server, our statistics kernel went from 2.4 to 1.0 ms per request at concurrency 16-32.

### 4.5 Change 4: avoid vLLM's padded-tile logits copy (`DG_TILE_CONTIG`)

If any request in a tile is not adjacent to the others, or has a short canvas, vLLM 0.31.0 **copies the whole tile's logits** (268 MB per request) and zero-fills the padding. With one big tile that cost about **0.9 ms per request-step** and a **2.6-2.8 GB** memory spike, and it caused out-of-memory on the single GPU at concurrency 16. The plugin now cuts tiles only along runs of adjacent, full-width requests, which vLLM slices without copying. Short canvases go into their own small tiles of at most 4. Outputs are identical to vLLM's tiling: canvases, commits, steps and sampled tokens all match. The hint embeddings differ by ≤ 4e-8 (matmul rounding from a different batch shape). vLLM main has since changed to copying hidden states, which are about 93× smaller, so this is specific to 0.31.0.

### 4.6 Result: sampling share and sampler time, 1 × A100, FP8 (main setting)

Measured with CUDA events on GSM8K traffic (48-64 questions per point, `--gpu-memory-utilization 0.80`, `--max-num-seqs 16`). Per engine step:

| Concurrency | Requests per step | stock: sampler ms / step ms (share) | `topk64_exact`: sampler ms / step ms (share) | Sampler time saved per step |
|---|---|---|---|---|
| 4 | 3.4 | 10.0 / 90 (**11%**) | 5.2 / 90 (6%) | 4.8 ms |
| 8 | 6.5 | 20.1 / 159 (**13%**) | 7.0 / 144 (5%) | 13.1 ms |
| 16 | 8.8 | 33.4 / 211 (**16%**) | 10.6 / 182 (6%) | 22.8 ms |

Step time = sampler GPU time ÷ sampler share of wall time, so it includes engine overhead. The rest of the step (forward pass, scheduling) is the remaining 84-89%.

**Sampler GPU time per request-step (ms):**

| Concurrency | stock | stock_cached | `topk64` | `topk64_exact` |
|---|---|---|---|---|
| 1 | 3.58 | 3.43 | 3.12 | 3.67 |
| 4 | 2.98 | 2.79 | 1.77 (1.7×) | 1.54 (**1.9×**) |
| 8 | 3.09 | 2.99 | 1.59 (1.9×) | 1.14 (**2.7×**) |
| 16 | 3.79 | 3.16 | 1.82 (2.1×) | 1.31 (**2.9×**) |

What this shows:
- **The sampling share grows with batch size:** for stock, 11% → 16% from concurrency 4 to 16. That is the trend the paper describes. Our share is below the paper's 24% because the A100 computes in bf16 (FP8 is weights only) and runs in eager mode, so its forward pass is slower than an H100's native FP8.
- **The top-k speed-up grows with batch size:** 1.9× → 2.9× for exact sampling, and 1.8-2.6× even against `stock_cached`.
- **The sampling share drops to about 5-6%.** Sampler peak memory is 0.26-0.47 GB against 0.50-0.75 GB for stock, and every configuration ran concurrency 16 without out-of-memory.
- **At batch size 1 there is no gain** (launch-bound).
- **End-to-end throughput** (next subsection) rises by 6-10%, matching what this share and speed-up predict.

### 4.6a End-to-end throughput, 3 repeats (`repeats.ipynb`)

Setup:
- 3 repeats, each on a different 256-question GSM8K slice (768 questions in total);
- concurrency 8 and 16, a fresh server for each (repeat, config), and the config order rotated between repeats;
- ratios to stock computed **within each repeat**, so every comparison uses the same questions.

| Config | c = 8: mean ratio vs stock (min-max) | c = 16: mean ratio vs stock (min-max) | Expected from share × sampler speed-up (c = 8 / 16) |
|---|---|---|---|
| stock_cached | 1.021 (0.981-1.062) | 1.051 (1.024-1.066) | 1.015 / 1.029 |
| `topk64` | **1.064** (1.041-1.093) | **1.093** (1.083-1.099) | 1.076 / 1.094 |
| `topk64_exact` | **1.102** (1.061-1.153) | 1.050 (0.934-1.119); median 1.097 | 1.098 / 1.119 |

- **Absolute throughput** (mean ± sd): stock 775 ± 30 / 786 ± 20 tok/s at c = 8 / 16; `topk64` 824 ± 18 / 859 ± 23; `topk64_exact` 853 ± 17 / 826 ± 87.
- **Sampler time per request:** stock 3.4 / 3.9 ms, `topk64_exact` 1.12 / 1.31 ms. That is about 3× faster, with a 1-5% spread between repeats.
- **The gains match the prediction:** top-k beat stock in 11 of 12 paired comparisons. The measured means match the share × speed-up prediction to within about 1 point, so the end-to-end gain is fully explained by the faster sampler.
- **One slowed run:** exact top-k at c = 16 in repeat 1 measured 726 tok/s. Its sampler time was normal (1.40 ms per request), but the run took 86.5 s instead of 69-74 s, so the rest of each step slowed. That points to contention on the shared machine, not the method.
- **Accuracy pooled over 768 answers per config:** 96.2-96.9% for every config.

### 4.6b Per-step GPU breakdown with the PyTorch profiler (`10_probing.ipynb`, Part C)

The paper's Figure 11, on our setup. vLLM's built-in PyTorch profiler (CUPTI underneath) recorded every GPU kernel during 48 GSM8K requests at concurrency 16. Kernels were grouped by name and divided by the engine steps in that window, counted with the plugin's counters. There were two independent runs per configuration; the table shows run 1 / run 2.

| ms per engine step | stock | `topk64_exact` |
|---|---|---|
| Dense matmuls (FP8 Marlin; includes stock's hint matmul) | 78.2 / 82.5 | **67.0 / 66.3** |
| MoE | 61.7 / 66.5 | 64.0 / 63.6 |
| Attention | 20.6 / 22.5 | 21.8 / 21.3 |
| Norms, activations, elementwise | 17.0 / 17.9 | 16.4 / 16.2 |
| Sampler statistics pass | 12.0 / 10.4 | **4.0 / 4.0** |
| Hint via `embedding_bag` (ours) | n/a | 1.5 / 1.5 |
| **Total GPU kernel time** | 195.0 / 206.0 | **180.6 / 178.6** |
| Requests per step | 8.3 / 8.4 | 9.0 / 8.8 |
| **GPU time per request-step** | 23.4 / 24.5 | **20.2 / 20.3** |
| **Sampler time (CUDA events) and share of GPU time** | 31.7 (16.3%) / 29.8 (14.5%) | **15.2 (8.4%) / 15.1 (8.5%)** |

What the breakdown confirms:
- Stock samples for 14.5-16.3% of GPU time at concurrency 16.
- The saving comes exactly from removing the hint matmul (dense matmuls −11 to −16 ms per step) and from the cheaper statistics pass (10-12 → 4 ms).
- MoE, attention and norms are unchanged.
- GPU work per request-step drops 14-17%.

### 4.7 Secondary: bf16, model split across 2 GPUs (same socket)

| Sampler ms per request-step | c = 8 | c = 16 | c = 32 |
|---|---|---|---|
| stock | 2.57 | 2.66 | 2.64 |
| `topk64_exact` | 1.26 (2.0×) | 1.40 (1.9×) | 1.40 (1.9×) |
| stock sampling share | 10% | 11% | 11% |

The speed-ups are smaller than on one GPU because vLLM already splits the hint matmul across the GPUs, while the statistics pass is repeated on every GPU. The exact variant keeps most of its gain because it removes per-logit work that every GPU repeats. On 4 GPUs spanning both CPU sockets, the forward pass was communication-bound (no custom all-reduce on more than 2 PCIe GPUs) and sampling was only about 2% of the step, so no sampler change could show there.

### 4.8 Accuracy (full GSM8K test, 1,319 questions, 1 × A100 FP8, paired)

| Config | Accuracy (95% range) | vs stock: questions only stock right / only this config right | Difference (95% range) | p (McNemar) |
|---|---|---|---|---|
| stock | 95.83% (94.8-96.9) | n/a | n/a | n/a |
| `topk64` | 96.06% (95.0-97.1) | 14 / 17 | +0.23 (−0.60 to +1.06) | 0.72 |
| `topk64_exact` | 95.45% (94.3-96.6) | 14 / 9 | −0.38 (−1.09 to +0.33) | 0.41 |

The paper reports 96.3% (thinking mode); our stock baseline in non-thinking mode includes it in its range. Passes per request are 13-14 for every configuration, so k = 64 does not make the model take extra steps.

---

## 5. Still to do

- **GPQA-Diamond (198 questions × 3 samples, paired):** notebook ready (`lift.ipynb`, 1 A100 FP8, thinking mode off by default) and dataset access granted; not run yet. **HumanEval is skipped:** it was optional in the proposal, and scoring it means executing model-generated code, which needs a sandbox.
- **Batch size 1:** no gain yet. The exact sampler has one host sync per tile (it counts tail draws with `int(tail.sum())`), which shows up at batch 1.
- **Upstream:** the deadlock fix, a 2-GPU regression test and the CI wiring are on branch `fix-diffusion-gemma-tp-tile-deadlock` in `../../repos/vllm` (not committed or pushed yet). Before/after runs on 2 GPUs and a DCO sign-off are needed, then file the issue and PR; a later PR could offer the kernel as a fast path for vLLM's own `top_k` setting, which today still runs the full 262k pipeline.

## 6. Where things are

| What | Where |
|---|---|
| Plugin (kernels, options, diagnostics) | `dg_topk_plugin/dg_topk_plugin/{__init__.py, kernel.py}` |
| Kernel microbenchmark | `08_sampler_microbenchmark.ipynb`, `hint_bench.py`, `runs/nb08/` |
| In-server, 1 GPU FP8 | `single_camera_test.ipynb` → `runs/a100_fp8_1gpu_contig/` |
| In-server, 2 GPUs bf16 | `diagnostics.ipynb` → `runs/diagnostics_tp2_contig/` |
| Full GSM8K accuracy | `final_accuracy_test.ipynb` → `runs/gsm8k_full_fp8_1gpu/answers.csv` |
| Throughput repeats | `repeats.ipynb` → `runs/throughput_repeats_fp8_1gpu/` |
| GPQA-Diamond (paired, 3 samples) | `lift.ipynb` → `runs/gpqa_diamond_fp8_1gpu/answers.csv` |
| Per-step kernel breakdown (PyTorch profiler, Part C) | `10_probing.ipynb` → `runs/nb10/step_breakdown_fp8_1gpu.csv` |
| Deadlock reproduction and upstream drafts | `repro_tp_tile_deadlock.py`, `vllm_issue_tile_deadlock.md`, `vllm_pr_tile_deadlock.md`, branch `fix-diffusion-gemma-tp-tile-deadlock` in `../../repos/vllm` |
| Diffusers path | notebooks 01-07, `dg_sampling.py`, `dg_certified.py` |
