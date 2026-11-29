# Issues found and how we fixed them

These are the corrections we needed on the way to the final results, in roughly the order we hit them. Each entry gives the symptom, the cause, the fix, and the effect on results. Earlier entries are condensed from the README issues log; later ones come from the vLLM work. The final results are in [FINAL_REPORT.md](FINAL_REPORT.md) and [RESULTS.md](RESULTS.md).

## A. Correctness of the method (diffusers path)

| # | Symptom | Cause | Fix | Effect |
|---|---|---|---|---|
| A1 | Certified sampler made **8 / 400 wrong commit decisions** on real logits (notebook 04); must be 0 | `topk_stats` computed the entropy bounds in float32 with an unshifted normalizer, and the tail mass as `1 − Σp` (catastrophic cancellation near 1e-7). The bounds did not contain the true entropy | Shift the normalizer by the row maximum, compute the tail mass as `−expm1(logsumexp)`, widen the bounds by a measured padding (2e-5). Later all in float64 (`dg_certified.py`) | **0 / 400** commit and stop mismatches at every k. Earlier certified results invalidated and rerun |
| A2 | The same bug in other copies (notebook 02's inline code, `dg_certified.py` for notebook 07) | The fix was made in one notebook and never copied to the others | Ported the fix to every copy; float64 bounds and a per-reference padding (`stock` 2e-5, `exact` 1e-9) | Notebook 07's Test B mismatch counts from before the fix are not valid; its GSM8K numbers are |
| A3 | About 10% of positions needed the full-vocabulary fallback, independent of k | The padding needed for float32 rounding, not the tail mass | float64 bounds allow a much smaller padding | Refinement rate is set by numerics, not by the method |
| A4 | Spurious argmax mismatches at k = 16 | bf16 logits often contain exact ties: `torch.topk` breaks them arbitrarily, `argmax` takes the lowest index | The certified stop breaks ties like argmax; mismatches that are exact ties are reported separately | Remaining "mismatches" are equivalent choices |
| A5 | Thousands of "self-conditioning bound violations" | The stock reference hint is itself bf16-rounded (~0.2% error) | The check allows 1% of the reference norm | The violations were an artifact of the check |
| A6 | Code and chat prompts did not reproduce themselves with the same seed across 4 GPUs | GPU non-determinism (reduction order, kernel choice) | `DETERMINISTIC` switch (cuBLAS workspace config + deterministic algorithms); only the math prompt used for token-level comparison | Exactness is judged at the step level |

## B. Running the model on a shared machine

| # | Symptom | Cause | Fix |
|---|---|---|---|
| B1 | The model did not fit on the GPUs as written | The notebooks assumed 2 × 37 GB free; the shared 8 × A100 box had ~14 GB free per GPU, and bf16 needs ~52 GB | GPU-selection cell (pick the GPUs with the most free memory, set `CUDA_VISIBLE_DEVICES` before importing torch); size `max_memory` from real free memory |
| B2 | `from_pretrained` failed in `accelerate` dispatch | Not enough total budget: whole decoder layers (~1.5 GB) are placed per GPU, the overflow went to CPU offload, which dispatch rejects | 7 GPUs, 3 GB headroom (≥ ~70 GiB total) |
| B3 | Colab-only code crashed | The logits cell mounted Google Drive | `USE_DRIVE = False`; logits saved to `./logits` |
| B4 | The bf16 model does not fit on one 40 GB A100 | bitsandbytes 4-bit does not quantize the MoE experts | Speed work moved to vLLM; later **FP8 in vLLM** (Marlin W8A16, experts included): 25.8 GiB of weights on one A100 |

## C. vLLM serving and measurement

| # | Symptom | Cause | Fix | Effect |
|---|---|---|---|---|
| C1 | Server crashed with out-of-memory in `compute_logits` at `--gpu-memory-utilization 0.92` (2 GPUs), and at 0.90 on one GPU when 16 requests arrived | vLLM's startup memory check counts one logit row per sequence, but DiffusionGemma computes logits for all 256 positions (~2.4 GB in fp32 for ~2,500 rows, plus a softcap copy) | 0.80 on both setups | The first single-GPU accuracy run produced no answers; the first single-GPU sweep lost concurrency 16. Both were rerun |
| C2 | `topk64` **locked up at concurrency 16** (2 GPUs); then confirmed on 4 GPUs | **vLLM bug:** each GPU sizes its sampler tiles from its own free memory, but every tile ends in an all-reduce. Different free memory gives different tile counts and mismatched all-reduces. Phase C, without the fix: GPU 0 cut 1704 tiles against 1698 on GPUs 1-3, then all workers hung in the tile loop | `DG_TP_SAFE_TILES=1` (MIN of free memory across GPUs), applied to every configuration including stock. Fix branch, 2-GPU regression test and reproducer prepared for vLLM main, where the bug is still present | 0 hangs afterwards; per-GPU tile counts identical |
| C3 | Top-k no faster than stock inside vLLM, although 1.6-5.5× faster in isolation | vLLM sizes tiles from `cudaMemGetInfo`, which excludes PyTorch's cache (~0.5 GB visible), so **every tile held 1 request**: the sampler never ran batched. `DG_TOPK_TILE_X=3` multiplied a number near zero | `DG_TILE_ALL=1` for top-k (no [rows × vocab] softmax to hold) | Requests per tile 1 → 6-9; first in-server speed-up (2.4× at concurrency 8) |
| C4 | Our statistics kernel ran ~2× slower than vLLM's in-server | The tuned launch settings were committed after the run, and the notebooks never set `DG_TOPK_TUNED` | Set `DG_TOPK_TUNED=1` in every top-k configuration | Part of the later gains |
| C5 | Per-part timings did not add up, and small kernels looked slow | The timers wrapped each part in `torch.cuda.synchronize()` | CUDA-event timers (`DG_STATS_EVENTS=1`), resolved lazily, no syncs | Timing no longer slows the server |
| C6 | 4-GPU runs: 65 tok/s at every concurrency (2-GPU: 226-618) | The chosen GPUs spanned both CPU sockets (no NVLink). vLLM disables its custom all-reduce on more than 2 PCIe GPUs and falls back to NCCL across sockets; sampling was ~2% of the step | Measure on 2 GPUs on one socket, and as the main setting on **1 GPU in FP8** | 4-GPU throughput numbers dropped from the report |
| C7 | "Top-k needs 28% more passes" (17 vs 13.3 at concurrency 16) | Noise from 30 questions per point and batching differences: the same k gave 12.7-17 in other runs | More questions per point. 100-1,319-question runs show 13-14 passes for every configuration | k = 256 not needed |
| C8 | After the batching fix, top-k got **slower** at concurrency 16-32 (statistics 1.05 → 2.4 ms per request) | Streaming top-k broke ties toward the higher index. vLLM's zero-filled padding rows (all values equal) and the many exact ties in real rows made every block re-enter the list | Ties to the lower index; skip blocks whose maximum only equals the 64th best | 1.5× faster on real rows, 4-9× on padded rows; top-k sets match `torch.topk` on 100% of rows (was 47%) |
| C9 | Still ~0.9 ms per request extra at concurrency 16-32, a 2.6-2.8 GB memory spike, and out-of-memory on one GPU | With one big tile, any non-adjacent or short-canvas request made vLLM 0.31.0 copy the whole tile's logits (268 MB per request) | `DG_TILE_CONTIG=1`: tiles along runs of adjacent full-width requests; short canvases in small separate tiles. Outputs identical to vLLM's tiling | Sampler 1.82 → 1.31-1.40 ms per request at c = 16; peak 0.26-0.47 GB; no out-of-memory |
| C10 | A rerun printed the old results without running anything | The notebooks resume from their CSV and skip finished (configuration, concurrency) pairs | New output folder per rerun (`_tiefix`, `_contig`, `_u80`) | Earlier runs kept for comparison |
| C11 | Two notebooks could pick the same "freest" GPU, and gave up after 30 minutes | Automatic GPU choice at the same moment; bounded waits | GPUs pinned per notebook; startup wait unbounded, wait between configurations 6 h | Parallel runs on 0-1, 6 and 7 |
| C12 | Accuracy differed between concurrency levels (0.94-0.98) | 48-100 questions per point (±4 points), sampling randomness, GPU non-determinism | Full 1,319-question test, paired, McNemar test | Differences within ±1.1 points, not significant |
| C13 | Two servers timed out during startup ("Timed out waiting for engine core processes", 600 s) and saved nothing | Both loaded the 48 GB checkpoint and quantized it to FP8 at the same moment on a shared machine at load average ~70 (normally a 25 s load) | `VLLM_ENGINE_READY_TIMEOUT_S=3600` and a 1 h notebook wait in every serving notebook; start runs a few minutes apart | The reruns loaded in under 30 s |
| C14 | VS Code showed cells as running, but the kernel stayed idle (no server, no CPU); saving warned that the file on disk was newer | Stuck kernel connections with several kernels open on a loaded machine; notebooks had been edited on disk while open in the editor | Reload the window and keep only the needed notebooks open; close a notebook before it is edited on disk; option to run headless with `nbconvert` | GPQA (`lift.ipynb`) is not run yet for this reason |
| C15 | Part C profiled twice and one run waited for the GPU | `10_probing.ipynb` (run from the top) and `10_probing_partC_only.ipynb` both had Part C on, pinned to GPU 5 | Let both finish one after the other; kept run 1's table separately (`step_breakdown_fp8_1gpu_run1.csv`) | Two consistent measurements instead of one |

## D. Open items

| Item | Status |
|---|---|
| Batch size 1: top-k no faster; the exact variant's step is slow at batch 1 | The exact sampler counts tail draws with `int(tail.sum())`, a host sync per tile. Remove the sync (always run the tail branch with masking) |
| Notebook 07 Test B (shadow check) after the float64 fix | Rerun pending; GSM8K results from 07 are valid |
| Notebook 02's certified GSM8K-250 row | Computed with the A1 bug; use notebook 07 / 04 numbers instead |
| End-to-end throughput error bars | Done (`repeats.ipynb`): +6-10%; one exact top-k run at c = 16 slowed by machine contention |
| GPQA-Diamond | Notebook ready (`lift.ipynb`), dataset access granted; waiting for a working kernel (C14) |
| HumanEval | Skipped: optional in the proposal, and scoring requires executing model-generated code in a sandbox |
| Upstream vLLM issue and PR (C2) | Fix, test and drafts ready. Needs the before/after runs on 2 GPUs, a DCO sign-off, and a push from the author's fork |
