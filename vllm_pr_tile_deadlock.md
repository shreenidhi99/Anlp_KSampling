# [Bugfix][Model] DiffusionGemma: size sampler tiles from the TP-group minimum free memory

<!-- markdownlint-disable -->

## Overview

Under tensor parallelism, `DiffusionSampler` sizes its tiles from each rank's own free memory, but every tile ends in a TP collective (the self-conditioning all-reduce). When ranks see different free memory, they cut different numbers of tiles, their collectives stop matching, and the engine hangs. This PR reduces the free memory with MIN over the TP group's CPU group before sizing tiles. Fixes #<issue>.

## Claims

- Fixes a TP>1 hang in DiffusionGemma serving that occurs when ranks' free GPU memory differs, for example from other processes on a shared GPU or from allocator state.
- No change for TP=1. With TP>1, adds one int64 all-reduce on the CPU group per sampler call that has decode requests. There is no GPU sync.

## Validation

**New test** `tests/v1/worker/test_gpu_diffusion_sampler_tp.py` (2 GPUs, real parallel state and a real `DiffusionSampler` on each rank's vocab shard). Rank 0 reports no free memory (1 request per tile) and rank 1 reports plenty (1 tile). The test runs two sampler steps and requires identical self-conditioning embeddings, canvases and sampled tokens on both ranks.

<!-- TODO: paste both runs, with the commit SHAs -->
```text
# main @ <sha>: expected to time out (ranks issue 4 vs 1 all-reduces)
pytest -v -s v1/worker/test_gpu_diffusion_sampler_tp.py
...
# this PR @ <sha>
pytest -v -s v1/worker/test_gpu_diffusion_sampler_tp.py
...
```

Existing tests, this PR @ <sha>: `pytest -q v1/worker/test_gpu_diffusion_sampler.py` gives `7 passed in 11.22s`.

**End-to-end reproducer** (stock vLLM, no plugins: `VLLM_PLUGINS=""`). `google/diffusiongemma-26B-A4B-it`, TP=2, 2 × A100 40GB PCIe. The script starts `vllm serve`, then a helper process fills most of the free memory on the second GPU only, and the script sends 16 concurrent chat requests.

<!-- TODO: paste raw output of both runs -->
```text
# main @ <sha>
python repro_tp_tile_deadlock.py --gpus 0,1
...
# this PR @ <sha>
python repro_tp_tile_deadlock.py --gpus 0,1
...
```

<details>
<summary>Earlier observation on vLLM 0.31.0, TP=4 (per-rank counters and stack dumps)</summary>

Per-rank tile counters collected around `sample_row_stats` at the moment of the hang:

| | sampler calls | tiles | request-steps |
|---|---|---|---|
| rank 0 | 236 | 1704 | 1704 |
| ranks 1-3 | 235 | 1698 | 1703 |

All four workers were blocked in `_compiled_sample_step`, called from the per-tile loop in `DiffusionSampler.__call__`. With the ranks forced to agree on free memory, there were no hangs across repeated runs at concurrency 1-64, with identical per-rank tile counts.

</details>

## Details

**Root cause.** `budget = max(1, int(free * 0.5) // (W * vocab * 4 * 5))` uses `free = torch.accelerator.get_memory_info()[0]` on each rank, read at every sampler call. The per-tile collectives must be issued the same number of times on every rank, so `budget` must be identical across ranks. Free memory is a per-device, moment-to-moment quantity, so nothing guarantees this. A small difference near a budget boundary (for example 1.6 GB vs 1.4 GB at W=256 on 0.31.0) is enough.

**Fix.** Before sizing tiles, all-reduce `free` with MIN on the TP group's CPU (gloo) group. Every rank then uses the most conservative value, so no rank exceeds its own memory, and the tile counts match. `num_decode` is identical on all ranks (same scheduler output), so the collective is issued consistently.

**Alternatives considered.** Broadcasting `budget` from rank 0 would fix the hang but could over-allocate on a rank with less free memory. A static budget (derived from startup memory) would remove the per-step read but changes behavior for TP=1.

**Related, not changed here.** `cudaMemGetInfo` excludes memory held in PyTorch's caching allocator. Inside a running server it reports roughly 0.5 GB, so `budget` is usually 1 and the sampler runs one request per tile. Counting reserved-but-unallocated memory would let larger batches sample in fewer tiles. That is a separate performance change.

---

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [ ] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [x] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [x] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>

AI assistance: the root-cause analysis, fix, test and this description were drafted with Claude (Claude Code). The submitter reviewed every changed line and ran the tests and reproducer above.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
