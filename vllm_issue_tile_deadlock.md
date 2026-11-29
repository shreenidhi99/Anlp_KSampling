# [Bug] DiffusionGemma: sampler deadlocks under tensor parallelism when ranks see different free GPU memory

## Your current environment

- vLLM 0.31.0 (the code path is unchanged on `main` as of 2026-11-28, commit 57936fd5c)
- `google/diffusiongemma-26B-A4B-it`, bf16, `--tensor-parallel-size 2` and `4`, `--enforce-eager`
- 8 × A100 40GB (PCIe, no NVLink), shared machine

## 🐛 Describe the bug

`DiffusionSampler.__call__` splits decode requests into tiles sized from **the local rank's** free memory:

```python
# vllm/model_executor/models/diffusion_gemma.py (main, L1563-1575)
free = torch.accelerator.get_memory_info()[0] if num_decode > 0 else 0
...
budget = max(1, int(free * 0.5) // max(W * self.vocab_size * 4 * 5, 1))
for t0 in range(run_start, run_end, budget):
    ...
```

Every tile then issues collectives across the TP group: the self-conditioning all-reduce (`_store_self_conditioning`, L471), and on `main` also the per-tile `compute_logits`. The tile count therefore has to be identical on every rank, but `free` is not synchronized. When the ranks' free memory differs enough to change `budget`, they run different numbers of tiles and different numbers of collectives. The rank with more tiles waits in a collective that the others never issue, and the engine hangs. The request timeout fires; no error is logged.

Free memory differs across ranks in practice. Other processes share the GPUs, the caching allocator state diverges, and on a shared machine the GPUs start from different baselines.

## Evidence (vLLM 0.31.0, TP=4)

Per-rank counters around `sample_row_stats`, plus a stack dump on hang:

| | sampler calls | tiles | request-steps |
|---|---|---|---|
| rank 0 | 236 | 1704 | 1704 |
| ranks 1-3 | 235 | 1698 | 1703 |

Ranks 1-3 briefly had room for 2-request tiles, while rank 0 kept 1-request tiles. Before the divergence, 8 concurrent requests completed normally with identical tile counts. After it, 16 concurrent requests hung. All four workers were blocked in `_compiled_sample_step`, called from the per-tile loop in `DiffusionSampler.__call__`. With the ranks forced to agree on `free` (below), we ran 0 hangs across many runs at concurrency 1-64, with identical per-rank tile counts.

We first hit this while testing a sampler plugin that uses less sampler memory, which made the ranks cross the budget threshold at different times. The cause is in stock vLLM. The script below reproduces it **with no plugins loaded** (`VLLM_PLUGINS=""`, no top-k).

## Reproduction (stock vLLM, no plugins)

Script: `repro_tp_tile_deadlock.py` (attached / gist). It starts `vllm serve` with TP=2 and `--gpu-memory-utilization 0.75`, so both ranks have several GB free and tiles hold several requests. A helper process then fills most of the free memory on the second GPU only, and the script sends 16 concurrent requests.

```bash
python repro_tp_tile_deadlock.py --gpus 0,1          # -> hang (requests time out)
python repro_tp_tile_deadlock.py --gpus 0,1 --fix    # ranks agree on min free memory -> completes
```

<!-- TODO before filing: paste the output of both runs here. -->

## Suggested fix

Make the tile budget identical on all ranks, e.g. reduce `free` with MIN over the TP group's CPU group (one tiny all-reduce per sampler call):

```python
free = torch.accelerator.get_memory_info()[0] if num_decode > 0 else 0
tp = get_tp_group()
if tp.world_size > 1:
    t = torch.tensor([free], dtype=torch.int64)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=tp.cpu_group)
    free = int(t.item())
```

Alternatively, compute `budget` on rank 0 and broadcast it, or derive it from a static quantity (for example the memory reserved at startup) rather than live free memory. Separately, `cudaMemGetInfo` does not count memory held by PyTorch's caching allocator. Inside a running server it reports roughly 0.5 GB, so `budget` is usually 1 and the sampler runs one request per tile. Counting `torch.cuda.memory_reserved() - torch.cuda.memory_allocated()` as available would also speed up sampling at larger batch sizes.

Happy to open a PR with the MIN-reduction fix.
