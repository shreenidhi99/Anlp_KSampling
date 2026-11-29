"""vLLM general plugin: top-k self-conditioning for DiffusionGemma.

Off unless the environment variable DG_TOPK_SC_K is set to a positive k (e.g. 64). Then, in every vLLM process:

  * `sample_row_stats` runs the same fused statistics pass as vLLM (argmax, sample, entropy: identical for the
    same seed, so commit / re-noise / stop decisions are unchanged) but does NOT write the full softmax. Instead it
    returns the top-k token ids and their probabilities.
  * The self-conditioning store helper (or, in current vLLM, the compiled-step adapter) builds the soft embedding
    from those k rows of the embedding table instead of the full [rows, vocab] @ [vocab, hidden] matmul. Under
    tensor parallelism each rank sums the top-k ids in its vocabulary shard and the partial sums are all-reduced.

DG_TOPK_SC_TAIL = renorm (default: weights rescaled to sum to 1) | drop (raw top-k probabilities)
                | mean (raw top-k probabilities + the tail mass spread evenly over the other V - k embedding rows).
DG_TOPK_SAMPLE  = vllm (default: vLLM's per-logit Gumbel sample, identical tokens to stock vLLM for the same seed)
                | topk_exact (no per-logit random numbers: exact sampling from the top-k with a rare tail branch;
                  same token distribution, different random numbers, ~4x faster statistics pass)
DG_TOPK_TUNED=1  = launch settings for the fused kernel chosen by measurement on A100 / real logits (default 4096
                  block, 8 warps was 1.3-2x slower); same results.
k must be a power of two (the fused kernel's running top-k).
"""
import functools
import inspect
import logging
import os

logger = logging.getLogger("dg_topk_plugin")


_E_SUM = {}                                       # cached sum of this rank's embedding rows (tail=mean)


class TopKProbs:
    """Stands in for vLLM's [rows, vocab] probs tensor: top-k ids and weights per row."""

    def __init__(self, idx, w, tail=None, vocab=None):
        self.idx, self.w, self.tail, self.vocab = idx, w, tail, vocab

    def view(self, *shape):                       # vLLM calls probs_rows.view(n, W, -1)
        n, W = shape[0], shape[1]
        return TopKProbs(self.idx.reshape(n, W, -1), self.w.reshape(n, W, -1),
                         None if self.tail is None else self.tail.reshape(n, W), self.vocab)


def register():
    k = int(os.environ.get("DG_TOPK_SC_K", "0") or 0)
    if k > 0:
        _register_topk(k)
    # Diagnostics / fixes that also apply to stock vLLM (k = 0). All off unless their variable is set.
    if (os.environ.get("DG_STATS_DIR") or os.environ.get("DG_TP_SAFE_TILES") == "1"
            or os.environ.get("DG_TILE_CACHED") == "1" or os.environ.get("DG_TILE_ALL") == "1"
            or os.environ.get("DG_TILE_CONTIG") == "1"):
        _register_sampler_hooks(k)


def _register_topk(k):
    import torch
    import torch.nn.functional as F
    import vllm.model_executor.models.diffusion_gemma as dg
    from .kernel import row_stats, row_stats_topk, sample_topk_exact

    tail = os.environ.get("DG_TOPK_SC_TAIL", "renorm")
    tuned = os.environ.get("DG_TOPK_TUNED") == "1"

    def launch(rows, sample):
        # (block, warps) measured on A100 with real DiffusionGemma logits, k = 64 (09d notes)
        if not tuned:
            return 4096, 8
        if sample:
            return (1024, 4) if rows <= 2048 else (1024, 2)
        return (2048, 8) if rows <= 512 else ((1024, 4) if rows <= 2048 else (1024, 2))
    mode = os.environ.get("DG_TOPK_SAMPLE", "vllm")
    if k & (k - 1):
        raise ValueError(f"DG_TOPK_SC_K must be a power of two, got {k}")
    if tail not in ("renorm", "drop", "mean"):
        raise ValueError(f"DG_TOPK_SC_TAIL must be renorm, drop or mean, got {tail}")
    if mode not in ("vllm", "topk_exact"):
        raise ValueError(f"DG_TOPK_SAMPLE must be vllm or topk_exact, got {mode}")
    config = (k, tail, mode, tuned)
    state = getattr(dg, "_dg_topk_plugin_state", None)
    if state is not None:
        orig_store = state["orig_store"]
        orig_stats = state["orig_stats"]
        orig_step = state["orig_step"]
        if state["config"] == config:
            return
    else:
        orig_store = getattr(dg, "_store_self_conditioning", None)
        orig_stats = dg.sample_row_stats
        orig_step = getattr(dg, "_compiled_sample_step", None)
        if orig_store is None and orig_step is None:
            raise RuntimeError(
                "Unsupported vLLM DiffusionGemma sampler: expected "
                "_store_self_conditioning or _compiled_sample_step"
            )

    def sample_row_stats(logits, temps, canvas_len, seed, probs_dtype):
        if probs_dtype is None and mode == "vllm":          # no self-conditioning needed and vLLM's sampling
            argmax, sample, entropy, _, _ = row_stats(logits, temps, canvas_len, seed, None)
            return argmax, sample, entropy, None
        # one pass: vLLM's statistics + running top-k (+ vLLM's Gumbel sample when mode == vllm)
        blk, nw = launch(logits.shape[0], mode == "vllm")
        argmax, sample, entropy, topi, topp = row_stats_topk(
            logits, temps, canvas_len, min(k, 1 << (logits.shape[-1].bit_length() - 1)), seed,
            do_sample=(mode == "vllm"), block=blk, num_warps=nw)
        if mode == "topk_exact":
            g = torch.Generator(device=logits.device)
            g.manual_seed(int(seed))
            sample, _ = sample_topk_exact(logits, temps, canvas_len, topi, topp, g)
        if probs_dtype is None:
            return argmax, sample, entropy, None
        if tail == "mean":
            return argmax, sample, entropy, TopKProbs(topi.long(), topp, (1 - topp.sum(-1)).clamp_min(0),
                                                      logits.shape[-1])
        p = topp / topp.sum(-1, keepdim=True) if tail == "renorm" else topp
        return argmax, sample, entropy, TopKProbs(topi.long(), p)

    def _store_self_conditioning(sc_embeds, decode_slots, keep, probs, pin_mask, embed_weight, normalizer,
                                 sc_vocab_start, sc_vocab_end, tp_size, tp_group_name):
        if not isinstance(probs, TopKProbs):
            if orig_store is not None:
                return orig_store(sc_embeds, decode_slots, keep, probs, pin_mask, embed_weight, normalizer,
                                  sc_vocab_start, sc_vocab_end, tp_size, tp_group_name)
            local_probs = probs[..., sc_vocab_start:sc_vocab_end].to(embed_weight.dtype)
            soft = torch.matmul(local_probs, embed_weight[: sc_vocab_end - sc_vocab_start])
        else:
            n, W, kk = probs.idx.shape
            idx = probs.idx.reshape(-1, kk)
            w = probs.w.reshape(-1, kk)
            local = (idx >= sc_vocab_start) & (idx < sc_vocab_end)
            lidx = torch.where(local, idx - sc_vocab_start, torch.zeros_like(idx))
            lw = torch.where(local, w, torch.zeros_like(w)).to(embed_weight.dtype)
            table = embed_weight[: sc_vocab_end - sc_vocab_start]
            soft = F.embedding_bag(lidx, table, per_sample_weights=lw, mode="sum").view(n, W, -1)
            if probs.tail is not None:
                # tail mass spread evenly over the V - k rows outside the top-k: (sum of all local rows minus
                # the local top-k rows) / (V - k); the all-reduce below adds the other ranks' shards.
                key = (table.data_ptr(), table.shape[0])
                if _E_SUM.get("key") != key:
                    _E_SUM.update(key=key, val=table.sum(0, dtype=torch.float32))   # fp32 sum, no fp32 copy of the table
                rows = F.embedding_bag(lidx, table, per_sample_weights=local.to(table.dtype), mode="sum").view(n, W, -1)
                share = (probs.tail / max(probs.vocab - kk, 1)).unsqueeze(-1)
                soft = soft + (share * (_E_SUM["val"] - rows.float())).to(soft.dtype)
        if tp_size > 1:
            soft = torch.ops.vllm.all_reduce(soft, group_name=tp_group_name)
        keep_mask = keep[:, None, None] & ~pin_mask[decode_slots, :, None]
        sc_embeds[decode_slots] = (soft * normalizer * keep_mask).to(sc_embeds.dtype)

    def compiled_sample_step(*args, **kwargs):
        bound = step_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        probs = values["probs"]
        if not isinstance(probs, TopKProbs):
            return orig_step(*args, **kwargs)
        if not values["compute_sc"]:
            raise RuntimeError("TopKProbs was provided while compute_sc is false")

        decode_slots = values["decode_slots"]
        was_denoising = ~values["is_encoder_phase"][decode_slots]
        bound.arguments["probs"] = None
        bound.arguments["compute_sc"] = False
        result = orig_step(*bound.args, **bound.kwargs)

        keep = was_denoising & ~values["is_encoder_phase"][decode_slots]
        _store_self_conditioning(
            values["sc_embeds"],
            decode_slots,
            keep,
            probs,
            values["pin_mask"],
            values["embed_weight"],
            values["normalizer"],
            values["sc_vocab_start"],
            values["sc_vocab_end"],
            values["tp_size"],
            values["tp_group_name"],
        )
        return result

    # the model calls sample_row_stats.register_warmup() at init; keep vLLM's warmup of its own kernel
    if hasattr(orig_stats, "register_warmup"):
        sample_row_stats.register_warmup = orig_stats.register_warmup
    dg.sample_row_stats = sample_row_stats
    dg._store_self_conditioning = _store_self_conditioning
    if orig_store is None:
        step_signature = inspect.signature(orig_step)
        dg._compiled_sample_step = functools.wraps(orig_step)(compiled_sample_step)
    dg._dg_topk_patched = True
    dg._dg_topk_plugin_state = {
        "config": config,
        "orig_stats": orig_stats,
        "orig_store": orig_store,
        "orig_step": orig_step,
    }
    logger.warning("[dg_topk] top-k self-conditioning enabled: k=%d, tail=%s, sample=%s, tuned=%s (pid %d)",
                   k, tail, mode, tuned, os.getpid())


# ============================================================================ sampler hooks (stock and top-k)
# DG_TP_SAFE_TILES=1  Make the sampler's tile size identical on every tensor-parallel rank. vLLM 0.31.0 sizes its
#                     tiles from each rank's OWN free GPU memory, and every tile ends in an all-reduce. If the
#                     ranks' free memory differs, they run different numbers of tiles, so different numbers of
#                     all-reduces, and the server deadlocks. The fix: all-reduce the free memory (MIN) first.
# DG_TOPK_TILE_X=N    With top-k (no [rows, vocab] softmax), report N x the free memory to the tile sizing, so a
#                     tile holds N x more requests (fewer, larger tiles per step). vLLM's budget assumes the softmax.
# DG_STATS_DIR=dir    Per-rank counters written to dir/stats_rank<r>.json after every sampler call: calls, tiles,
#                     model passes per request, peak GPU memory; plus a Python stack dump on SIGUSR2 (for hangs).
#                     The peaks restart when dir/epoch changes (the notebook bumps it before each measurement).
# DG_STATS_TIMING=1   Also time the sampler parts (adds a GPU sync around each; for diagnostics only).
# DG_TILE_CACHED=1    Count PyTorch's cached-but-unused memory as free when sizing tiles. cudaMemGetInfo reports
#                     only memory PyTorch has not reserved, which inside a running server is ~0.5 GB, so vLLM's
#                     budget rounds to ONE request per tile. Applies to stock too (a fix to vLLM, not to top-k).
# DG_TILE_ALL=1       Top-k only: one sampler tile per canvas width holding every request (top-k keeps no
#                     [rows, vocab] softmax, so vLLM's memory budget does not apply). Ignored for stock.
# DG_STATS_EVENTS=1   Time the sampler call, the statistics kernel and the step with CUDA events (no GPU syncs, so
#                     the server runs at full speed); totals and the request-steps they cover go in the stats file.
# DG_TILE_CONTIG=1    Cut tiles only along runs of adjacent, full-width requests, which vLLM 0.31.0 slices from the
#                     logits without copying. Its fixed-size tiles break whenever one request in a tile is not
#                     adjacent or has a short canvas, and then copy the whole tile's logits (268 MB per request):
#                     with large tiles that copy cost ~0.9 ms per request-step and 2.5+ GB of memory. Short-canvas
#                     requests still need the padded copy; they go in their own tiles of at most DG_TILE_SHORT_MAX.
#                     Tiles depend only on the batch, so every tensor-parallel rank cuts the same ones.
# DG_CANVAS_STATS=1   Record how many denoising steps each canvas took before its commit (histogram in the
#                     stats file; with DG_STATS_DIR). Shows whether some canvases run to the step cap.
_TILE_COUNTS = {"contig_tiles": 0, "short_tiles": 0, "short_reqs": 0}


def _contiguous_tiles(idx, valid_np, W, budget, short_max):
    """Split one width run (decode indices `idx`, in vLLM's order) into tiles vLLM can slice without a copy:
    consecutive indices, every request at full width W, at most `budget` requests. Requests with a short
    canvas need the padded copy anyway and go into separate tiles of at most `short_max`."""
    import numpy as np

    full, short, cur = [], [], []
    for i in idx.tolist():
        if valid_np[i] < W:
            short.append(i)
            continue
        if cur and (i != cur[-1] + 1 or len(cur) >= budget):
            full.append(cur)
            cur = []
        cur.append(i)
    if cur:
        full.append(cur)
    step = max(1, min(budget, short_max))
    shorts = [short[j:j + step] for j in range(0, len(short), step)]
    _TILE_COUNTS["contig_tiles"] += len(full)
    _TILE_COUNTS["short_tiles"] += len(shorts)
    _TILE_COUNTS["short_reqs"] += len(short)
    return [np.asarray(t, dtype=idx.dtype) for t in full + shorts]


def _patch_contiguous_tiles(dg, short_max):
    """Re-define vLLM 0.31.0's DiffusionSampler.__call__ with its fixed-size tile loop replaced by
    _contiguous_tiles. Source patch of two lines; refuses to run on any other version of that loop."""
    import __future__
    import re
    import textwrap

    if getattr(dg, "_dg_contig_patched", False):
        return
    src = textwrap.dedent(inspect.getsource(dg.DiffusionSampler.__call__))
    pat = re.compile(r"^( +)for t0 in range\(run_start, run_end, budget\):\n"
                     r" +sel_np = order\[t0 : min\(t0 \+ budget, run_end\)\]\n", re.M)
    m = pat.search(src)
    if m is None or len(pat.findall(src)) != 1:
        raise RuntimeError("DG_TILE_CONTIG: vLLM's sampler tile loop is not the 0.31.0 one; refusing to patch")
    ind = m.group(1)
    src = src[:m.start()] + (f"{ind}for sel_np in _dg_contiguous_tiles(order[run_start:run_end], "
                             f"valid_canvas_len_np, W, budget, {int(short_max)}):\n") + src[m.end():]
    dg._dg_contiguous_tiles = _contiguous_tiles
    code = compile(src, dg.__file__, "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True)
    ns = {}
    exec(code, dg.__dict__, ns)
    dg.DiffusionSampler.__call__ = ns["__call__"]
    dg._dg_contig_patched = True


def _register_sampler_hooks(k):
    import faulthandler
    import json
    import signal
    import time

    import torch
    import vllm.model_executor.models.diffusion_gemma as dg

    if getattr(dg, "_dg_hooks_installed", False):
        return
    dg._dg_hooks_installed = True

    tile_fix = os.environ.get("DG_TP_SAFE_TILES") == "1"
    tile_cached = os.environ.get("DG_TILE_CACHED") == "1"
    canvas_stats = os.environ.get("DG_CANVAS_STATS") == "1"
    tile_x = float(os.environ.get("DG_TOPK_TILE_X", "1") or 1) if k > 0 else 1.0
    tile_all = k > 0 and os.environ.get("DG_TILE_ALL") == "1"
    tile_contig = os.environ.get("DG_TILE_CONTIG") == "1"
    out_dir = os.environ.get("DG_STATS_DIR") or None
    timing = out_dir is not None and os.environ.get("DG_STATS_TIMING") == "1"
    events = out_dir is not None and os.environ.get("DG_STATS_EVENTS") == "1" and not timing
    GB = 2 ** 30
    S = dict(calls=0, decode_calls=0, tiles=0, req_steps=0, t_call=0.0, t_stats=0.0, t_step=0.0,
             peak_fwd_gb=0.0, peak_sampler_gb=0.0, sampler_extra_gb=0.0, epoch=None, canvas_steps={},
             canvas_capped=0,
             # DG_STATS_EVENTS: GPU time from CUDA events (no syncs), and the request-steps those events covered
             ev_call_ms=0.0, ev_call_reqs=0, ev_stats_ms=0.0, ev_stats_reqs=0, ev_step_ms=0.0, ev_step_reqs=0)
    pending = []                                  # (kind, start event, end event, request-steps) not yet resolved

    def ev_pair():
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        return a, b

    def resolve_events():
        # Fold in every event pair the GPU has finished; never blocks.
        keep = []
        for kind, a, b, n in pending:
            if b.query():
                S[f"ev_{kind}_ms"] += a.elapsed_time(b)
                S[f"ev_{kind}_reqs"] += n
            else:
                keep.append((kind, a, b, n))
        pending[:] = keep
    state = {"rank": None, "epoch_mtime": None, "stack_file": None}

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        state["stack_file"] = open(os.path.join(out_dir, f"stack_pid{os.getpid()}.txt"), "w")
        faulthandler.register(signal.SIGUSR2, file=state["stack_file"], all_threads=True)

    def rank():
        if state["rank"] is None:
            try:
                import torch.distributed as dist
                state["rank"] = dist.get_rank() if dist.is_initialized() else 0
            except Exception:
                state["rank"] = 0
        return state["rank"]

    def check_epoch():
        try:
            m = os.stat(os.path.join(out_dir, "epoch")).st_mtime
        except OSError:
            m = None
        if m != state["epoch_mtime"]:
            state["epoch_mtime"] = m
            S.update(peak_fwd_gb=0.0, peak_sampler_gb=0.0, sampler_extra_gb=0.0, epoch=m)

    def dump():
        if events:
            resolve_events()
        path = os.path.join(out_dir, f"stats_rank{rank()}.json")
        with open(path + ".tmp", "w") as f:
            json.dump(dict(S, tile_fix=tile_fix, tile_x=tile_x, tile_cached=tile_cached, tile_all=tile_all,
                           tile_contig=tile_contig, events=events, k=k, pid=os.getpid(), **_TILE_COUNTS), f)
        os.replace(path + ".tmp", path)

    if tile_contig:
        _patch_contiguous_tiles(dg, short_max=int(os.environ.get("DG_TILE_SHORT_MAX", "4") or 4))

    orig_stats = dg.sample_row_stats
    orig_step = dg._compiled_sample_step
    orig_call = dg.DiffusionSampler.__call__

    if out_dir:
        def sample_row_stats(logits, temps, canvas_len, seed, probs_dtype):
            if timing:
                torch.cuda.synchronize()
                t = time.perf_counter()
            elif events:
                ea, eb = ev_pair()
            r = orig_stats(logits, temps, canvas_len, seed, probs_dtype)
            if timing:
                torch.cuda.synchronize()
                S["t_stats"] += time.perf_counter() - t
            elif events:
                eb.record()
                pending.append(("stats", ea, eb, logits.shape[0] // canvas_len))
            S["tiles"] += 1
            S["req_steps"] += logits.shape[0] // canvas_len
            return r

        if hasattr(orig_stats, "register_warmup"):
            sample_row_stats.register_warmup = orig_stats.register_warmup
        dg.sample_row_stats = sample_row_stats

        if timing or events or canvas_stats:
            sig = inspect.signature(orig_step)

            @functools.wraps(orig_step)
            def compiled_sample_step(*args, **kwargs):
                if canvas_stats:
                    a = sig.bind(*args, **kwargs).arguments
                    slots = a["decode_slots"]
                    commit = a["is_encoder_phase"][slots]
                    steps = a["step_tensor"][slots][commit].tolist()       # denoise steps of canvases committing now
                    caps = a["max_steps_tensor"][slots][commit].tolist()
                    for st, cap in zip(steps, caps):
                        key = str(int(st))
                        S["canvas_steps"][key] = S["canvas_steps"].get(key, 0) + 1
                        S["canvas_capped"] += int(st >= cap)
                if timing:
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                elif events:
                    ea, eb = ev_pair()
                r = orig_step(*args, **kwargs)
                if timing:
                    torch.cuda.synchronize()
                    S["t_step"] += time.perf_counter() - t
                elif events:
                    eb.record()
                    pending.append(("step", ea, eb, int(args[0].shape[0]) if args else 0))
                return r
            dg._compiled_sample_step = compiled_sample_step

    def __call__(self, logits, input_batch, draft_logits=None):
        restore = None
        if tile_all:
            # Top-k keeps no [rows, vocab] softmax, so one tile can hold every request of a width. A constant,
            # identical on every tensor-parallel rank, so the ranks also cut identical tiles (no deadlock).
            restore = torch.accelerator.get_memory_info
            torch.accelerator.get_memory_info = lambda *a, **kw: (1 << 50, 1 << 50)
        elif tile_fix or tile_x != 1.0 or tile_cached:
            free, total = torch.accelerator.get_memory_info()
            if tile_cached:
                free += torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if tile_fix:
                from vllm.distributed import get_tp_group
                g = get_tp_group()
                if g.world_size > 1:
                    t = torch.tensor([int(free)], dtype=torch.int64)
                    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=g.cpu_group)
                    free = int(t.item())
            fixed = (int(free * tile_x), total)
            restore = torch.accelerator.get_memory_info
            torch.accelerator.get_memory_info = lambda *a, **kw: fixed
        if out_dir:
            check_epoch()
            S["peak_fwd_gb"] = max(S["peak_fwd_gb"], torch.cuda.max_memory_allocated() / GB)
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            tiles0 = S["tiles"]
            reqs0 = S["req_steps"]
            if timing:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            elif events:
                ca, cb = ev_pair()
        try:
            return orig_call(self, logits, input_batch, draft_logits)
        finally:
            if restore is not None:
                torch.accelerator.get_memory_info = restore
            if out_dir:
                if timing:
                    torch.cuda.synchronize()
                    S["t_call"] += time.perf_counter() - t0
                elif events and S["req_steps"] > reqs0:          # decode calls only (prefill-only calls skip)
                    cb.record()
                    pending.append(("call", ca, cb, S["req_steps"] - reqs0))
                peak = torch.cuda.max_memory_allocated()
                S["peak_sampler_gb"] = max(S["peak_sampler_gb"], peak / GB)
                S["sampler_extra_gb"] = max(S["sampler_extra_gb"], (peak - base) / GB)
                torch.cuda.reset_peak_memory_stats()
                S["calls"] += 1
                S["decode_calls"] += int(S["tiles"] > tiles0)
                dump()

    dg.DiffusionSampler.__call__ = __call__
    logger.warning("[dg_topk] sampler hooks: tp_safe_tiles=%s tile_cached=%s tile_x=%s stats_dir=%s timing=%s "
                   "canvas_stats=%s (pid %d)", tile_fix, tile_cached, tile_x, out_dir, timing, canvas_stats, os.getpid())
