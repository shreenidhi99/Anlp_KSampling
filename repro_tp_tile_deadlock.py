"""Reproduce the DiffusionGemma sampler deadlock in STOCK vLLM (no plugin, no top-k).

vLLM's DiffusionSampler sizes its tiles from each tensor-parallel rank's own free GPU memory, and every tile ends
in a collective (the self-conditioning all-reduce). If the ranks see different free memory, they cut different
numbers of tiles, issue different numbers of collectives, and the server hangs.

This script makes the ranks' free memory differ on purpose: it starts stock `vllm serve` with tensor parallel 2 and
a low --gpu-memory-utilization (so both GPUs have several GB free and tiles hold several requests), then a helper
process fills most of the free memory on the SECOND GPU only, so that rank falls back to 1 request per tile.
16 concurrent requests then hang. With --fix, the same run uses the dg_topk plugin's DG_TP_SAFE_TILES=1 (ranks agree
on the minimum free memory first) and completes.

Usage (from the repo root, in .venv-vllm, two idle GPUs on one socket):
    python repro_tp_tile_deadlock.py --gpus 0,1            # expect: HANG
    python repro_tp_tile_deadlock.py --gpus 0,1 --fix      # expect: all requests complete
"""
import argparse, os, signal, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

MODEL = 'google/diffusiongemma-26B-A4B-it'

def free_gb(gpu):
    out = subprocess.run(['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip()) / 1024

def healthy(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5) as r:
            return r.status == 200
    except Exception:
        return False

def ask(port, i, timeout):
    import json
    body = json.dumps({'model': MODEL, 'max_tokens': 256,
                       'messages': [{'role': 'user', 'content': f'What is {17 + i} times {23 + i}? Show your steps.'}]})
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', body.encode(),
                                 {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', default='0,1')
    ap.add_argument('--port', type=int, default=8030)
    ap.add_argument('--util', type=float, default=0.75, help='--gpu-memory-utilization (leaves several GB free)')
    ap.add_argument('--leave-gb', type=float, default=1.2, help='free memory left on the second GPU by the helper')
    ap.add_argument('--concurrency', type=int, default=16)
    ap.add_argument('--timeout', type=int, default=180)
    ap.add_argument('--fix', action='store_true', help='enable DG_TP_SAFE_TILES=1 (needs the dg_topk plugin)')
    ap.add_argument('--log', default='runs/repro_tile_deadlock.log')
    a = ap.parse_args()
    g0, g1 = a.gpus.split(',')
    os.makedirs(os.path.dirname(a.log), exist_ok=True)

    env = {k: v for k, v in os.environ.items() if not k.startswith('DG_')}
    env['CUDA_VISIBLE_DEVICES'] = a.gpus
    if a.fix:
        env['DG_TP_SAFE_TILES'] = '1'
        env['VLLM_PLUGINS'] = 'dg_topk'     # only our plugin, and only its tile fix (no top-k: DG_TOPK_SC_K unset)
    else:
        env['VLLM_PLUGINS'] = ''            # load no general plugins at all: plain vLLM
    cmd = [os.path.join(os.path.dirname(sys.executable), 'vllm'), 'serve', MODEL, '--port', str(a.port),
           '--tensor-parallel-size', '2', '--max-num-seqs', str(a.concurrency), '--max-model-len', '2048',
           '--gpu-memory-utilization', str(a.util), '--enforce-eager', '--attention-backend', 'TRITON_ATTN']
    print(('FIX ON' if a.fix else 'stock vLLM, no plugins'), '|', ' '.join(cmd[1:]))
    server = subprocess.Popen(cmd, env=env, stdout=open(a.log, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
    hog = None
    try:
        t0 = time.time()
        while not healthy(a.port):
            if server.poll() is not None:
                sys.exit(f'server exited during startup; see {a.log}')
            if time.time() - t0 > 1800:
                sys.exit('server did not start in 30 min')
            time.sleep(10)
        print(f'server up in {time.time() - t0:.0f}s | free GB: GPU{g0} {free_gb(g0):.1f}, GPU{g1} {free_gb(g1):.1f}')
        ask(a.port, 0, a.timeout)                                           # warm-up, one request
        print('warm-up request OK')

        # Fill the second GPU so only --leave-gb stays free there (vLLM sizes tiles from free memory at each step).
        grab = max(0.0, free_gb(g1) - a.leave_gb)
        hog = subprocess.Popen([sys.executable, '-c',
                                f'import torch, time; x = torch.empty({int(grab * 2**30)}, dtype=torch.uint8, device="cuda"); '
                                'print("allocated", flush=True); time.sleep(10**6)'],
                               env={**os.environ, 'CUDA_VISIBLE_DEVICES': g1}, stdout=subprocess.PIPE, text=True)
        assert hog.stdout.readline().strip() == 'allocated', 'helper failed to allocate'
        time.sleep(3)
        print(f'helper holds {grab:.1f} GB on GPU{g1} | free GB now: GPU{g0} {free_gb(g0):.1f}, GPU{g1} {free_gb(g1):.1f}')
        print(f'(vLLM 0.31.0 tile budget = free * 0.5 / ~0.8 GB per request: about '
              f'{max(1, int(free_gb(g0) * 0.5 / 0.75))} vs {max(1, int(free_gb(g1) * 0.5 / 0.75))} requests per tile)')

        t1 = time.time()
        with ThreadPoolExecutor(a.concurrency) as ex:
            futs = [ex.submit(ask, a.port, i, a.timeout) for i in range(a.concurrency)]
            errors = [f.exception() for f in futs]
        bad = [e for e in errors if e is not None]
        if bad:
            print(f'RESULT: HANG/FAIL - {len(bad)}/{a.concurrency} requests failed after {time.time() - t1:.0f}s '
                  f'({type(bad[0]).__name__}); server alive: {server.poll() is None}. '
                  f'Inspect workers with: py-spy dump --pid <worker pid>  (log: {a.log})')
        else:
            print(f'RESULT: OK - {a.concurrency} concurrent requests completed in {time.time() - t1:.0f}s')
    finally:
        if hog is not None:
            hog.kill()
        try:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=60)
        except Exception:
            os.killpg(server.pid, signal.SIGKILL)

if __name__ == '__main__':
    main()
