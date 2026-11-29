"""Adaptive, shared-GPU GSM8K rollout used by vla_roll_outs.ipynb."""

from __future__ import annotations

import atexit
import csv
from importlib.metadata import entry_points
import json
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI


SMALL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DIFFUSION_MODEL = "google/diffusiongemma-26B-A4B-it"
SMALL_QUESTION_COUNT = 10
DIFFUSION_QUESTION_COUNT = 200
GPU_POLL_SECONDS = 20
GPU_MAX_USED_GB = 2.0
GPU_MAX_UTILIZATION = 15
SMALL_GPU_UTILIZATION = 0.25
DIFFUSION_GPU_UTILIZATION = 0.80
SERVER_START_TIMEOUT_SECONDS = 1800
REQUEST_TIMEOUT_SECONDS = 300
OUTPUT_DIR = Path("runs/vla_roll_outs")
_ACTIVE_SERVER: tuple[subprocess.Popen[bytes], object, int, Path] | None = None


def gpu_status() -> list[dict[str, float | int]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,memory.free,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    rows = []
    for fields in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        index, used_mb, free_mb, total_mb, utilization = map(int, fields)
        rows.append(
            {
                "index": index,
                "used_gb": used_mb / 1024,
                "free_gb": free_mb / 1024,
                "total_gb": total_mb / 1024,
                "utilization": utilization,
            }
        )
    if not rows:
        raise RuntimeError("nvidia-smi returned no GPUs")
    return rows


def is_idle_gpu(gpu: dict[str, float | int]) -> bool:
    return (
        float(gpu["used_gb"]) <= GPU_MAX_USED_GB
        and int(gpu["utilization"]) <= GPU_MAX_UTILIZATION
    )


def describe_gpus(rows: list[dict[str, float | int]]) -> str:
    return " | ".join(
        f"GPU {gpu['index']}: {gpu['free_gb']:.1f}/{gpu['total_gb']:.1f} GB free, "
        f"{gpu['utilization']}% util"
        for gpu in rows
    )


def wait_for_gpus(count: int) -> list[int]:
    print(
        f"Waiting for {count} idle GPU(s) "
        f"(used <= {GPU_MAX_USED_GB:.0f} GB and utilization <= {GPU_MAX_UTILIZATION}%).",
        flush=True,
    )
    last_report = 0.0
    while True:
        rows = gpu_status()
        available = sorted(
            (gpu for gpu in rows if is_idle_gpu(gpu)),
            key=lambda gpu: float(gpu["free_gb"]),
            reverse=True,
        )
        if len(available) >= count:
            selected = [int(gpu["index"]) for gpu in available[:count]]
            print(f"Selected GPU(s) {selected}: {describe_gpus(available[:count])}", flush=True)
            return selected
        now = time.monotonic()
        if now - last_report >= 60:
            print(
                f"Still waiting ({len(available)}/{count} idle GPU(s)). "
                f"{describe_gpus(rows)}",
                flush=True,
            )
            last_report = now
        time.sleep(GPU_POLL_SECONDS)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def log_tail(path: Path, lines: int = 30) -> str:
    if not path.exists():
        return "(server log was not created)"
    return "".join(path.read_text(errors="replace").splitlines(keepends=True)[-lines:])


def stop_server(process: subprocess.Popen[bytes], log_file) -> None:
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)
    log_file.close()


def stop_active_server() -> None:
    global _ACTIVE_SERVER
    if _ACTIVE_SERVER is None:
        return
    process, log_file, port, _ = _ACTIVE_SERVER
    _ACTIVE_SERVER = None
    print(f"Stopping DiffusionGemma server on port {port}.", flush=True)
    stop_server(process, log_file)


atexit.register(stop_active_server)


def _handle_kernel_termination(signum, frame) -> None:
    stop_active_server()
    previous = _PREVIOUS_SIGTERM_HANDLER
    if callable(previous):
        previous(signum, frame)
    else:
        raise SystemExit(128 + signum)


_PREVIOUS_SIGTERM_HANDLER = signal.getsignal(signal.SIGTERM)
signal.signal(signal.SIGTERM, _handle_kernel_termination)


def start_server(
    *,
    label: str,
    model: str,
    gpu_ids: list[int],
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    max_num_seqs: int,
    extra_args: list[str] | None = None,
    keep_until_kernel_exit: bool = False,
) -> tuple[subprocess.Popen[bytes], object, int, Path]:
    global _ACTIVE_SERVER
    executable = shutil.which("vllm")
    if executable is None:
        raise RuntimeError(
            f"vllm executable not found in {sys.executable}'s environment; "
            "select the .venv-vllm / anlp-vllm notebook kernel."
        )

    port = free_port()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_DIR / f"{label}_server.log"
    log_file = log_path.open("w")
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("DG_"):
            env.pop(key)
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(map(str, gpu_ids)),
        DG_TP_SAFE_TILES="1" if tensor_parallel_size > 1 else "0",
    )

    command = [
        executable,
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        *(extra_args or []),
    ]
    print(f"Starting {label}: {model} on GPU(s) {gpu_ids}", flush=True)
    try:
        process = subprocess.Popen(
            command,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except BaseException:
        log_file.close()
        raise
    if keep_until_kernel_exit:
        _ACTIVE_SERVER = (process, log_file, port, log_path)
    deadline = time.monotonic() + SERVER_START_TIMEOUT_SECONDS
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    f"{label} server exited with code {process.returncode}.\n"
                    f"Last log lines:\n{log_tail(log_path)}"
                )
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=5
                ) as response:
                    if response.status == 200:
                        if tensor_parallel_size > 1:
                            log_text = log_path.read_text(errors="replace")
                            if "sampler hooks: tp_safe_tiles=True" not in log_text:
                                time.sleep(5)
                                continue
                        print(f"{label} server is healthy on port {port}.", flush=True)
                        return process, log_file, port, log_path
            except (TimeoutError, urllib.error.URLError):
                pass
            time.sleep(5)
        raise TimeoutError(
            f"{label} server did not become healthy within "
            f"{SERVER_START_TIMEOUT_SECONDS // 60} minutes.\n"
            f"Last log lines:\n{log_tail(log_path)}"
        )
    except BaseException:
        if _ACTIVE_SERVER is not None and _ACTIVE_SERVER[0] is process:
            _ACTIVE_SERVER = None
        stop_server(process, log_file)
        raise


def answer_number(text: str) -> str | None:
    numbers = re.findall(r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?", text or "")
    return numbers[-1].replace(",", "") if numbers else None


def is_correct(prediction: str | None, answer: str) -> bool:
    gold = answer.split("####")[-1].strip().replace(",", "")
    try:
        return prediction is not None and abs(float(prediction) - float(gold)) < 1e-6
    except ValueError:
        return False


def benchmark(
    *,
    label: str,
    model: str,
    port: int,
    questions,
    concurrency: int,
) -> dict[str, float | int | str]:
    client = OpenAI(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key="local-vllm",
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=0,
    )

    def run_one(example: dict) -> dict[str, float | int | bool]:
        start = time.perf_counter()
        response = client.chat.completions.create(
            model=model,
            max_tokens=256,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"{example['question']}\n"
                        "Solve the problem and put the final numerical answer on the last line."
                    ),
                }
            ],
        )
        elapsed = time.perf_counter() - start
        text = response.choices[0].message.content or ""
        return {
            "seconds": elapsed,
            "tokens": response.usage.completion_tokens if response.usage else 0,
            "correct": is_correct(answer_number(text), example["answer"]),
        }

    started = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            measurements = list(executor.map(run_one, questions))
    finally:
        client.close()

    elapsed = time.perf_counter() - started
    latencies = sorted(float(item["seconds"]) for item in measurements)
    total_tokens = sum(int(item["tokens"]) for item in measurements)
    result: dict[str, float | int | str] = {
        "phase": label,
        "model": model,
        "questions": len(measurements),
        "accuracy": sum(bool(item["correct"]) for item in measurements) / len(measurements),
        "elapsed_seconds": elapsed,
        "mean_latency_seconds": statistics.mean(latencies),
        "p50_latency_seconds": latencies[len(latencies) // 2],
        "p90_latency_seconds": latencies[min(len(latencies) - 1, int(0.9 * len(latencies)))],
        "completion_tokens_per_second": total_tokens / elapsed if elapsed else 0.0,
    }
    print(
        f"{label}: {result['questions']} questions, accuracy "
        f"{result['accuracy']:.3f}, {result['elapsed_seconds']:.1f}s, "
        f"{result['completion_tokens_per_second']:.1f} completion tokens/s.",
        flush=True,
    )
    return result


def run_phase(
    *,
    label: str,
    model: str,
    gpu_ids: list[int],
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    max_num_seqs: int,
    questions,
    concurrency: int,
    extra_args: list[str] | None = None,
    leave_running: bool = False,
) -> None:
    global _ACTIVE_SERVER
    if leave_running and _ACTIVE_SERVER is not None:
        raise RuntimeError(
            "A rollout server is already active in this kernel. "
            "Stop it with stop_active_server() before starting another."
        )
    process, log_file, port, log_path = start_server(
        label=label,
        model=model,
        gpu_ids=gpu_ids,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        extra_args=extra_args,
        keep_until_kernel_exit=leave_running,
    )
    completed = False
    try:
        result = benchmark(
            label=label,
            model=model,
            port=port,
            questions=questions,
            concurrency=concurrency,
        )
        result.update(
            gpu_ids=gpu_ids,
            tensor_parallel_size=tensor_parallel_size,
            server_log=str(log_path),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with (OUTPUT_DIR / "results.jsonl").open("a") as output:
            output.write(json.dumps(result) + "\n")
        print(f"Recorded results in {OUTPUT_DIR / 'results.jsonl'}", flush=True)
        completed = True
        if leave_running:
            print(
                f"DiffusionGemma remains loaded on GPU(s) {gpu_ids} at "
                f"http://127.0.0.1:{port}/v1 until this kernel shuts down. "
                "Use stop_active_server() to release the GPUs sooner.",
                flush=True,
            )
    finally:
        if not (leave_running and completed):
            if _ACTIVE_SERVER is not None and _ACTIVE_SERVER[0] is process:
                _ACTIVE_SERVER = None
            print(f"Stopping {label} server and releasing its GPU(s).", flush=True)
            stop_server(process, log_file)


def main() -> None:
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError("nvidia-smi is unavailable; this notebook needs NVIDIA GPUs.")
    if shutil.which("vllm") is None:
        raise RuntimeError(
            f"vllm is unavailable in {sys.executable}; select the .venv-vllm / "
            "anlp-vllm notebook kernel."
        )
    if not any(ep.name == "dg_topk" for ep in entry_points(group="vllm.general_plugins")):
        raise RuntimeError(
            "The dg_topk vLLM plugin is not installed. Install the project plugin in "
            ".venv-vllm before running the two-GPU DiffusionGemma phase."
        )

    print(f"Python: {sys.executable}", flush=True)
    print("Loading GSM8K test examples (up to 200).", flush=True)
    gsm = load_dataset("openai/gsm8k", "main", split="test[:200]")
    examples = [gsm[i] for i in range(DIFFUSION_QUESTION_COUNT)]

    one_gpu = wait_for_gpus(1)
    run_phase(
        label="single_gpu_smoke",
        model=SMALL_MODEL,
        gpu_ids=one_gpu,
        tensor_parallel_size=1,
        gpu_memory_utilization=SMALL_GPU_UTILIZATION,
        max_model_len=2048,
        max_num_seqs=2,
        questions=examples[:SMALL_QUESTION_COUNT],
        concurrency=1,
    )

    two_gpus = wait_for_gpus(2)
    run_phase(
        label="diffusiongemma_gsm8k_200",
        model=DIFFUSION_MODEL,
        gpu_ids=two_gpus,
        tensor_parallel_size=2,
        gpu_memory_utilization=DIFFUSION_GPU_UTILIZATION,
        max_model_len=4096,
        max_num_seqs=4,
        questions=examples[:DIFFUSION_QUESTION_COUNT],
        concurrency=4,
        extra_args=["--attention-backend", "TRITON_ATTN", "--enforce-eager"],
        leave_running=True,
    )
    print(
        "Both phases finished. The DiffusionGemma server is still loaded; "
        "restart/shut down this kernel to release its GPUs.",
        flush=True,
    )


if __name__ == "__main__":
    main()
