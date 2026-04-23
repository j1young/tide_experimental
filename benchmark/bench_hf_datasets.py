"""
Benchmark sglang server with HuggingFace datasets, logging output-token
throughput over wall-clock time.

Supported datasets:
  - FreedomIntelligence/alpaca-gpt4-korean
  - Aeala/ShareGPT_Vicuna_unfiltered
  - AI-MO/NuminaMath-CoT
  - theblackcat102/evol-codealpaca-v1
  - camel-ai/biology

Example:
    python3 bench_hf_datasets.py \
        --dataset AI-MO/NuminaMath-CoT \
        --num-prompts 200 \
        --concurrency 16 \
        --host 127.0.0.1 --port 30000
"""

import argparse
import asyncio
import json
import os
import random
import resource
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import aiohttp
import numpy as np
import requests
from tqdm.asyncio import tqdm
from transformers import AutoTokenizer

SUPPORTED_DATASETS = [
    "FreedomIntelligence/alpaca-gpt4-korean",
    "Aeala/ShareGPT_Vicuna_unfiltered",
    "AI-MO/NuminaMath-CoT",
    "theblackcat102/evol-codealpaca-v1",
    "camel-ai/biology",
]


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _extract_first_human_turn(conv) -> str:
    if not isinstance(conv, list):
        return ""
    for turn in conv:
        if not isinstance(turn, dict):
            continue
        role = turn.get("from") or turn.get("role") or ""
        if role in ("human", "user"):
            return (turn.get("value") or turn.get("content") or "").strip()
    return ""


def load_prompts(
    dataset_name: str,
    num_prompts: int,
    tokenizer,
    seed: int = 42,
    apply_chat_template: bool = False,
    max_prompt_tokens: Optional[int] = None,
) -> List[Tuple[str, int]]:
    """Return ``num_prompts`` (prompt_str, prompt_token_len) pairs."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Please install the datasets package: pip install datasets"
        ) from exc

    print(f"Loading dataset: {dataset_name}")

    raw_prompts: List[str] = []

    if dataset_name == "FreedomIntelligence/alpaca-gpt4-korean":
        ds = load_dataset(dataset_name, split="train")
        for ex in ds:
            # This dataset uses a conversations-style layout.
            if "conversations" in ex:
                p = _extract_first_human_turn(ex["conversations"])
            else:
                instr = (ex.get("instruction") or "").strip()
                inp = (ex.get("input") or "").strip()
                p = f"{instr}\n{inp}".strip() if inp else instr
            if p:
                raw_prompts.append(p)

    elif dataset_name == "Aeala/ShareGPT_Vicuna_unfiltered":
        ds = load_dataset(dataset_name, split="train")
        for ex in ds:
            conv = ex.get("conversations") or ex.get("conversation") or []
            p = _extract_first_human_turn(conv)
            if p:
                raw_prompts.append(p)

    elif dataset_name == "AI-MO/NuminaMath-CoT":
        ds = load_dataset(dataset_name, split="train")
        for ex in ds:
            p = (ex.get("problem") or "").strip()
            if p:
                raw_prompts.append(p)

    elif dataset_name == "theblackcat102/evol-codealpaca-v1":
        ds = load_dataset(dataset_name, split="train")
        for ex in ds:
            p = (ex.get("instruction") or ex.get("prompt") or "").strip()
            if p:
                raw_prompts.append(p)

    elif dataset_name == "camel-ai/biology":
        ds = load_dataset(dataset_name, split="train")
        for ex in ds:
            # camel-ai datasets put the user query in `message_1`.
            p = (ex.get("message_1") or ex.get("input") or "").strip()
            if p:
                raw_prompts.append(p)

    else:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}. "
            f"Choose from: {SUPPORTED_DATASETS}"
        )

    print(f"  loaded {len(raw_prompts)} candidate prompts")

    rng = random.Random(seed)
    rng.shuffle(raw_prompts)

    results: List[Tuple[str, int]] = []
    for p in raw_prompts:
        if len(results) >= num_prompts:
            break
        if apply_chat_template:
            try:
                p = tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
            except Exception:
                pass
        prompt_ids = tokenizer.encode(p)
        prompt_len = len(prompt_ids)
        if prompt_len < 2:
            continue
        if max_prompt_tokens is not None and prompt_len > max_prompt_tokens:
            continue
        results.append((p, prompt_len))

    if len(results) < num_prompts:
        print(
            f"  WARNING: only {len(results)} usable prompts "
            f"(requested {num_prompts})."
        )

    total_input = sum(pl for _, pl in results)
    print(f"  selected {len(results)} prompts, total input tokens: {total_input}")
    return results


# ---------------------------------------------------------------------------
# Shared state and time-series throughput logger
# ---------------------------------------------------------------------------

@dataclass
class SharedState:
    start_time: float = 0.0
    total_output_tokens: int = 0
    total_completed: int = 0
    total_failed: int = 0
    total_prompts: int = 0
    done: bool = False


@dataclass
class RequestResult:
    success: bool = False
    prompt_len: int = 0
    output_len: int = 0
    latency: float = 0.0
    ttft: float = 0.0
    error: str = ""
    generated_text: str = ""


async def throughput_logger(
    state: SharedState,
    interval: float,
    log_file_path: str,
):
    """Periodically log cumulative and interval output-token throughput."""
    records: List[Dict] = []
    prev_tokens = 0
    prev_time = state.start_time

    with open(log_file_path, "w") as f:
        f.write(
            "timestamp,elapsed_s,completed,failed,"
            "interval_output_tokens,cumulative_output_tokens,"
            "interval_output_throughput,cumulative_output_throughput\n"
        )
        f.flush()

        while not state.done:
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                break

            now = time.perf_counter()
            elapsed = now - state.start_time
            current_tokens = state.total_output_tokens
            interval_tokens = current_tokens - prev_tokens
            interval_duration = max(now - prev_time, 1e-9)
            interval_tput = interval_tokens / interval_duration
            cumulative_tput = (
                current_tokens / elapsed if elapsed > 0 else 0.0
            )
            timestamp = datetime.now().isoformat(timespec="seconds")

            print(
                f"[{elapsed:7.2f}s] "
                f"completed={state.total_completed}/{state.total_prompts} "
                f"failed={state.total_failed} "
                f"interval_tput={interval_tput:8.2f} tok/s "
                f"cumulative_tput={cumulative_tput:8.2f} tok/s",
                flush=True,
            )
            f.write(
                f"{timestamp},{elapsed:.3f},{state.total_completed},"
                f"{state.total_failed},{interval_tokens},{current_tokens},"
                f"{interval_tput:.4f},{cumulative_tput:.4f}\n"
            )
            f.flush()
            records.append({
                "timestamp": timestamp,
                "elapsed_s": elapsed,
                "completed": state.total_completed,
                "failed": state.total_failed,
                "interval_output_tokens": interval_tokens,
                "cumulative_output_tokens": current_tokens,
                "interval_output_throughput": interval_tput,
                "cumulative_output_throughput": cumulative_tput,
            })
            prev_tokens = current_tokens
            prev_time = now

    # Final row after the run finishes.
    now = time.perf_counter()
    elapsed = max(now - state.start_time, 1e-9)
    cumulative_tput = state.total_output_tokens / elapsed
    print(
        f"[{elapsed:7.2f}s] FINAL "
        f"completed={state.total_completed}/{state.total_prompts} "
        f"failed={state.total_failed} "
        f"cumulative_tput={cumulative_tput:8.2f} tok/s",
        flush=True,
    )
    return records


# ---------------------------------------------------------------------------
# Request-sending coroutine
# ---------------------------------------------------------------------------

def _build_session() -> aiohttp.ClientSession:
    timeout = aiohttp.ClientTimeout(total=6 * 60 * 60)
    return aiohttp.ClientSession(timeout=timeout, read_bufsize=10 * 1024**2)


async def send_sglang_request(
    session: aiohttp.ClientSession,
    api_url: str,
    prompt: str,
    prompt_len: int,
    max_new_tokens: int,
    ignore_eos: bool,
    state: SharedState,
    pbar: Optional[tqdm],
    headers: Dict[str, str],
) -> RequestResult:
    payload = {
        "text": prompt,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": ignore_eos,
        },
        "stream": True,
    }

    result = RequestResult(prompt_len=prompt_len)
    last_completion_tokens = 0
    start = time.perf_counter()
    ttft = 0.0
    generated_text = ""

    try:
        async with session.post(url=api_url, json=payload, headers=headers) as response:
            if response.status != 200:
                result.error = (
                    f"HTTP {response.status}: {response.reason or ''}"
                )
                state.total_failed += 1
                if pbar is not None:
                    pbar.update(1)
                return result

            async for chunk_bytes in response.content:
                chunk_bytes = chunk_bytes.strip()
                if not chunk_bytes:
                    continue
                chunk = chunk_bytes.decode("utf-8")
                if chunk.startswith("data:"):
                    chunk = chunk[len("data:"):].lstrip()
                if chunk == "[DONE]" or not chunk:
                    continue
                try:
                    data = json.loads(chunk)
                except json.JSONDecodeError:
                    continue

                if "text" in data and data["text"]:
                    if ttft == 0.0:
                        ttft = time.perf_counter() - start
                        result.ttft = ttft
                    generated_text = data["text"]
                    completion_tokens = (
                        data.get("meta_info", {}).get("completion_tokens", 0)
                    )
                    if completion_tokens > last_completion_tokens:
                        delta = completion_tokens - last_completion_tokens
                        state.total_output_tokens += delta
                        last_completion_tokens = completion_tokens

        result.latency = time.perf_counter() - start
        result.generated_text = generated_text
        result.output_len = last_completion_tokens
        result.success = True
        state.total_completed += 1
    except Exception:
        result.error = "".join(traceback.format_exception(*sys.exc_info()))
        state.total_failed += 1

    if pbar is not None:
        pbar.update(1)
    return result


# ---------------------------------------------------------------------------
# Benchmark orchestration
# ---------------------------------------------------------------------------

async def run_benchmark(args):
    tokenizer_id = args.tokenizer or args.model
    if tokenizer_id is None:
        raise ValueError("Either --model or --tokenizer must be provided.")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)

    prompts = load_prompts(
        dataset_name=args.dataset,
        num_prompts=args.num_prompts,
        tokenizer=tokenizer,
        seed=args.seed,
        apply_chat_template=args.apply_chat_template,
        max_prompt_tokens=args.max_prompt_tokens,
    )
    if not prompts:
        raise RuntimeError("No prompts to send.")

    base_url = args.base_url or f"http://{args.host}:{args.port}"
    api_url = f"{base_url}/generate"

    # Resolve the served model name if needed (for display only).
    if args.model is None:
        try:
            r = requests.get(f"{base_url}/v1/models", timeout=10)
            data = r.json().get("data", [])
            if data:
                args.model = data[0]["id"]
        except Exception:
            pass

    headers: Dict[str, str] = {}
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Output paths
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_tag = args.dataset.replace("/", "_")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_tag = (
        f"{dataset_tag}_n{args.num_prompts}_c{args.concurrency}_{ts}"
    )
    throughput_csv = out_dir / f"throughput_{run_tag}.csv"
    summary_json = out_dir / f"summary_{run_tag}.json"
    details_jsonl = out_dir / f"details_{run_tag}.jsonl"

    print(f"\nConfig:")
    print(f"  api_url            = {api_url}")
    print(f"  model              = {args.model}")
    print(f"  dataset            = {args.dataset}")
    print(f"  num_prompts        = {args.num_prompts}")
    print(f"  concurrency        = {args.concurrency}")
    print(f"  max_new_tokens     = {args.max_new_tokens}")
    print(f"  log_interval (s)   = {args.log_interval}")
    print(f"  throughput log CSV = {throughput_csv}")
    print(f"  summary JSON       = {summary_json}")
    print(f"  details JSONL      = {details_jsonl}")
    print()

    state = SharedState(total_prompts=len(prompts))
    semaphore = asyncio.Semaphore(args.concurrency)

    async def guarded_send(session, prompt, prompt_len, pbar):
        async with semaphore:
            return await send_sglang_request(
                session=session,
                api_url=api_url,
                prompt=prompt,
                prompt_len=prompt_len,
                max_new_tokens=args.max_new_tokens,
                ignore_eos=not args.disable_ignore_eos,
                state=state,
                pbar=pbar,
                headers=headers,
            )

    async with _build_session() as session:
        # Warmup
        if args.warmup_requests > 0:
            print(f"Warming up with {args.warmup_requests} request(s)...")
            warmup_tasks = [
                asyncio.create_task(
                    send_sglang_request(
                        session=session,
                        api_url=api_url,
                        prompt=prompts[0][0],
                        prompt_len=prompts[0][1],
                        max_new_tokens=min(32, args.max_new_tokens),
                        ignore_eos=not args.disable_ignore_eos,
                        state=SharedState(),  # discard counters
                        pbar=None,
                        headers=headers,
                    )
                )
                for _ in range(args.warmup_requests)
            ]
            warmup_results = await asyncio.gather(*warmup_tasks)
            if not any(r.success for r in warmup_results):
                raise RuntimeError(
                    f"Warmup failed. First error: {warmup_results[0].error}"
                )
            print("Warmup complete.\n")

        pbar = None if args.disable_tqdm else tqdm(total=len(prompts))

        state.start_time = time.perf_counter()
        logger_task = asyncio.create_task(
            throughput_logger(state, args.log_interval, str(throughput_csv))
        )

        tasks = [
            asyncio.create_task(guarded_send(session, p, pl, pbar))
            for (p, pl) in prompts
        ]
        results = await asyncio.gather(*tasks)
        duration = time.perf_counter() - state.start_time

        state.done = True
        await logger_task

        if pbar is not None:
            pbar.close()

    # Summary
    total_input = sum(r.prompt_len for r in results if r.success)
    total_output = sum(r.output_len for r in results if r.success)
    ttfts = [r.ttft for r in results if r.success and r.ttft > 0]
    latencies = [r.latency for r in results if r.success]

    def _safe(fn, arr, default=0.0):
        return float(fn(arr)) if len(arr) else default

    summary = {
        "backend": "sglang",
        "model": args.model,
        "dataset": args.dataset,
        "num_prompts": args.num_prompts,
        "concurrency": args.concurrency,
        "duration_s": duration,
        "completed": state.total_completed,
        "failed": state.total_failed,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "request_throughput_req_s": state.total_completed / duration if duration > 0 else 0.0,
        "output_token_throughput_tok_s": total_output / duration if duration > 0 else 0.0,
        "input_token_throughput_tok_s": total_input / duration if duration > 0 else 0.0,
        "mean_ttft_ms": _safe(np.mean, ttfts) * 1000,
        "median_ttft_ms": _safe(np.median, ttfts) * 1000,
        "p99_ttft_ms": _safe(lambda a: np.percentile(a, 99), ttfts) * 1000,
        "mean_e2e_latency_ms": _safe(np.mean, latencies) * 1000,
        "median_e2e_latency_ms": _safe(np.median, latencies) * 1000,
        "p99_e2e_latency_ms": _safe(lambda a: np.percentile(a, 99), latencies) * 1000,
    }

    print("\n" + "=" * 60)
    print(f"{'Benchmark Result':^60}")
    print("=" * 60)
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k:<40} {v:.4f}")
        else:
            print(f"  {k:<40} {v}")
    print("=" * 60)

    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    with open(details_jsonl, "w") as f:
        for r in results:
            f.write(json.dumps({
                "success": r.success,
                "prompt_len": r.prompt_len,
                "output_len": r.output_len,
                "latency_s": r.latency,
                "ttft_s": r.ttft,
                "error": r.error[:500] if r.error else "",
            }) + "\n")

    print(f"\nSaved throughput log: {throughput_csv}")
    print(f"Saved summary:        {summary_json}")
    print(f"Saved per-request:    {details_jsonl}")


def set_ulimit(target_soft_limit: int = 65535) -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < target_soft_limit:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target_soft_limit, hard))
        except ValueError as e:
            print(f"Failed to raise RLIMIT_NOFILE: {e}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark an sglang server with HuggingFace datasets.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=SUPPORTED_DATASETS,
        help="HuggingFace dataset name.",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        required=True,
        help="Number of prompts to send.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        required=True,
        help="Maximum number of in-flight requests.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Full base URL; overrides --host/--port if set.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Served model name. If omitted, it is fetched from /v1/models.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="HF tokenizer id/path. Defaults to --model.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="max_new_tokens for every request.",
    )
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=None,
        help="Drop prompts longer than this after tokenization.",
    )
    parser.add_argument(
        "--apply-chat-template",
        action="store_true",
        help="Wrap the raw prompt with the tokenizer's chat template.",
    )
    parser.add_argument(
        "--disable-ignore-eos",
        action="store_true",
        help="Do not force ignore_eos (default: ignore_eos=True).",
    )
    parser.add_argument(
        "--log-interval",
        type=float,
        default=1.0,
        help="Throughput logging interval in seconds.",
    )
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=1,
        help="Number of warmup requests before measurement starts.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./bench_results",
        help="Directory for throughput CSV / summary JSON / details JSONL.",
    )
    parser.add_argument(
        "--disable-tqdm",
        action="store_true",
        help="Disable the tqdm progress bar.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_ulimit()
    random.seed(args.seed)
    np.random.seed(args.seed)
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
