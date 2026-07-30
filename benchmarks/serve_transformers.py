from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from statistics import median, quantiles

from kvcacheforge_x.models import ServingBackend, ServingBenchmarkResult


def percentile(values: list[float], pct: int) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    if len(values) == 1:
        return values[0]
    if pct == 50:
        return median(values)
    buckets = quantiles(values, n=100, method="inclusive")
    return buckets[pct - 1]


def load_prompts(path: Path, prompt_count: int) -> list[str]:
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not prompts:
        raise ValueError("prompt file must contain at least one non-empty prompt")
    while len(prompts) < prompt_count:
        prompts.extend(prompts)
    return prompts[:prompt_count]


def gpu_name(torch_module) -> str:
    if torch_module.cuda.is_available():
        return torch_module.cuda.get_device_name(0)
    return platform.processor() or platform.machine() or "cpu"


def cuda_memory_gb(torch_module) -> float | None:
    if not torch_module.cuda.is_available():
        return None
    return torch_module.cuda.max_memory_allocated() / (1024**3)


def run_benchmark(args: argparse.Namespace) -> ServingBenchmarkResult:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Missing serving dependencies. Install with: "
            "python3 -m pip install 'transformers>=4.44' 'torch>=2.3'"
        ) from exc

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.to(device)
    model.eval()

    prompts = load_prompts(args.prompts, args.concurrency)
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
    encoded = {key: value.to(device) for key, value in encoded.items()}

    def timed_generate(max_new_tokens: int) -> float:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1000.0

    for _ in range(args.warmup_iterations):
        timed_generate(max_new_tokens=min(args.decode_tokens, 8))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    ttft_ms: list[float] = []
    latency_ms: list[float] = []
    for _ in range(args.measured_iterations):
        ttft_ms.append(timed_generate(max_new_tokens=1))
        latency_ms.append(timed_generate(max_new_tokens=args.decode_tokens))

    total_generated_tokens = args.decode_tokens * args.concurrency * args.measured_iterations
    total_decode_seconds = sum(latency_ms) / 1000.0
    tokens_per_second = total_generated_tokens / total_decode_seconds
    peak_vram = cuda_memory_gb(torch)

    return ServingBenchmarkResult(
        backend=ServingBackend.HUGGING_FACE_TRANSFORMERS,
        model=args.model,
        gpu=gpu_name(torch),
        prompt_tokens=int(encoded["input_ids"].shape[1]),
        decode_tokens=args.decode_tokens,
        concurrency=args.concurrency,
        ttft_ms_p50=percentile(ttft_ms, 50),
        ttft_ms_p95=percentile(ttft_ms, 95),
        ttft_ms_p99=percentile(ttft_ms, 99),
        latency_ms_p50=percentile(latency_ms, 50),
        latency_ms_p95=percentile(latency_ms, 95),
        latency_ms_p99=percentile(latency_ms, 99),
        tokens_per_second=tokens_per_second,
        peak_vram_gb=peak_vram,
        kv_memory_gb=None,
        gpu_utilization_pct=None,
        cost_per_1k_tokens_usd=args.cost_per_1k_tokens_usd,
        warmup_iterations=args.warmup_iterations,
        measured_iterations=args.measured_iterations,
        command=" ".join(args.raw_command),
        notes=(
            "Transformers adapter measures first-token latency with a separate "
            "max_new_tokens=1 pass. GPU utilization and KV memory require a "
            "profiler-backed run and are left null here."
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Hugging Face Transformers generation.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--warmup-iterations", type=int, default=1)
    parser.add_argument("--measured-iterations", type=int, default=5)
    parser.add_argument("--cost-per-1k-tokens-usd", type=float, default=None)
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    parser.add_argument("--output", type=Path, default=Path("reports/generated/serving/transformers.jsonl"))
    args = parser.parse_args()
    if args.decode_tokens <= 0:
        parser.error("--decode-tokens must be positive")
    if args.concurrency <= 0:
        parser.error("--concurrency must be positive")
    if args.warmup_iterations < 0:
        parser.error("--warmup-iterations must be non-negative")
    if args.measured_iterations <= 0:
        parser.error("--measured-iterations must be positive")
    args.raw_command = sys.argv
    return args


def main() -> None:
    args = parse_args()
    result = run_benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result.model_dump(mode="json"), sort_keys=True) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
