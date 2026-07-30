# Performance Benchmark Publication Plan

## Priority

KVCacheForge-X should become the flagship AI-systems proof only after it publishes
real serving measurements. Simulator reports are useful for design iteration, but
public claims must come from repeatable runs against real inference backends.

## Claim Standard

Do not write "optimized KV cache" as the main claim. Publish tables and plots that
show:

- TTFT p50, p95, p99
- end-to-end latency p50, p95, p99
- output tokens per second
- peak VRAM
- KV memory footprint
- VRAM reduction versus baseline
- batch scaling from batch 1 through the largest stable batch
- cost per 1,000 generated tokens
- GPU utilization
- before versus after deltas

Every number must include:

- model name and parameter count
- quantization mode
- GPU model
- driver, CUDA, and library versions
- prompt length and decode length distribution
- concurrency and batch settings
- warmup count and measured iteration count
- exact command used to reproduce the run

## Baseline Order

Start with the baselines that are realistic to run locally or on one rented GPU:

1. Hugging Face Transformers
2. vLLM
3. llama.cpp, only for CPU or quantized local inference comparisons
4. SGLang
5. TensorRT-LLM, only after the previous baselines are reproducible

The first public benchmark should compare Hugging Face Transformers and vLLM
before any custom KV strategy. That establishes the measurement harness.

## First Public Workload

Use a public trace, not Brain documents:

- ShareGPT-style chat trace
- fixed prompt-token buckets: 512, 2k, 8k, 16k
- fixed decode-token buckets: 64, 128, 256
- concurrency levels: 1, 4, 8, 16, 32

Private Brain-derived traces can stay local for design work, but they should not
be the public proof artifact.

## Results Contract

Every backend adapter should emit one JSONL row per measured run. The typed
contract is `ServingBenchmarkResult` in `kvcacheforge_x.models`.

```json
{
  "backend": "vllm",
  "model": "meta-llama/Llama-3.1-8B-Instruct",
  "gpu": "NVIDIA L4",
  "prompt_tokens": 2048,
  "decode_tokens": 128,
  "concurrency": 8,
  "ttft_ms_p50": 0.0,
  "ttft_ms_p95": 0.0,
  "latency_ms_p50": 0.0,
  "latency_ms_p95": 0.0,
  "tokens_per_second": 0.0,
  "peak_vram_gb": 0.0,
  "kv_memory_gb": 0.0,
  "gpu_utilization_pct": 0.0,
  "cost_per_1k_tokens_usd": 0.0,
  "command": "..."
}
```

Missing hardware counters should be `null`, not estimated.

Advanced backend and systems claims are gated by
`docs/advanced-systems-proof-ladder.md`.

## Graphs To Publish

The public README should show these first:

- latency versus concurrency
- TTFT versus prompt length
- tokens/sec versus batch size
- peak VRAM versus prompt length
- cost per 1,000 tokens by backend
- before versus after bar chart for the winning optimization

The first chart that matters most:

```text
Backend comparison at fixed model, prompt length, decode length, and concurrency
```

If those controls are not fixed, the comparison is not meaningful.

## Custom Kernel Lane

Do not start with a large custom attention implementation. The first kernel should
be small enough to explain from memory:

1. custom Triton layernorm
2. inspect generated PTX or LLVM IR
3. benchmark against PyTorch layernorm
4. report occupancy, memory bandwidth, and numerical error
5. only then move to fused activation or attention-adjacent kernels

The teach-back gate for the first kernel:

- What memory is read and written?
- Which axis is reduced?
- Why does block size affect occupancy?
- Where can memory coalescing fail?
- What numerical tolerance is acceptable?

## Publication Sequence

1. Add result schema and validation tests.
2. Add Hugging Face Transformers adapter.
3. Add vLLM adapter.
4. Run one public model on one GPU with fixed workload buckets.
5. Generate plots from JSONL results.
6. Publish a benchmark report with exact commands and hardware.
7. Add one KV optimization or serving strategy and rerun the same matrix.
8. Only then write resume bullets with percentage improvements.

## Resume Claim Template

Use this only after real results exist:

```text
Benchmarked [model] inference across [backend list] on [GPU], measuring TTFT,
p95 latency, tokens/sec, peak VRAM, and cost per 1,000 tokens; [implementation]
reduced [metric] by [X%] versus [baseline] under [workload condition].
```
