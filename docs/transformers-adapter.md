# Hugging Face Transformers Adapter

This is the first real serving-backend adapter for the public benchmark lane.
It does not claim an optimization. It establishes a controlled baseline runner.

## Run

```bash
python3 benchmarks/serve_transformers.py \
  --model distilgpt2 \
  --prompts workloads/smoke_prompts.txt \
  --decode-tokens 32 \
  --concurrency 1 \
  --warmup-iterations 1 \
  --measured-iterations 3 \
  --output reports/generated/serving/transformers.jsonl \
  --cpu
```

Use a GPU model only after the CPU smoke path works.

## Output

The adapter appends one `ServingBenchmarkResult` JSON row per run. It records:

- backend
- model
- GPU or CPU device name
- prompt tokens
- decode tokens
- concurrency
- TTFT p50/p95/p99
- latency p50/p95/p99
- tokens/sec
- peak VRAM when CUDA is available
- exact command

## Measurement Boundary

The adapter measures first-token latency with a separate `max_new_tokens=1`
generation pass. That makes the number reproducible, but it is not identical to
streaming-server TTFT from vLLM or SGLang. GPU utilization and KV memory stay
`null` until a profiler-backed path is added.

## Next Adapter

After this runner produces a real JSONL artifact, add the vLLM adapter with the
same `ServingBenchmarkResult` output contract. SGLang and TensorRT-LLM stay
behind the proof ladder until the first two baselines are stable.
