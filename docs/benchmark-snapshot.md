# Benchmark Snapshot

This is the current simulator smoke snapshot. It is useful for architecture
review and bottleneck reasoning, but it is not a public vLLM or Transformers
serving benchmark yet.

## Current Simulator Result

Workload: 3-request smoke trace.

Strategy: `compute-amplified`.

Baseline: `gpu-only-fifo-paged-lru`.

| Metric | Compute-amplified | Baseline | Delta |
|---|---:|---:|---:|
| TTFT p50 | 170.67 ms | 170.67 ms | 0.00% |
| P99 latency | 636.89 ms | 1270.61 ms | -49.88% |
| HBM stalls | 6.06% | 27.48% | -77.95% |
| Tokens per watt | 0.585352 | 0.275345 | +112.59% |
| Peak total KV memory | 1.905 GB | See generated baseline JSON | Reported per run |

## Visual Readout

Lower is better for latency and stalls.

```text
P99 latency
baseline           | ############################## 1270.61 ms
compute-amplified  | ###############                636.89 ms

HBM stalls
baseline           | ############################## 27.48%
compute-amplified  | #######                        6.06%
```

Higher is better for tokens per watt.

```text
Tokens per watt
baseline           | ##############                 0.275352
compute-amplified  | ############################## 0.585352
```

## Next Real Benchmark Gate

The next benchmark must run one public model against:

1. Hugging Face Transformers
2. vLLM

Required outputs:

- TTFT p50/p95/p99
- end-to-end latency p50/p95/p99
- output tokens/sec
- peak VRAM
- GPU utilization when available
- cost per 1,000 generated tokens
- exact command and hardware

