# KVCacheForge-X Architecture

## System Flow

```mermaid
flowchart LR
  trace[Public JSONL request trace] --> schema[Typed trace validation]
  schema --> runner[Benchmark runner]
  cluster[Cluster profile] --> runner
  strategy[Strategy config] --> runner

  runner --> scheduler[Scheduler policy]
  runner --> cache[KV cache policy]
  runner --> kernel[Kernel path model]
  runner --> remote[Remote prefix cache model]
  runner --> offload[LPX-style offload model]

  scheduler --> metrics[Request-level metrics]
  cache --> metrics
  kernel --> metrics
  remote --> metrics
  offload --> metrics

  metrics --> report[Markdown report]
  metrics --> json[JSON summaries]
  metrics --> matrix[Scenario matrix]
```

## Request Path

1. Load a real request trace with arrival time, prefix id, prompt tokens, decode tokens, tenant, priority, and SLA.
2. Validate every row before it reaches the simulator.
3. Assign each request to a worker using FIFO, prefix-locality, adaptive, or RL-proxy scheduling.
4. Check local and remote prefix reuse to estimate redundant prefill work avoided.
5. Estimate prefill, decode, KV memory, HBM stall, L2 hit rate, occupancy, energy, and tail latency.
6. Compare the strategy against `gpu-only-fifo-paged-lru`.
7. Emit JSON and Markdown artifacts for review.

## Bottleneck Model

```text
arrival burst
  -> queue depth
  -> scheduler choice
  -> prefix reuse or recompute
  -> KV working set growth
  -> HBM stall pressure
  -> decode latency and tail amplification
```

The simulator is intentionally explicit about which bottleneck is being modeled.
It is not a replacement for real vLLM, Transformers, SGLang, or TensorRT-LLM
measurements.

## Public Claim Boundary

Simulator numbers can support design decisions. Recruiter-facing performance
claims require real backend runs with fixed model, fixed workload buckets, exact
hardware, and reproducible commands.

