# Advanced Systems Proof Ladder

These technologies should not be added to LinkedIn skills or headline text until
there is public code, a reproducible command, and a short explanation Aryan can
give without notes.

## Claim Levels

| Level | Meaning | Public wording |
|---|---|---|
| 0 | Read notes only | Do not list as a skill |
| 1 | Local scaffold or adapter exists | "benchmark adapter in progress" |
| 2 | Tests and one reproducible run pass | "built a reproducible benchmark for..." |
| 3 | Compared against a baseline with graphs | "benchmarked X against Y under Z" |
| 4 | Optimization changes behavior measurably | "reduced/increased metric by N% versus baseline" |

## Current Targets

| Technology | First proof artifact | Public claim allowed now |
|---|---|---|
| SGLang | serving benchmark adapter that emits `ServingBenchmarkResult` JSONL | No |
| TensorRT-LLM | serving benchmark adapter after Transformers and vLLM are stable | No |
| RDMA / RoCEv2 | RoCESim experiment showing congestion, PFC pause, or lossless-fabric tradeoff | No |
| eBPF | tiny observability lab that attaches to a real syscall or packet path and emits counters | No |
| Raft/Paxos | toy consensus is not enough; build a fault-injected replicated log with tests | No |
| custom CUDA kernels | first kernel should be layernorm or vector op with numerical tests and profiling notes | No |

## First Implementable Step

The first real code step is the serving result schema in `kvcacheforge_x.models`.
It lets every backend adapter report the same controlled fields:

- backend
- model
- GPU
- prompt tokens
- decode tokens
- concurrency
- TTFT p50/p95/p99
- latency p50/p95/p99
- tokens/sec
- peak VRAM
- KV memory
- GPU utilization
- cost per 1,000 generated tokens
- exact command

Missing counters must stay `null`. Do not estimate hardware counters just to fill
a table.

## Teach-Back Gate

Before adding any of these to public skills, Aryan must explain:

1. What was measured?
2. What was the baseline?
3. What workload and hardware were fixed?
4. What failed or remained unmeasured?
5. Why does the result prove the skill rather than only naming the tool?

