# KVCacheForge-X

Production-grade KV cache bottleneck benchmark and compute amplification platform for modern LLM inference.

This project is the missing layer between `kvcache-bench` and cluster control planes like `NimbusMesh-X`.

- `kvcache-bench` answers which eviction policy preserves quality inside one node.
- `KVCacheForge-X` answers where KV becomes the actual bottleneck across cache policy, scheduler policy, kernel path, remote prefix locality, and LPX-style FFN offload.

## Gap

Current LLM serving work usually improves one subsystem at a time:

- `LayerKV` treats KV memory pressure as a scheduler and layer-management problem.
- `Preble` co-optimizes prompt reuse and load balancing.
- `FlowKV` and `KVDirect` attack disaggregated prefill/decode transfer.

What is still missing is an integrated lab that proves how much effective compute can be reclaimed from the same GPU fleet when those levers are tuned together under realistic burst traffic and prefix-sharing workloads.

## What This Repo Implements Now

- Typed workload schemas for ShareGPT-style, coding-assistant, enterprise QA, and long-context traces
- Pluggable cache policies: paged LRU, prefix-priority, SLA-priority, burst-reserve
- Scheduler policies: FIFO, prefix-locality, adaptive orchestrator, RL-style heuristic proxy
- Quantized KV modeling with memory relief and quality guardrail estimates
- Remote shared cache model with RDMA and SmartNIC-prefetch penalty reduction
- LPX-style FFN offload model for heterogeneous GPU/LPX decode paths
- Kernel-path model for persistent attention, async copy, gather fusion, CUDA Graph replay, and SWA
- Benchmark runner that reports TTFT, TPOT, p95/p99 latency, throughput, cache hit rate, fragmentation, HBM stalls, GPU busy percentage, users per GPU, tokens per watt, and decode efficiency
- Iterative tuning engine that ranks candidate strategies and emits bottleneck-aware recommendations

## Publication Gate

The simulator is a design lab, not a public performance claim by itself. Public
resume or recruiter-facing claims should come from real serving runs against
recognizable baselines such as Hugging Face Transformers and vLLM, with exact
hardware, workload, and command details.

Publication plan: `docs/performance-benchmark-publication-plan.md`.

- Architecture: `docs/architecture.md`
- Current simulator benchmark snapshot: `docs/benchmark-snapshot.md`
- Advanced systems proof ladder: `docs/advanced-systems-proof-ladder.md`
- Hugging Face Transformers adapter: `docs/transformers-adapter.md`

## Real Data Requirement

No toy trace files are bundled in the repo. The platform is built to ingest real traces.

Drop these into `workloads/`:

- `sharegpt_trace.jsonl`
- `coding_assistant_trace.jsonl`
- `enterprise_doc_qa_trace.jsonl`
- `conversation_memory_trace.jsonl`
- `burst_storm_trace.jsonl`

Each record must include:

- `request_id`
- `arrived_at_ms`
- `prefix_id`
- `prompt_tokens`
- `decode_tokens`
- `tenant`
- `priority`
- `sla_ms`
- `streaming`

Cluster and strategy configs live in `deploy/`.

## Quick Start

```bash
cd /Users/srini/KVCacheForge-X
python3 -m pytest

# Benchmark one trace with the example cluster and strategy.
python3 -m kvcacheforge_x.cli benchmark \
  workloads/sharegpt_trace.jsonl \
  --cluster deploy/cluster_profile.example.json \
  --strategy deploy/strategy.example.json \
  --output-dir reports/generated/sharegpt

# Run the autotuner against the same trace.
python3 -m kvcacheforge_x.cli tune \
  workloads/sharegpt_trace.jsonl \
  --cluster deploy/cluster_profile.example.json \
  --output-dir reports/generated/sharegpt-tune

# Run the paper-backed strategy matrix across scenario stress packs.
python3 -m kvcacheforge_x.cli matrix \
  workloads/sharegpt_trace.jsonl \
  --cluster deploy/cluster_profile.example.json \
  --strategy deploy/strategy.example.json \
  --scenarios deploy/scenarios.example.json \
  --output-dir reports/generated/sharegpt-matrix

# Summarize the best next iteration across the same scenarios.
python3 -m kvcacheforge_x.cli iterate \
  workloads/sharegpt_trace.jsonl \
  --cluster deploy/cluster_profile.example.json \
  --strategy deploy/strategy.example.json \
  --scenarios deploy/scenarios.example.json \
  --output-dir reports/generated/sharegpt-iteration
```

## Paper-Backed Strategy Packs

The repo now generates research-grounded strategy packs before tuning or scenario sweeps:

- `preble-stateful-router`: stateful prompt-locality routing and predictive warming for shared-prefix workloads
- `layerkv-slo-memory`: long-context memory-pressure relief with SLO-aware decode reservation
- `flowkv-load-aware-disagg`: disaggregated prefill/decode with lower transfer penalty and load-aware routing
- `kvdirect-pull-transfer`: pull-oriented remote KV transfer with stronger RDMA assumptions
- `nim-ifb-pagedattention`: in-flight batching, paged KV management, and replay-friendly kernels under a latency budget
- `forge-compute-amplified`: fused profile that combines reuse, memory relief, transfer tuning, and LPX offload

These packs are derived from the local Brain notes for `Preble`, `LayerKV`, `FlowKV`, `KVDirect`, and the raw NVIDIA inference optimization notes.

## Master Build Prompt

```text
Project: KVCacheForge-X
Gap: Existing inference systems improve cache policy, scheduler policy, or disaggregated transfer in isolation, but fail to prove how much effective compute can be unlocked when KV reuse, scheduling, quantization, kernel tuning, and LPX-style FFN offload are co-optimized under bursty real workloads.
Stack: Python 3.11+, Typer, Pydantic, pytest, JSONL/CSV workload traces, markdown + JSON reports, optional Triton/CUDA and FPGA/NIC extensions
Data: ShareGPT-style prompt traces, coding assistant traces, enterprise document QA traces, long-conversation traces, cluster power telemetry, GPU profiler samples

Build:
1. Typed trace ingestion and schema validation
2. KV cache policy engine with reuse, quantization, fragmentation, and eviction modeling
3. Scheduler engine with prefix-locality and latency-aware routing
4. Heterogeneous decode path with GPU attention and LPX FFN offload
5. Benchmark runner with TTFT, TPOT, p95/p99, throughput, power, and HBM stall outputs
6. Autotune loop that keeps only winning changes

Benchmark against: baseline paged LRU + FIFO + GPU-only decode
Success: lower TTFT by at least 35 percent, cut p99 latency by 28 percent, raise users/GPU by 45 percent, cut KV memory footprint by 30 percent, and improve decode efficiency by 1.7x on the same hardware profile
```

## Repo Layout

```text
kvcacheforge-x/
├── workloads/
├── cache_engine/
├── schedulers/
├── lpx_runtime/
├── fpga_proto/
├── nic_prefetch/
├── quantization/
├── distributed_cache/
├── cuda_kernels/
├── benchmarks/
├── dashboards/
├── notebooks/
├── reports/
└── deploy/
```
