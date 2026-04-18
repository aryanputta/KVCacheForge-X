from __future__ import annotations

from kvcacheforge_x.models import EvictionPolicy, SchedulerPolicy, StrategyConfig


def build_paper_backed_strategies(base: StrategyConfig) -> list[StrategyConfig]:
    candidates: list[StrategyConfig] = []

    user_base = base.model_copy(deep=True)
    if not user_base.research_basis:
        user_base.research_basis = ["Repo operating point"]
    if not user_base.notes:
        user_base.notes = "Current operating point supplied by the repo config."
    candidates.append(user_base)

    preble = _clone(
        base,
        name="preble-stateful-router",
        research_basis=["Preble"],
        notes="Hypothesis: stateful prompt-locality routing should raise reuse and lower prefill waste on shared-prefix traffic.",
    )
    preble.cache.eviction_policy = EvictionPolicy.PREFIX_PRIORITY
    preble.cache.prefix_reuse = True
    preble.cache.remote_shared_cache = True
    preble.cache.predictive_warming = True
    preble.cache.adaptive_page_sizing = True
    preble.scheduler.policy = SchedulerPolicy.PREFIX_LOCALITY
    preble.scheduler.batching_window_ms = max(1.0, min(base.scheduler.batching_window_ms, 2.0))
    preble.scheduler.decode_lane_reserve_pct = max(base.scheduler.decode_lane_reserve_pct, 0.08)
    preble.distributed_cache.enabled = True
    candidates.append(preble)

    layerkv = _clone(
        base,
        name="layerkv-slo-memory",
        research_basis=["LayerKV", "Mastering LLM Techniques: Inference Optimization"],
        notes="Hypothesis: tighter KV working sets plus SLO-aware decode reservation should control long-context queueing and HBM pressure.",
    )
    layerkv.cache.eviction_policy = EvictionPolicy.SLA_PRIORITY
    layerkv.cache.prefix_reuse = True
    layerkv.cache.remote_shared_cache = False
    layerkv.cache.adaptive_page_sizing = True
    layerkv.cache.sliding_window_tokens = layerkv.cache.sliding_window_tokens or 4_096
    layerkv.cache.quantization_bits = 8
    layerkv.scheduler.policy = SchedulerPolicy.ADAPTIVE
    layerkv.scheduler.decode_lane_reserve_pct = max(base.scheduler.decode_lane_reserve_pct, 0.25)
    layerkv.enable_lpx_offload = False
    candidates.append(layerkv)

    flowkv = _clone(
        base,
        name="flowkv-load-aware-disagg",
        research_basis=["FlowKV"],
        notes="Hypothesis: load-aware disaggregation with prefetch and lower transfer penalty should flatten remote-prefix latency tails.",
    )
    flowkv.cache.prefix_reuse = True
    flowkv.cache.remote_shared_cache = True
    flowkv.scheduler.policy = SchedulerPolicy.ADAPTIVE
    flowkv.scheduler.batching_window_ms = max(base.scheduler.batching_window_ms, 1.5)
    flowkv.distributed_cache.enabled = True
    flowkv.distributed_cache.smartnic_prefetch = True
    flowkv.distributed_cache.remote_hit_penalty_ms = min(base.distributed_cache.remote_hit_penalty_ms, 0.25)
    flowkv.kernel.async_memcpy = True
    flowkv.kernel.cuda_graph_replay = True
    flowkv.kernel.custom_speedup = max(base.kernel.custom_speedup, 1.04)
    candidates.append(flowkv)

    kvdirect = _clone(
        base,
        name="kvdirect-pull-transfer",
        research_basis=["KVDirect"],
        notes="Hypothesis: faster pull-style remote KV transfer should keep decode workers busier without giving up cache locality.",
    )
    kvdirect.cache.prefix_reuse = True
    kvdirect.cache.remote_shared_cache = True
    kvdirect.scheduler.policy = SchedulerPolicy.PREFIX_LOCALITY
    kvdirect.distributed_cache.enabled = True
    kvdirect.distributed_cache.smartnic_prefetch = True
    kvdirect.distributed_cache.rdma_bandwidth_gbps = max(base.distributed_cache.rdma_bandwidth_gbps, 320.0)
    kvdirect.distributed_cache.remote_hit_penalty_ms = min(base.distributed_cache.remote_hit_penalty_ms, 0.20)
    kvdirect.kernel.kv_gather_fusion = True
    kvdirect.kernel.async_memcpy = True
    kvdirect.kernel.custom_speedup = max(base.kernel.custom_speedup, 1.05)
    candidates.append(kvdirect)

    nim = _clone(
        base,
        name="nim-ifb-pagedattention",
        research_basis=[
            "Mastering LLM Techniques: Inference Optimization",
            "Optimizing Inference Efficiency for LLMs at Scale with NVIDIA NIM Microservices",
        ],
        notes="Hypothesis: in-flight batching, paged-style KV management, and replay-friendly kernels should improve throughput under a latency budget.",
    )
    nim.cache.eviction_policy = EvictionPolicy.PAGED_LRU
    nim.cache.prefix_reuse = True
    nim.cache.adaptive_page_sizing = True
    nim.cache.quantization_bits = 8
    nim.scheduler.policy = SchedulerPolicy.ADAPTIVE
    nim.scheduler.batching_window_ms = max(base.scheduler.batching_window_ms, 3.5)
    nim.scheduler.decode_lane_reserve_pct = max(base.scheduler.decode_lane_reserve_pct, 0.12)
    nim.kernel.persistent_attention = True
    nim.kernel.cuda_graph_replay = True
    nim.kernel.custom_speedup = max(base.kernel.custom_speedup, 1.03)
    candidates.append(nim)

    forge = _clone(
        base,
        name="forge-compute-amplified",
        research_basis=[
            "Preble",
            "LayerKV",
            "FlowKV",
            "KVDirect",
            "Mastering LLM Techniques: Inference Optimization",
            "Optimizing Inference Efficiency for LLMs at Scale with NVIDIA NIM Microservices",
        ],
        notes="Hypothesis: combining locality-aware routing, memory-pressure relief, faster transfer, and LPX offload should maximize effective compute on fixed hardware.",
    )
    forge.cache.eviction_policy = EvictionPolicy.PREFIX_PRIORITY
    forge.cache.prefix_reuse = True
    forge.cache.remote_shared_cache = True
    forge.cache.predictive_warming = True
    forge.cache.adaptive_page_sizing = True
    forge.cache.sliding_window_tokens = forge.cache.sliding_window_tokens or 4_096
    forge.cache.quantization_bits = 8
    forge.scheduler.policy = SchedulerPolicy.ADAPTIVE
    forge.scheduler.batching_window_ms = max(base.scheduler.batching_window_ms, 2.0)
    forge.scheduler.decode_lane_reserve_pct = max(base.scheduler.decode_lane_reserve_pct, 0.20)
    forge.distributed_cache.enabled = True
    forge.distributed_cache.smartnic_prefetch = True
    forge.distributed_cache.rdma_bandwidth_gbps = max(base.distributed_cache.rdma_bandwidth_gbps, 320.0)
    forge.distributed_cache.remote_hit_penalty_ms = min(base.distributed_cache.remote_hit_penalty_ms, 0.25)
    forge.kernel.persistent_attention = True
    forge.kernel.sliding_window_attention = True
    forge.kernel.async_memcpy = True
    forge.kernel.kv_gather_fusion = True
    forge.kernel.cuda_graph_replay = True
    forge.kernel.custom_speedup = max(base.kernel.custom_speedup, 1.08)
    forge.enable_lpx_offload = True
    candidates.append(forge)

    return _dedupe_by_name(candidates)


def _clone(base: StrategyConfig, name: str, research_basis: list[str], notes: str) -> StrategyConfig:
    strategy = base.model_copy(deep=True)
    strategy.name = name
    strategy.research_basis = research_basis
    strategy.notes = notes
    return strategy


def _dedupe_by_name(candidates: list[StrategyConfig]) -> list[StrategyConfig]:
    deduped: list[StrategyConfig] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate.name in seen:
            continue
        deduped.append(candidate)
        seen.add(candidate.name)
    return deduped
