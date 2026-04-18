from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from cache_engine.policies import CacheState, LookupResult
from cuda_kernels.cost_model import (
    estimate_attention_ms_per_token,
    estimate_hbm_stall_pct,
    estimate_l2_hit_rate,
    estimate_occupancy_pct,
)
from kvcacheforge_x.models import (
    BaselineDelta,
    BenchmarkSummary,
    CacheConfig,
    ClusterConfig,
    DistributedCacheConfig,
    EvictionPolicy,
    KernelConfig,
    RequestResult,
    RequestTrace,
    SchedulerConfig,
    SchedulerPolicy,
    StrategyConfig,
)
from lpx_runtime.offload import OffloadResult, apply_lpx_offload
from schedulers.policies import LocalityHint, WorkerState, assign_worker


@dataclass
class LiveKVAllocation:
    worker_id: int
    finish_ms: float
    tokens: int


@dataclass
class LiveKVSnapshot:
    total_tokens: int
    by_worker: dict[int, int]


class LiveKVTracker:
    def __init__(self) -> None:
        self._allocations: list[LiveKVAllocation] = []
        self.peak_live_tokens = 0

    def snapshot(self, now_ms: float) -> LiveKVSnapshot:
        self._prune(now_ms)
        by_worker: dict[int, int] = {}
        for allocation in self._allocations:
            by_worker[allocation.worker_id] = by_worker.get(allocation.worker_id, 0) + allocation.tokens
        total_tokens = sum(by_worker.values())
        self.peak_live_tokens = max(self.peak_live_tokens, total_tokens)
        return LiveKVSnapshot(total_tokens=total_tokens, by_worker=by_worker)

    def add_allocation(self, worker_id: int, now_ms: float, finish_ms: float, tokens: int) -> int:
        self._prune(now_ms)
        self._allocations.append(LiveKVAllocation(worker_id=worker_id, finish_ms=finish_ms, tokens=tokens))
        snapshot = self.snapshot(now_ms)
        return snapshot.total_tokens

    def _prune(self, now_ms: float) -> None:
        self._allocations = [allocation for allocation in self._allocations if allocation.finish_ms > now_ms]


@dataclass
class ExecutionPlan:
    worker: WorkerState
    start_ms: float
    lookup: LookupResult
    effective_prompt_tokens: int
    reusable_kv_tokens: int
    reusable_working_set_tokens: int
    live_kv_tokens: int
    cluster_live_total_tokens: int
    cluster_contention_tokens: int
    queue_depth: int


@dataclass
class PrefillStageResult:
    prefill_ms: float
    ttft_ms: float
    context_tokens: int


@dataclass
class DecodeStageResult:
    decode_ms: float
    tpot_ms: float
    hbm_stall_pct: float
    l2_hit_rate: float
    occupancy_pct: float
    offload: OffloadResult


@dataclass
class PowerStageResult:
    total_energy_joules: float
    gpu_busy_ms_saved: float


def run_benchmark(
    requests: list[RequestTrace],
    cluster: ClusterConfig,
    strategy: StrategyConfig,
) -> tuple[BenchmarkSummary, list[RequestResult]]:
    if not requests:
        raise ValueError("benchmark requires at least one request")

    workers = _initialize_workers(cluster)
    cache_state = _initialize_cache_state(cluster, strategy)
    live_tracker = LiveKVTracker()
    results: list[RequestResult] = []
    total_energy_joules = 0.0
    total_hbm_stall = 0.0
    total_l2_hit = 0.0
    total_occupancy = 0.0
    total_gpu_busy_ms_saved = 0.0
    peak_total_tokens = 0

    ordered_requests = sorted(requests, key=lambda item: (item.arrived_at_ms, item.request_id))
    first_arrival_ms = float(ordered_requests[0].arrived_at_ms)

    for request in ordered_requests:
        plan = _build_execution_plan(request, workers, cache_state, live_tracker, cluster, strategy)
        prefill = _run_prefill_stage(request, cluster, plan)
        decode = _run_decode_stage(request, cluster, strategy, plan, prefill)
        finish_ms = plan.start_ms + prefill.prefill_ms + decode.decode_ms
        power = _account_power_stage(prefill, decode, cluster)
        peak_total_tokens = _account_cache_stage(
            request=request,
            finish_ms=finish_ms,
            plan=plan,
            cache_state=cache_state,
            live_tracker=live_tracker,
            peak_total_tokens=peak_total_tokens,
        )
        _update_worker(worker=plan.worker, finish_ms=finish_ms, busy_ms=prefill.prefill_ms + decode.decode_ms)

        total_energy_joules += power.total_energy_joules
        total_hbm_stall += decode.hbm_stall_pct
        total_l2_hit += decode.l2_hit_rate
        total_occupancy += decode.occupancy_pct
        total_gpu_busy_ms_saved += power.gpu_busy_ms_saved

        results.append(
            RequestResult(
                request_id=request.request_id,
                worker_id=plan.worker.worker_id,
                node_id=plan.worker.node_id,
                arrival_ms=float(request.arrived_at_ms),
                start_ms=plan.start_ms,
                finish_ms=finish_ms,
                ttft_ms=prefill.ttft_ms,
                total_latency_ms=prefill.prefill_ms + decode.decode_ms,
                tpot_ms=decode.tpot_ms,
                prefix_reuse_tokens=plan.lookup.reused_tokens,
                local_cache_hit=plan.lookup.local_hit,
                remote_cache_hit=plan.lookup.remote_hit,
                eviction_count=cache_state.evictions,
                kv_memory_tokens=plan.reusable_kv_tokens + plan.live_kv_tokens,
                reusable_kv_tokens=plan.reusable_kv_tokens,
                live_kv_tokens=plan.live_kv_tokens,
                cluster_live_kv_tokens=plan.cluster_live_total_tokens,
                energy_joules=power.total_energy_joules,
                hbm_stall_pct=decode.hbm_stall_pct,
                l2_hit_rate=decode.l2_hit_rate,
                occupancy_pct=decode.occupancy_pct,
            )
        )

    summary = _summarize_results(
        ordered_requests=ordered_requests,
        results=results,
        workers=workers,
        cluster=cluster,
        strategy=strategy,
        cache_state=cache_state,
        live_tracker=live_tracker,
        first_arrival_ms=first_arrival_ms,
        total_energy_joules=total_energy_joules,
        total_hbm_stall=total_hbm_stall,
        total_l2_hit=total_l2_hit,
        total_occupancy=total_occupancy,
        total_gpu_busy_ms_saved=total_gpu_busy_ms_saved,
        peak_total_tokens=peak_total_tokens,
    )
    return summary, results


def build_gpu_only_baseline(source: StrategyConfig | None = None) -> StrategyConfig:
    cache_source = source.cache if source is not None else CacheConfig()
    return StrategyConfig(
        name="gpu-only-fifo-paged-lru",
        cache=CacheConfig(
            eviction_policy=EvictionPolicy.PAGED_LRU,
            capacity_tokens=cache_source.capacity_tokens,
            page_size_tokens=cache_source.page_size_tokens,
            reserve_tokens=cache_source.reserve_tokens,
            prefix_reuse=True,
            remote_shared_cache=False,
            predictive_warming=False,
            adaptive_page_sizing=False,
            sliding_window_tokens=None,
            quantization_bits=16,
        ),
        scheduler=SchedulerConfig(
            policy=SchedulerPolicy.FIFO,
            batching_window_ms=0.0,
            decode_lane_reserve_pct=0.0,
        ),
        kernel=KernelConfig(
            persistent_attention=False,
            sliding_window_attention=False,
            async_memcpy=False,
            kv_gather_fusion=False,
            cuda_graph_replay=False,
            custom_speedup=1.0,
        ),
        distributed_cache=DistributedCacheConfig(
            enabled=False,
            rdma_bandwidth_gbps=200.0,
            remote_hit_penalty_ms=0.45,
            smartnic_prefetch=False,
            prefetch_gain=0.0,
        ),
        enable_lpx_offload=False,
        notes="Control baseline for every benchmark run.",
    )


def compute_baseline_delta(summary: BenchmarkSummary, baseline: BenchmarkSummary) -> BaselineDelta:
    return BaselineDelta(
        baseline_strategy_name=baseline.strategy_name,
        ttft_ms_p50_delta=summary.ttft_ms_p50 - baseline.ttft_ms_p50,
        ttft_ms_p50_delta_pct=_safe_pct_delta(summary.ttft_ms_p50, baseline.ttft_ms_p50),
        latency_ms_p99_delta=summary.latency_ms_p99 - baseline.latency_ms_p99,
        latency_ms_p99_delta_pct=_safe_pct_delta(summary.latency_ms_p99, baseline.latency_ms_p99),
        users_per_gpu_delta=summary.users_per_gpu - baseline.users_per_gpu,
        users_per_gpu_delta_pct=_safe_pct_delta(summary.users_per_gpu, baseline.users_per_gpu),
        hbm_stall_pct_delta=summary.hbm_stall_pct - baseline.hbm_stall_pct,
        hbm_stall_pct_delta_pct=_safe_pct_delta(summary.hbm_stall_pct, baseline.hbm_stall_pct),
        tokens_per_watt_delta=summary.tokens_per_watt - baseline.tokens_per_watt,
        tokens_per_watt_delta_pct=_safe_pct_delta(summary.tokens_per_watt, baseline.tokens_per_watt),
    )


def _initialize_workers(cluster: ClusterConfig) -> list[WorkerState]:
    return [
        WorkerState(worker_id=worker_id, node_id=worker_id // cluster.gpus_per_node)
        for worker_id in range(cluster.total_gpus)
    ]


def _initialize_cache_state(cluster: ClusterConfig, strategy: StrategyConfig) -> CacheState:
    return CacheState(
        worker_count=cluster.total_gpus,
        cache_config=strategy.cache,
        distributed_cache=strategy.distributed_cache,
        kv_bytes_per_token=cluster.kv_bytes_per_token,
        rdma_bandwidth_gbps=cluster.rack_rdma_bandwidth_gbps,
    )


def _build_execution_plan(
    request: RequestTrace,
    workers: list[WorkerState],
    cache_state: CacheState,
    live_tracker: LiveKVTracker,
    cluster: ClusterConfig,
    strategy: StrategyConfig,
) -> ExecutionPlan:
    hints = _build_locality_hints(request, workers, cache_state)
    worker = assign_worker(request, workers, hints, strategy.scheduler)
    start_ms = max(float(request.arrived_at_ms), worker.available_at_ms)
    lookup = cache_state.lookup(worker.worker_id, request, start_ms, mutate=True)
    effective_prompt_tokens = max(0, request.prompt_tokens - lookup.reused_tokens)
    live_snapshot = live_tracker.snapshot(start_ms)
    reusable_kv_tokens = cache_state.current_allocated_tokens(worker.worker_id)
    reusable_working_set_tokens = reusable_kv_tokens + (lookup.reused_tokens if lookup.remote_hit else 0)
    live_kv_tokens = effective_prompt_tokens + request.decode_tokens
    cluster_contention_tokens = ceil(live_snapshot.total_tokens / max(cluster.total_gpus, 1))
    cluster_live_total_tokens = live_snapshot.total_tokens + live_kv_tokens
    queue_depth = sum(1 for candidate in workers if candidate.available_at_ms > start_ms)
    return ExecutionPlan(
        worker=worker,
        start_ms=start_ms,
        lookup=lookup,
        effective_prompt_tokens=effective_prompt_tokens,
        reusable_kv_tokens=reusable_kv_tokens,
        reusable_working_set_tokens=reusable_working_set_tokens,
        live_kv_tokens=live_kv_tokens,
        cluster_live_total_tokens=cluster_live_total_tokens,
        cluster_contention_tokens=cluster_contention_tokens,
        queue_depth=queue_depth,
    )


def _build_locality_hints(
    request: RequestTrace,
    workers: list[WorkerState],
    cache_state: CacheState,
) -> dict[int, LocalityHint]:
    hints: dict[int, LocalityHint] = {}
    for worker in workers:
        preview = cache_state.preview(worker.worker_id, request)
        hints[worker.worker_id] = LocalityHint(
            worker_id=worker.worker_id,
            local_reuse_tokens=preview.reused_tokens if preview.local_hit else 0,
            remote_reuse_tokens=preview.reused_tokens if preview.remote_hit else 0,
        )
    return hints


def _run_prefill_stage(
    request: RequestTrace,
    cluster: ClusterConfig,
    plan: ExecutionPlan,
) -> PrefillStageResult:
    prefill_ms = (plan.effective_prompt_tokens / cluster.prefill_tokens_per_s) * 1_000.0
    ttft_ms = prefill_ms + plan.lookup.remote_latency_ms
    context_tokens = request.prompt_tokens + ceil(request.decode_tokens / 2)
    return PrefillStageResult(prefill_ms=prefill_ms, ttft_ms=ttft_ms, context_tokens=context_tokens)


def _run_decode_stage(
    request: RequestTrace,
    cluster: ClusterConfig,
    strategy: StrategyConfig,
    plan: ExecutionPlan,
    prefill: PrefillStageResult,
) -> DecodeStageResult:
    attention_ms_per_token = estimate_attention_ms_per_token(
        context_tokens=prefill.context_tokens,
        reusable_tokens=plan.reusable_working_set_tokens,
        live_tokens=plan.live_kv_tokens,
        cluster_contention_tokens=plan.cluster_contention_tokens,
        cluster=cluster,
        cache=strategy.cache,
        kernel=strategy.kernel,
    )
    base_token_ms = 1_000.0 / cluster.decode_tokens_per_s
    base_ffn_ms = request.decode_tokens * base_token_ms * 0.45
    offload = apply_lpx_offload(
        decode_tokens=request.decode_tokens,
        base_ffn_ms=base_ffn_ms,
        cluster=cluster,
        enabled=strategy.enable_lpx_offload,
    )
    decode_ms = (request.decode_tokens * attention_ms_per_token) + offload.ffn_ms + plan.lookup.remote_latency_ms
    hbm_stall_pct = estimate_hbm_stall_pct(
        context_tokens=prefill.context_tokens,
        reusable_tokens=plan.reusable_working_set_tokens,
        live_tokens=plan.live_kv_tokens,
        cluster_contention_tokens=plan.cluster_contention_tokens,
        cluster=cluster,
        cache=strategy.cache,
        kernel=strategy.kernel,
        enable_lpx_offload=strategy.enable_lpx_offload,
    )
    return DecodeStageResult(
        decode_ms=decode_ms,
        tpot_ms=decode_ms / max(request.decode_tokens, 1),
        hbm_stall_pct=hbm_stall_pct,
        l2_hit_rate=estimate_l2_hit_rate(strategy.cache, strategy.kernel),
        occupancy_pct=estimate_occupancy_pct(strategy.kernel, plan.queue_depth),
        offload=offload,
    )


def _account_power_stage(
    prefill: PrefillStageResult,
    decode: DecodeStageResult,
    cluster: ClusterConfig,
) -> PowerStageResult:
    total_latency_ms = prefill.prefill_ms + decode.decode_ms
    gpu_energy_joules = (total_latency_ms / 1_000.0) * cluster.gpu_power_w
    return PowerStageResult(
        total_energy_joules=gpu_energy_joules + decode.offload.lpx_energy_joules,
        gpu_busy_ms_saved=decode.offload.gpu_busy_ms_saved,
    )


def _account_cache_stage(
    request: RequestTrace,
    finish_ms: float,
    plan: ExecutionPlan,
    cache_state: CacheState,
    live_tracker: LiveKVTracker,
    peak_total_tokens: int,
) -> int:
    active_live_tokens = live_tracker.add_allocation(
        worker_id=plan.worker.worker_id,
        now_ms=plan.start_ms,
        finish_ms=finish_ms,
        tokens=plan.live_kv_tokens,
    )
    peak_total_tokens = max(peak_total_tokens, cache_state.total_allocated_tokens() + active_live_tokens)
    cache_state.store(plan.worker.worker_id, request, finish_ms)
    post_finish_live_tokens = live_tracker.snapshot(finish_ms).total_tokens
    return max(peak_total_tokens, cache_state.total_allocated_tokens() + post_finish_live_tokens)


def _update_worker(worker: WorkerState, finish_ms: float, busy_ms: float) -> None:
    worker.available_at_ms = finish_ms
    worker.busy_ms += busy_ms


def _summarize_results(
    ordered_requests: list[RequestTrace],
    results: list[RequestResult],
    workers: list[WorkerState],
    cluster: ClusterConfig,
    strategy: StrategyConfig,
    cache_state: CacheState,
    live_tracker: LiveKVTracker,
    first_arrival_ms: float,
    total_energy_joules: float,
    total_hbm_stall: float,
    total_l2_hit: float,
    total_occupancy: float,
    total_gpu_busy_ms_saved: float,
    peak_total_tokens: int,
) -> BenchmarkSummary:
    makespan_ms = max(result.finish_ms for result in results) - first_arrival_ms
    total_input_tokens = sum(request.prompt_tokens for request in ordered_requests)
    total_output_tokens = sum(request.decode_tokens for request in ordered_requests)
    throughput_tps = total_output_tokens / max(makespan_ms / 1_000.0, 1e-9)
    avg_power_w = total_energy_joules / max(makespan_ms / 1_000.0, 1e-9)
    ideal_decode_tps = cluster.decode_tokens_per_s * cluster.total_gpus
    bytes_per_token = cluster.kv_bytes_per_token / strategy.cache.compression_factor
    peak_reusable_kv_gb = (cache_state.peak_allocated_tokens * bytes_per_token) / 1_000_000_000.0
    peak_live_kv_gb = (live_tracker.peak_live_tokens * bytes_per_token) / 1_000_000_000.0
    peak_total_kv_gb = (peak_total_tokens * bytes_per_token) / 1_000_000_000.0

    return BenchmarkSummary(
        strategy_name=strategy.name,
        request_count=len(results),
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        throughput_tps=throughput_tps,
        ttft_ms_p50=_percentile([result.ttft_ms for result in results], 50),
        ttft_ms_p95=_percentile([result.ttft_ms for result in results], 95),
        latency_ms_p50=_percentile([result.total_latency_ms for result in results], 50),
        latency_ms_p95=_percentile([result.total_latency_ms for result in results], 95),
        latency_ms_p99=_percentile([result.total_latency_ms for result in results], 99),
        tpot_ms_p50=_percentile([result.tpot_ms for result in results], 50),
        cache_hit_rate=sum(1 for result in results if result.local_cache_hit or result.remote_cache_hit) / len(results),
        remote_hit_rate=sum(1 for result in results if result.remote_cache_hit) / len(results),
        eviction_rate=cache_state.evictions / len(results),
        fragmentation_rate=cache_state.total_fragmentation_rate(),
        gpu_busy_pct=(sum(worker.busy_ms for worker in workers) - total_gpu_busy_ms_saved) / max(makespan_ms * cluster.total_gpus, 1e-9) * 100.0,
        hbm_stall_pct=total_hbm_stall / len(results),
        avg_l2_hit_rate=(total_l2_hit / len(results)) * 100.0,
        avg_occupancy_pct=total_occupancy / len(results),
        avg_reusable_kv_tokens=sum(result.reusable_kv_tokens for result in results) / len(results),
        avg_live_kv_tokens=sum(result.live_kv_tokens for result in results) / len(results),
        peak_memory_gb=peak_total_kv_gb,
        peak_reusable_kv_gb=peak_reusable_kv_gb,
        peak_live_kv_gb=peak_live_kv_gb,
        peak_total_kv_gb=peak_total_kv_gb,
        tokens_per_watt=throughput_tps / max(avg_power_w, 1e-9),
        users_per_gpu=len(results) / cluster.total_gpus,
        decode_efficiency=throughput_tps / max(ideal_decode_tps, 1e-9),
        makespan_ms=makespan_ms,
    )


def _safe_pct_delta(value: float, baseline: float) -> float:
    if abs(baseline) < 1e-9:
        return 0.0
    return ((value - baseline) / baseline) * 100.0


def _percentile(values: list[float], q: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (q / 100.0) * (len(ordered) - 1)
    lower = int(rank)
    upper = min(len(ordered) - 1, lower + 1)
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight
