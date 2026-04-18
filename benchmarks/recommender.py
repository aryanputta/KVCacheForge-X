from __future__ import annotations

from benchmarks.paper_profiles import build_paper_backed_strategies
from benchmarks.simulator import run_benchmark
from kvcacheforge_x.models import (
    BenchmarkSummary,
    ClusterConfig,
    Recommendation,
    RequestTrace,
    TuningRecord,
    StrategyConfig,
)


def recommend_optimizations(summary: BenchmarkSummary) -> list[Recommendation]:
    recommendations: list[Recommendation] = []
    if summary.hbm_stall_pct >= 22.0:
        recommendations.append(
            Recommendation(
                cause="HBM stalls dominate decode time",
                suggested_fix="Enable quantized KV pages and LPX FFN offload together",
                rationale="The current run is memory-bound. Quantized KV cuts bandwidth pressure while LPX offload shifts FFN work away from the HBM-constrained path.",
            )
        )
    if summary.cache_hit_rate < 0.35:
        recommendations.append(
            Recommendation(
                cause="Prefix reuse is too low",
                suggested_fix="Route with prefix-locality and enable predictive cache warming",
                rationale="Low cache hit rate means the platform is recomputing prefixes instead of exploiting request locality.",
            )
        )
    if summary.fragmentation_rate > 0.10:
        recommendations.append(
            Recommendation(
                cause="KV fragmentation is wasting memory budget",
                suggested_fix="Turn on adaptive page sizing or shrink page size for short prompts",
                rationale="Fragmentation above 10 percent means page granularity is too coarse for the workload mix.",
            )
        )
    if summary.latency_ms_p99 > summary.latency_ms_p50 * 1.6:
        recommendations.append(
            Recommendation(
                cause="Tail latency is too wide relative to the median",
                suggested_fix="Use the adaptive scheduler with reserved decode lanes",
                rationale="The current policy is likely over-optimizing throughput and starving urgent decode work under burst load.",
            )
        )
    if summary.remote_hit_rate >= 0.20 and summary.latency_ms_p99 > summary.ttft_ms_p95:
        recommendations.append(
            Recommendation(
                cause="Remote prefix reuse is active but transfer overhead still dominates the tail",
                suggested_fix="Use a FlowKV or KVDirect style profile with SmartNIC prefetch and lower remote hit penalty",
                rationale="The run is successfully finding remote cache hits, but the decode path still spends too much time waiting for transfer and routing overhead.",
            )
        )
    if not recommendations:
        recommendations.append(
            Recommendation(
                cause="No dominant bottleneck exceeded the project thresholds",
                suggested_fix="Keep the current strategy as the control and benchmark against a larger real trace set",
                rationale="The platform is already balanced enough that more realistic traces are needed to expose the next bottleneck.",
            )
        )
    return recommendations


def generate_candidate_strategies(base: StrategyConfig) -> list[StrategyConfig]:
    return build_paper_backed_strategies(base)


def rank_candidate_strategies(
    requests: list[RequestTrace],
    cluster: ClusterConfig,
    strategies: list[StrategyConfig],
) -> list[TuningRecord]:
    ranked: list[TuningRecord] = []
    for strategy in strategies:
        summary, _ = run_benchmark(requests, cluster, strategy)
        score = (
            summary.throughput_tps * 1.2
            + summary.decode_efficiency * 400.0
            - summary.latency_ms_p99 * 0.02
            - summary.hbm_stall_pct * 2.5
        )
        ranked.append(
            TuningRecord(
                strategy_name=strategy.name,
                throughput_tps=summary.throughput_tps,
                latency_ms_p99=summary.latency_ms_p99,
                decode_efficiency=summary.decode_efficiency,
                score=score,
                notes=strategy.notes,
                research_basis=strategy.research_basis,
            )
        )
    return sorted(ranked, key=lambda item: item.score, reverse=True)
