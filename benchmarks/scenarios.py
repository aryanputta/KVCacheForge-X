from __future__ import annotations

from statistics import mean

from benchmarks.simulator import build_gpu_only_baseline, compute_baseline_delta, run_benchmark
from kvcacheforge_x.models import (
    BaselineDelta,
    BenchmarkSummary,
    ClusterConfig,
    IterationCandidate,
    IterationSummary,
    RequestTrace,
    ScenarioConfig,
    ScenarioMatrixRecord,
    StrategyConfig,
)


def default_scenarios() -> list[ScenarioConfig]:
    return [
        ScenarioConfig(name="steady-shared-prefix", weight=1.0, notes="Nominal prompt-sharing workload."),
        ScenarioConfig(
            name="burst-storm",
            weight=1.35,
            arrival_burst_factor=3.0,
            network_delay_scale=1.2,
            notes="Burst traffic compresses arrival gaps and raises routing pressure.",
        ),
        ScenarioConfig(
            name="long-context-pressure",
            weight=1.25,
            prompt_scale=2.5,
            decode_scale=1.3,
            kv_capacity_scale=0.75,
            hbm_bandwidth_scale=0.9,
            notes="Long prompts expose KV growth and memory pressure.",
        ),
        ScenarioConfig(
            name="network-slowdown",
            weight=1.15,
            network_delay_scale=2.2,
            failed_nodes=1,
            notes="RDMA slowdown and one failed node stress shared-cache routing.",
        ),
        ScenarioConfig(
            name="power-throttle",
            weight=1.10,
            hbm_bandwidth_scale=0.82,
            prefill_speed_scale=0.88,
            decode_speed_scale=0.84,
            power_scale=1.10,
            notes="Thermal or power throttling lowers effective throughput.",
        ),
        ScenarioConfig(
            name="latency-budget-saturation",
            weight=1.20,
            arrival_burst_factor=2.2,
            prompt_scale=1.10,
            decode_scale=1.15,
            notes="NIM-style concurrency pressure where throughput must rise without blowing TTFT and p99.",
        ),
    ]


def apply_scenario(
    requests: list[RequestTrace],
    cluster: ClusterConfig,
    strategy: StrategyConfig,
    scenario: ScenarioConfig,
) -> tuple[list[RequestTrace], ClusterConfig, StrategyConfig]:
    scenario_requests = _apply_request_transforms(requests, scenario)
    scenario_cluster = _apply_cluster_transforms(cluster, scenario)
    scenario_strategy = _apply_strategy_transforms(strategy, scenario)
    return scenario_requests, scenario_cluster, scenario_strategy


def run_strategy_matrix(
    requests: list[RequestTrace],
    cluster: ClusterConfig,
    strategies: list[StrategyConfig],
    scenarios: list[ScenarioConfig],
) -> list[ScenarioMatrixRecord]:
    records: list[ScenarioMatrixRecord] = []
    for scenario in scenarios:
        for strategy in strategies:
            scenario_requests, scenario_cluster, scenario_strategy = apply_scenario(requests, cluster, strategy, scenario)
            summary, _ = run_benchmark(scenario_requests, scenario_cluster, scenario_strategy)
            baseline_strategy = build_gpu_only_baseline(strategy)
            baseline_requests, baseline_cluster, baseline_strategy = apply_scenario(requests, cluster, baseline_strategy, scenario)
            baseline_summary, _ = run_benchmark(baseline_requests, baseline_cluster, baseline_strategy)
            baseline_delta = compute_baseline_delta(summary, baseline_summary)
            records.append(
                ScenarioMatrixRecord(
                    scenario_name=scenario.name,
                    strategy_name=strategy.name,
                    scenario_weight=scenario.weight,
                    weighted_score=_weighted_score(summary, baseline_delta, scenario.weight),
                    strategy_notes=strategy.notes,
                    research_basis=strategy.research_basis,
                    summary=summary,
                    baseline_summary=baseline_summary,
                    baseline_delta=baseline_delta,
                )
            )
    return records


def summarize_iterations(records: list[ScenarioMatrixRecord]) -> IterationSummary:
    by_strategy: dict[str, list[ScenarioMatrixRecord]] = {}
    scenario_names = sorted({record.scenario_name for record in records})
    for record in records:
        by_strategy.setdefault(record.strategy_name, []).append(record)

    candidates: list[IterationCandidate] = []
    for strategy_name, strategy_records in by_strategy.items():
        reference_record = strategy_records[0]
        candidates.append(
            IterationCandidate(
                strategy_name=strategy_name,
                aggregate_score=sum(record.weighted_score for record in strategy_records),
                scenario_scores={record.scenario_name: record.weighted_score for record in strategy_records},
                avg_latency_ms_p99=mean(record.summary.latency_ms_p99 for record in strategy_records),
                avg_tokens_per_watt=mean(record.summary.tokens_per_watt for record in strategy_records),
                avg_hbm_stall_pct=mean(record.summary.hbm_stall_pct for record in strategy_records),
                notes=reference_record.strategy_notes,
                research_basis=reference_record.research_basis,
            )
        )
    candidates.sort(key=lambda item: item.aggregate_score, reverse=True)
    scenario_winners = {
        scenario_name: max(
            (record for record in records if record.scenario_name == scenario_name),
            key=lambda item: item.weighted_score,
        ).strategy_name
        for scenario_name in scenario_names
    }
    return IterationSummary(
        winner_strategy_name=candidates[0].strategy_name,
        candidates=candidates,
        scenario_names=scenario_names,
        scenario_winners=scenario_winners,
        gap_findings=_find_iteration_gaps(records),
    )


def _apply_request_transforms(requests: list[RequestTrace], scenario: ScenarioConfig) -> list[RequestTrace]:
    transformed: list[RequestTrace] = []
    for request in requests:
        transformed.append(
            request.model_copy(
                update={
                    "arrived_at_ms": max(0, int(request.arrived_at_ms / scenario.arrival_burst_factor)),
                    "prompt_tokens": max(1, int(request.prompt_tokens * scenario.prompt_scale)),
                    "decode_tokens": max(1, int(request.decode_tokens * scenario.decode_scale)),
                }
            )
        )
    return transformed


def _apply_cluster_transforms(cluster: ClusterConfig, scenario: ScenarioConfig) -> ClusterConfig:
    next_cluster = cluster.model_copy(deep=True)
    next_cluster.node_count = max(1, cluster.node_count - scenario.failed_nodes)
    next_cluster.hbm_bandwidth_gbps = max(1.0, cluster.hbm_bandwidth_gbps * scenario.hbm_bandwidth_scale)
    next_cluster.prefill_tokens_per_s = max(1.0, cluster.prefill_tokens_per_s * scenario.prefill_speed_scale)
    next_cluster.decode_tokens_per_s = max(1.0, cluster.decode_tokens_per_s * scenario.decode_speed_scale)
    next_cluster.gpu_power_w = max(1.0, cluster.gpu_power_w * scenario.power_scale)
    next_cluster.rack_rdma_bandwidth_gbps = max(1.0, cluster.rack_rdma_bandwidth_gbps / scenario.network_delay_scale)
    return next_cluster


def _apply_strategy_transforms(strategy: StrategyConfig, scenario: ScenarioConfig) -> StrategyConfig:
    next_strategy = strategy.model_copy(deep=True)
    next_strategy.cache.capacity_tokens = max(512, int(strategy.cache.capacity_tokens * scenario.kv_capacity_scale))
    next_strategy.distributed_cache.remote_hit_penalty_ms *= scenario.network_delay_scale
    return next_strategy


def _weighted_score(summary: BenchmarkSummary, delta: BaselineDelta, weight: float) -> float:
    return weight * (
        summary.throughput_tps * 0.8
        + summary.tokens_per_watt * 110.0
        + summary.cache_hit_rate * 55.0
        - summary.latency_ms_p99 * 0.03
        - summary.hbm_stall_pct * 3.0
        - max(0.0, delta.latency_ms_p99_delta) * 0.05
        - max(0.0, delta.hbm_stall_pct_delta) * 2.5
        + max(0.0, -delta.latency_ms_p99_delta_pct) * 0.8
        + max(0.0, delta.tokens_per_watt_delta_pct) * 0.4
    )


def _find_iteration_gaps(records: list[ScenarioMatrixRecord]) -> list[str]:
    findings: list[str] = []
    by_scenario: dict[str, list[ScenarioMatrixRecord]] = {}
    for record in records:
        by_scenario.setdefault(record.scenario_name, []).append(record)

    for scenario_name, scenario_records in sorted(by_scenario.items()):
        worst_latency = max(scenario_records, key=lambda item: item.summary.latency_ms_p99)
        if worst_latency.summary.latency_ms_p99 > worst_latency.baseline_summary.latency_ms_p99:
            findings.append(
                f"{scenario_name}: `{worst_latency.strategy_name}` regresses p99 latency against the GPU-only baseline; scheduling and lane reservation need another pass."
            )
        worst_hbm = max(scenario_records, key=lambda item: item.summary.hbm_stall_pct)
        if worst_hbm.summary.hbm_stall_pct > 18.0:
            findings.append(
                f"{scenario_name}: HBM stalls stay elevated under `{worst_hbm.strategy_name}`; try more aggressive KV quantization, smaller working sets, or less remote reuse under pressure."
            )
        weakest_power = min(scenario_records, key=lambda item: item.summary.tokens_per_watt)
        if weakest_power.summary.tokens_per_watt < weakest_power.baseline_summary.tokens_per_watt:
            findings.append(
                f"{scenario_name}: `{weakest_power.strategy_name}` loses tokens per watt versus baseline; the offload and kernel path are adding overhead without enough throughput return."
            )
    if not findings:
        findings.append("No scenario-specific regressions exceeded the current thresholds. The next gap is better realism in trace inputs rather than policy structure.")
    return findings
