from __future__ import annotations

from kvcacheforge_x.models import (
    BaselineDelta,
    BenchmarkSummary,
    IterationSummary,
    Recommendation,
    RequestResult,
    ScenarioMatrixRecord,
    TuningRecord,
)


def render_summary_report(
    summary: BenchmarkSummary,
    recommendations: list[Recommendation],
    results: list[RequestResult],
    baseline_summary: BenchmarkSummary | None = None,
    baseline_delta: BaselineDelta | None = None,
) -> str:
    lines = [
        f"# KVCacheForge-X Report: {summary.strategy_name}",
        "",
        "## Core Metrics",
        "",
        f"- Requests: {summary.request_count}",
        f"- Throughput: {summary.throughput_tps:.2f} tokens/sec",
        f"- TTFT p50 / p95: {summary.ttft_ms_p50:.2f} / {summary.ttft_ms_p95:.2f} ms",
        f"- Latency p50 / p95 / p99: {summary.latency_ms_p50:.2f} / {summary.latency_ms_p95:.2f} / {summary.latency_ms_p99:.2f} ms",
        f"- TPOT p50: {summary.tpot_ms_p50:.4f} ms/token",
        f"- Cache hit rate: {summary.cache_hit_rate:.2%}",
        f"- Remote hit rate: {summary.remote_hit_rate:.2%}",
        f"- Eviction rate: {summary.eviction_rate:.2f} evictions/request",
        f"- Fragmentation rate: {summary.fragmentation_rate:.2%}",
        f"- GPU busy: {summary.gpu_busy_pct:.2f}%",
        f"- HBM stalls: {summary.hbm_stall_pct:.2f}%",
        f"- Avg L2 hit rate: {summary.avg_l2_hit_rate:.2f}%",
        f"- Avg occupancy: {summary.avg_occupancy_pct:.2f}%",
        f"- Avg reusable KV tokens: {summary.avg_reusable_kv_tokens:.2f}",
        f"- Avg live KV tokens: {summary.avg_live_kv_tokens:.2f}",
        f"- Peak reusable KV: {summary.peak_reusable_kv_gb:.3f} GB",
        f"- Peak live KV: {summary.peak_live_kv_gb:.3f} GB",
        f"- Peak total KV memory: {summary.peak_total_kv_gb:.3f} GB",
        f"- Tokens per watt: {summary.tokens_per_watt:.6f}",
        f"- Users per GPU: {summary.users_per_gpu:.2f}",
        f"- Decode efficiency: {summary.decode_efficiency:.4f}",
        "",
    ]
    if baseline_summary is not None and baseline_delta is not None:
        lines.extend(
            [
                "## Baseline Delta",
                "",
                f"Baseline: `{baseline_summary.strategy_name}`",
                "",
                "| Metric | Current | Baseline | Delta | Delta % |",
                "|--------|---------|----------|-------|---------|",
                f"| TTFT p50 (ms) | {summary.ttft_ms_p50:.2f} | {baseline_summary.ttft_ms_p50:.2f} | {baseline_delta.ttft_ms_p50_delta:+.2f} | {baseline_delta.ttft_ms_p50_delta_pct:+.2f}% |",
                f"| P99 latency (ms) | {summary.latency_ms_p99:.2f} | {baseline_summary.latency_ms_p99:.2f} | {baseline_delta.latency_ms_p99_delta:+.2f} | {baseline_delta.latency_ms_p99_delta_pct:+.2f}% |",
                f"| Users / GPU | {summary.users_per_gpu:.2f} | {baseline_summary.users_per_gpu:.2f} | {baseline_delta.users_per_gpu_delta:+.2f} | {baseline_delta.users_per_gpu_delta_pct:+.2f}% |",
                f"| HBM stalls (%) | {summary.hbm_stall_pct:.2f} | {baseline_summary.hbm_stall_pct:.2f} | {baseline_delta.hbm_stall_pct_delta:+.2f} | {baseline_delta.hbm_stall_pct_delta_pct:+.2f}% |",
                f"| Tokens / watt | {summary.tokens_per_watt:.6f} | {baseline_summary.tokens_per_watt:.6f} | {baseline_delta.tokens_per_watt_delta:+.6f} | {baseline_delta.tokens_per_watt_delta_pct:+.2f}% |",
                "",
            ]
        )
    lines.extend(
        [
        "## Bottleneck Recommendations",
        "",
    ])
    for recommendation in recommendations:
        lines.append(f"- Cause: {recommendation.cause}")
        lines.append(f"  Fix: {recommendation.suggested_fix}")
        lines.append(f"  Why: {recommendation.rationale}")
    lines.extend(
        [
            "",
            "## First Five Requests",
            "",
            "| Request | Worker | TTFT (ms) | Total Latency (ms) | Reused Tokens | Reusable KV | Live KV | Local Hit | Remote Hit |",
            "|---------|--------|-----------|--------------------|---------------|-------------|---------|-----------|------------|",
        ]
    )
    for result in results[:5]:
        lines.append(
            f"| {result.request_id} | {result.worker_id} | {result.ttft_ms:.2f} | {result.total_latency_ms:.2f} | "
            f"{result.prefix_reuse_tokens} | {result.reusable_kv_tokens} | {result.live_kv_tokens} | "
            f"{result.local_cache_hit} | {result.remote_cache_hit} |"
        )
    return "\n".join(lines) + "\n"


def render_tuning_report(records: list[TuningRecord]) -> str:
    lines = [
        "# KVCacheForge-X Tuning Report",
        "",
        "| Strategy | Throughput (tok/s) | P99 Latency (ms) | Decode Efficiency | Score |",
        "|----------|--------------------|------------------|-------------------|-------|",
    ]
    for record in records:
        lines.append(
            f"| {record.strategy_name} | {record.throughput_tps:.2f} | {record.latency_ms_p99:.2f} | "
            f"{record.decode_efficiency:.4f} | {record.score:.2f} |"
        )
    lines.extend(["", "## Strategy Hypotheses", ""])
    for record in records:
        basis = ", ".join(record.research_basis) if record.research_basis else "Repo heuristic"
        lines.append(f"- `{record.strategy_name}` [{basis}]: {record.notes}")
    return "\n".join(lines) + "\n"


def render_matrix_report(records: list[ScenarioMatrixRecord]) -> str:
    lines = [
        "# KVCacheForge-X Scenario Matrix",
        "",
        "| Scenario | Strategy | Weighted Score | P99 Latency (ms) | P99 Delta % | Users / GPU Delta % | HBM Delta % | Tokens / Watt Delta % |",
        "|----------|----------|----------------|------------------|-------------|---------------------|-------------|------------------------|",
    ]
    for record in records:
        lines.append(
            f"| {record.scenario_name} | {record.strategy_name} | {record.weighted_score:.2f} | "
            f"{record.summary.latency_ms_p99:.2f} | {record.baseline_delta.latency_ms_p99_delta_pct:+.2f}% | "
            f"{record.baseline_delta.users_per_gpu_delta_pct:+.2f}% | {record.baseline_delta.hbm_stall_pct_delta_pct:+.2f}% | "
            f"{record.baseline_delta.tokens_per_watt_delta_pct:+.2f}% |"
        )
    lines.extend(["", "## Strategy Hypotheses", ""])
    seen: set[str] = set()
    for record in records:
        if record.strategy_name in seen:
            continue
        basis = ", ".join(record.research_basis) if record.research_basis else "Repo heuristic"
        lines.append(f"- `{record.strategy_name}` [{basis}]: {record.strategy_notes}")
        seen.add(record.strategy_name)
    return "\n".join(lines) + "\n"


def render_iteration_report(summary: IterationSummary) -> str:
    lines = [
        "# KVCacheForge-X Iteration Report",
        "",
        f"Winner: `{summary.winner_strategy_name}`",
        "",
        "## Candidate Scores",
        "",
        "| Strategy | Aggregate Score | Avg P99 Latency (ms) | Avg Tokens / Watt | Avg HBM Stalls (%) |",
        "|----------|-----------------|----------------------|-------------------|--------------------|",
    ]
    for candidate in summary.candidates:
        lines.append(
            f"| {candidate.strategy_name} | {candidate.aggregate_score:.2f} | {candidate.avg_latency_ms_p99:.2f} | "
            f"{candidate.avg_tokens_per_watt:.6f} | {candidate.avg_hbm_stall_pct:.2f} |"
        )
    lines.extend(["", "## Scenario Winners", ""])
    for scenario_name in summary.scenario_names:
        winner = summary.scenario_winners.get(scenario_name, "n/a")
        lines.append(f"- {scenario_name}: `{winner}`")
    lines.extend(["", "## Research Basis", ""])
    for candidate in summary.candidates:
        basis = ", ".join(candidate.research_basis) if candidate.research_basis else "Repo heuristic"
        lines.append(f"- `{candidate.strategy_name}` [{basis}]: {candidate.notes}")
    lines.extend(["", "## Gap Findings", ""])
    for finding in summary.gap_findings:
        lines.append(f"- {finding}")
    return "\n".join(lines) + "\n"
