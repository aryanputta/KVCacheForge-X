from __future__ import annotations

from pathlib import Path

from benchmarks.serve_transformers import load_prompts, percentile
from benchmarks.scenarios import default_scenarios, run_strategy_matrix, summarize_iterations
from benchmarks.recommender import generate_candidate_strategies, rank_candidate_strategies, recommend_optimizations
from benchmarks.simulator import build_gpu_only_baseline, compute_baseline_delta, run_benchmark
from cache_engine.policies import CacheState
from dashboards.reports import render_iteration_report, render_matrix_report, render_summary_report
from kvcacheforge_x.io import load_scenarios
from kvcacheforge_x.models import (
    CacheConfig,
    ClusterConfig,
    DistributedCacheConfig,
    KernelConfig,
    RequestTrace,
    SchedulerConfig,
    ServingBenchmarkResult,
    ServingBackend,
    StrategyConfig,
)
import pytest


def _workload() -> list[RequestTrace]:
    return [
        RequestTrace(request_id="r0", arrived_at_ms=0, prefix_id="repo-a", prompt_tokens=4096, decode_tokens=160, tenant="copilot", priority=3, sla_ms=1600),
        RequestTrace(request_id="r1", arrived_at_ms=40, prefix_id="repo-a", prompt_tokens=4096, decode_tokens=160, tenant="copilot", priority=3, sla_ms=1600),
        RequestTrace(request_id="r2", arrived_at_ms=60, prefix_id="repo-b", prompt_tokens=6144, decode_tokens=200, tenant="enterprise", priority=4, sla_ms=1200),
        RequestTrace(request_id="r3", arrived_at_ms=90, prefix_id="repo-a", prompt_tokens=4096, decode_tokens=160, tenant="copilot", priority=3, sla_ms=1600),
        RequestTrace(request_id="r4", arrived_at_ms=120, prefix_id="repo-c", prompt_tokens=8192, decode_tokens=256, tenant="memory", priority=5, sla_ms=1000),
        RequestTrace(request_id="r5", arrived_at_ms=140, prefix_id="repo-c", prompt_tokens=8192, decode_tokens=256, tenant="memory", priority=5, sla_ms=1000),
    ]


def _cluster() -> ClusterConfig:
    return ClusterConfig(
        node_count=2,
        gpus_per_node=2,
        prefill_tokens_per_s=22_000,
        decode_tokens_per_s=1_600,
        hbm_bandwidth_gbps=3_000,
        kv_bytes_per_token=262_144,
        gpu_power_w=650,
        idle_power_w=90,
        rack_rdma_bandwidth_gbps=200,
    )


def test_compute_amplified_strategy_beats_gpu_only_baseline() -> None:
    baseline = StrategyConfig(
        name="baseline",
        cache=CacheConfig(prefix_reuse=False, remote_shared_cache=False, quantization_bits=16, adaptive_page_sizing=False),
        scheduler=SchedulerConfig(policy="fifo", batching_window_ms=0.0, decode_lane_reserve_pct=0.0),
        distributed_cache=DistributedCacheConfig(enabled=False),
        enable_lpx_offload=False,
    )
    improved = StrategyConfig(
        name="amplified",
        cache=CacheConfig(
            eviction_policy="prefix_priority",
            prefix_reuse=True,
            remote_shared_cache=True,
            predictive_warming=True,
            adaptive_page_sizing=True,
            quantization_bits=8,
        ),
        scheduler=SchedulerConfig(policy="adaptive", batching_window_ms=2.0, decode_lane_reserve_pct=0.15),
        kernel=KernelConfig(custom_speedup=1.06, sliding_window_attention=True),
        distributed_cache=DistributedCacheConfig(enabled=True, smartnic_prefetch=True),
        enable_lpx_offload=True,
    )
    baseline_summary, _ = run_benchmark(_workload(), _cluster(), baseline)
    improved_summary, improved_results = run_benchmark(_workload(), _cluster(), improved)

    assert improved_summary.cache_hit_rate > baseline_summary.cache_hit_rate
    assert improved_summary.ttft_ms_p50 < baseline_summary.ttft_ms_p50
    assert improved_summary.throughput_tps > baseline_summary.throughput_tps
    assert improved_summary.hbm_stall_pct < baseline_summary.hbm_stall_pct
    assert improved_summary.avg_live_kv_tokens > 0
    assert improved_summary.peak_total_kv_gb >= improved_summary.peak_live_kv_gb
    assert "KVCacheForge-X Report" in render_summary_report(improved_summary, recommend_optimizations(improved_summary), improved_results)


def test_tuner_ranks_multiple_strategies() -> None:
    strategies = generate_candidate_strategies(
        StrategyConfig(
            name="baseline",
            cache=CacheConfig(prefix_reuse=True, remote_shared_cache=True),
            scheduler=SchedulerConfig(policy="adaptive"),
            distributed_cache=DistributedCacheConfig(enabled=True),
        )
    )
    ranked = rank_candidate_strategies(_workload(), _cluster(), strategies)

    assert len(ranked) >= 3
    assert ranked[0].score >= ranked[-1].score
    assert any(
        record.strategy_name in {"preble-stateful-router", "layerkv-slo-memory", "forge-compute-amplified"}
        for record in ranked
    )


def test_cache_state_keeps_longest_prefix_copy_and_best_remote_hit() -> None:
    cache_state = CacheState(
        worker_count=3,
        cache_config=CacheConfig(prefix_reuse=True, remote_shared_cache=True),
        distributed_cache=DistributedCacheConfig(enabled=True),
        kv_bytes_per_token=262_144,
        rdma_bandwidth_gbps=200,
    )
    cache_state.store(0, RequestTrace(request_id="r0", arrived_at_ms=0, prefix_id="shared", prompt_tokens=1024, decode_tokens=32), 0.0)
    cache_state.store(1, RequestTrace(request_id="r1", arrived_at_ms=0, prefix_id="shared", prompt_tokens=4096, decode_tokens=32), 0.0)
    cache_state.store(1, RequestTrace(request_id="r2", arrived_at_ms=10, prefix_id="shared", prompt_tokens=2048, decode_tokens=32), 10.0)

    preview = cache_state.preview(2, RequestTrace(request_id="r3", arrived_at_ms=20, prefix_id="shared", prompt_tokens=4096, decode_tokens=32))

    assert preview.remote_hit is True
    assert preview.reused_tokens == 4096


def test_cache_state_skips_persistence_when_prefix_reuse_is_disabled() -> None:
    cache_state = CacheState(
        worker_count=1,
        cache_config=CacheConfig(prefix_reuse=False, remote_shared_cache=False),
        distributed_cache=DistributedCacheConfig(enabled=False),
        kv_bytes_per_token=262_144,
        rdma_bandwidth_gbps=200,
    )
    cache_state.store(0, RequestTrace(request_id="r0", arrived_at_ms=0, prefix_id="cold", prompt_tokens=2048, decode_tokens=32), 0.0)

    assert cache_state.total_allocated_tokens() == 0


def test_baseline_delta_report_mode_emits_control_comparison() -> None:
    improved = StrategyConfig(
        name="amplified",
        cache=CacheConfig(
            eviction_policy="prefix_priority",
            prefix_reuse=True,
            remote_shared_cache=True,
            predictive_warming=True,
            adaptive_page_sizing=True,
            quantization_bits=8,
        ),
        scheduler=SchedulerConfig(policy="adaptive", batching_window_ms=2.0, decode_lane_reserve_pct=0.15),
        kernel=KernelConfig(custom_speedup=1.06, sliding_window_attention=True),
        distributed_cache=DistributedCacheConfig(enabled=True, smartnic_prefetch=True),
        enable_lpx_offload=True,
    )

    improved_summary, improved_results = run_benchmark(_workload(), _cluster(), improved)
    baseline_summary, _ = run_benchmark(_workload(), _cluster(), build_gpu_only_baseline(improved))
    baseline_delta = compute_baseline_delta(improved_summary, baseline_summary)
    report = render_summary_report(
        improved_summary,
        recommend_optimizations(improved_summary),
        improved_results,
        baseline_summary,
        baseline_delta,
    )

    assert baseline_summary.strategy_name == "gpu-only-fifo-paged-lru"
    assert baseline_delta.users_per_gpu_delta_pct >= 0
    assert "## Baseline Delta" in report
    assert "| Users / GPU |" in report


def test_paper_backed_strategy_matrix_surfaces_research_basis() -> None:
    strategies = generate_candidate_strategies(
        StrategyConfig(
            name="seed",
            cache=CacheConfig(prefix_reuse=True, remote_shared_cache=True),
            scheduler=SchedulerConfig(policy="adaptive"),
            distributed_cache=DistributedCacheConfig(enabled=True),
        )
    )

    strategy_names = {strategy.name for strategy in strategies}
    assert "preble-stateful-router" in strategy_names
    assert "layerkv-slo-memory" in strategy_names
    assert "flowkv-load-aware-disagg" in strategy_names
    assert "kvdirect-pull-transfer" in strategy_names
    assert "nim-ifb-pagedattention" in strategy_names
    assert "forge-compute-amplified" in strategy_names

    records = run_strategy_matrix(_workload(), _cluster(), strategies[:4], default_scenarios()[:2])
    assert records
    assert any("Preble" in record.research_basis for record in records)
    assert "## Strategy Hypotheses" in render_matrix_report(records)


def test_iteration_report_tracks_scenario_winners() -> None:
    strategies = generate_candidate_strategies(
        StrategyConfig(
            name="seed",
            cache=CacheConfig(prefix_reuse=True, remote_shared_cache=True),
            scheduler=SchedulerConfig(policy="adaptive"),
            distributed_cache=DistributedCacheConfig(enabled=True),
        )
    )
    scenarios = default_scenarios()[:3]
    records = run_strategy_matrix(_workload(), _cluster(), strategies[:4], scenarios)
    summary = summarize_iterations(records)

    assert set(summary.scenario_winners) == {scenario.name for scenario in scenarios}
    assert any(candidate.research_basis for candidate in summary.candidates)
    report = render_iteration_report(summary)
    assert "## Scenario Winners" in report
    assert "## Research Basis" in report


def test_example_scenario_pack_loads() -> None:
    scenarios = load_scenarios(Path("deploy/scenarios.example.json"))

    assert any(scenario.name == "latency-budget-saturation" for scenario in scenarios)
    assert len(scenarios) >= 6


def test_serving_benchmark_result_contract_accepts_missing_hardware_counters() -> None:
    result = ServingBenchmarkResult(
        backend=ServingBackend.VLLM,
        model="meta-llama/Llama-3.1-8B-Instruct",
        gpu="NVIDIA L4",
        prompt_tokens=2048,
        decode_tokens=128,
        concurrency=8,
        ttft_ms_p50=41.2,
        ttft_ms_p95=71.8,
        latency_ms_p50=310.5,
        latency_ms_p95=522.4,
        tokens_per_second=811.0,
        measured_iterations=20,
        command="python benchmarks/serve_vllm.py --model meta-llama/Llama-3.1-8B-Instruct",
    )

    assert result.backend is ServingBackend.VLLM
    assert result.peak_vram_gb is None
    assert result.gpu_utilization_pct is None


def test_serving_benchmark_result_rejects_inverted_percentiles() -> None:
    with pytest.raises(ValueError, match="ttft_ms_p95"):
        ServingBenchmarkResult(
            backend=ServingBackend.HUGGING_FACE_TRANSFORMERS,
            model="m",
            gpu="g",
            prompt_tokens=512,
            decode_tokens=64,
            concurrency=1,
            ttft_ms_p50=20.0,
            ttft_ms_p95=10.0,
            latency_ms_p50=100.0,
            latency_ms_p95=120.0,
            tokens_per_second=10.0,
            measured_iterations=3,
            command="python run.py",
        )


def test_transformers_adapter_prompt_loader_repeats_to_requested_concurrency(tmp_path: Path) -> None:
    prompt_file = tmp_path / "prompts.txt"
    prompt_file.write_text("alpha\n\nbeta\n", encoding="utf-8")

    prompts = load_prompts(prompt_file, prompt_count=5)

    assert prompts == ["alpha", "beta", "alpha", "beta", "alpha"]


def test_transformers_adapter_percentile_handles_small_samples() -> None:
    assert percentile([3.0], 95) == 3.0
    assert percentile([1.0, 2.0, 3.0], 50) == 2.0
    assert percentile([1.0, 2.0, 3.0], 95) > 2.0
