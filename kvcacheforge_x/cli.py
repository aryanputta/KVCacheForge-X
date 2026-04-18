from __future__ import annotations

import json
from pathlib import Path

from benchmarks.recommender import generate_candidate_strategies, rank_candidate_strategies, recommend_optimizations
from benchmarks.scenarios import default_scenarios, run_strategy_matrix, summarize_iterations
from benchmarks.simulator import build_gpu_only_baseline, compute_baseline_delta, run_benchmark
from dashboards.reports import render_iteration_report, render_matrix_report, render_summary_report, render_tuning_report
from kvcacheforge_x.io import (
    load_cluster,
    load_requests,
    load_scenarios,
    load_strategy,
    model_field_names,
    write_json,
    write_markdown,
)
from kvcacheforge_x.models import BaselineDelta, BenchmarkSummary, ClusterConfig, OutputBundle, RequestTrace, ScenarioConfig, SchemaBundle, StrategyConfig
import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


def _write_bundle(
    output_dir: Path,
    summary,
    recommendations,
    report_content: str,
    report_name: str,
    baseline_summary: BenchmarkSummary | None = None,
    baseline_delta: BaselineDelta | None = None,
) -> OutputBundle:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    report_path = output_dir / report_name
    write_json(summary_path, summary)
    write_markdown(report_path, report_content)
    if recommendations is not None:
        write_json(output_dir / "recommendations.json", [item.model_dump(mode="json") for item in recommendations])
    if baseline_summary is not None:
        write_json(output_dir / "baseline_summary.json", baseline_summary)
    if baseline_delta is not None:
        write_json(output_dir / "baseline_delta.json", baseline_delta)
    return OutputBundle(summary_path=summary_path, report_path=report_path)


@app.command()
def schema() -> None:
    bundle = SchemaBundle(
        trace_fields=model_field_names(RequestTrace),
        cluster_fields=model_field_names(ClusterConfig),
        strategy_fields=model_field_names(StrategyConfig),
        scenario_fields=model_field_names(ScenarioConfig),
    )
    typer.echo(json.dumps(bundle.model_dump(mode="json"), indent=2))


@app.command()
def benchmark(
    trace_path: Path = typer.Argument(..., exists=True, readable=True),
    cluster: Path = typer.Option(Path("deploy/cluster_profile.example.json"), exists=True, readable=True),
    strategy: Path = typer.Option(Path("deploy/strategy.example.json"), exists=True, readable=True),
    output_dir: Path = typer.Option(Path("reports/generated/latest")),
) -> None:
    requests = load_requests(trace_path)
    cluster_cfg = load_cluster(cluster)
    strategy_cfg = load_strategy(strategy)
    summary, results = run_benchmark(requests, cluster_cfg, strategy_cfg)
    baseline_strategy = build_gpu_only_baseline(strategy_cfg)
    baseline_summary, _ = run_benchmark(requests, cluster_cfg, baseline_strategy)
    baseline_delta = compute_baseline_delta(summary, baseline_summary)
    recommendations = recommend_optimizations(summary)
    report_content = render_summary_report(summary, recommendations, results, baseline_summary, baseline_delta)
    bundle = _write_bundle(
        output_dir,
        summary,
        recommendations,
        report_content,
        "report.md",
        baseline_summary=baseline_summary,
        baseline_delta=baseline_delta,
    )
    typer.echo(f"benchmark complete: {bundle.summary_path} {bundle.report_path}")


@app.command()
def tune(
    trace_path: Path = typer.Argument(..., exists=True, readable=True),
    cluster: Path = typer.Option(Path("deploy/cluster_profile.example.json"), exists=True, readable=True),
    strategy: Path = typer.Option(Path("deploy/strategy.example.json"), exists=True, readable=True),
    output_dir: Path = typer.Option(Path("reports/generated/tuning")),
) -> None:
    requests = load_requests(trace_path)
    cluster_cfg = load_cluster(cluster)
    base_strategy = load_strategy(strategy)
    candidates = generate_candidate_strategies(base_strategy)
    ranked = rank_candidate_strategies(requests, cluster_cfg, candidates)
    report_content = render_tuning_report(ranked)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "tuning.json", [record.model_dump(mode="json") for record in ranked])
    write_markdown(output_dir / "tuning.md", report_content)
    typer.echo(f"tuning complete: {output_dir / 'tuning.json'} {output_dir / 'tuning.md'}")


@app.command()
def matrix(
    trace_path: Path = typer.Argument(..., exists=True, readable=True),
    cluster: Path = typer.Option(Path("deploy/cluster_profile.example.json"), exists=True, readable=True),
    strategy: Path = typer.Option(Path("deploy/strategy.example.json"), exists=True, readable=True),
    scenarios: Path | None = typer.Option(None, exists=True, readable=True),
    output_dir: Path = typer.Option(Path("reports/generated/matrix")),
) -> None:
    requests = load_requests(trace_path)
    cluster_cfg = load_cluster(cluster)
    base_strategy = load_strategy(strategy)
    scenario_list = load_scenarios(scenarios) if scenarios is not None else default_scenarios()
    strategies = generate_candidate_strategies(base_strategy)
    records = run_strategy_matrix(requests, cluster_cfg, strategies, scenario_list)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "matrix.json", [record.model_dump(mode="json") for record in records])
    write_markdown(output_dir / "matrix.md", render_matrix_report(records))
    typer.echo(f"matrix complete: {output_dir / 'matrix.json'} {output_dir / 'matrix.md'}")


@app.command()
def iterate(
    trace_path: Path = typer.Argument(..., exists=True, readable=True),
    cluster: Path = typer.Option(Path("deploy/cluster_profile.example.json"), exists=True, readable=True),
    strategy: Path = typer.Option(Path("deploy/strategy.example.json"), exists=True, readable=True),
    scenarios: Path | None = typer.Option(None, exists=True, readable=True),
    output_dir: Path = typer.Option(Path("reports/generated/iteration")),
) -> None:
    requests = load_requests(trace_path)
    cluster_cfg = load_cluster(cluster)
    base_strategy = load_strategy(strategy)
    scenario_list = load_scenarios(scenarios) if scenarios is not None else default_scenarios()
    strategies = generate_candidate_strategies(base_strategy)
    records = run_strategy_matrix(requests, cluster_cfg, strategies, scenario_list)
    summary = summarize_iterations(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "iteration_matrix.json", [record.model_dump(mode="json") for record in records])
    write_json(output_dir / "iteration_summary.json", summary)
    write_markdown(output_dir / "iteration.md", render_iteration_report(summary))
    typer.echo(f"iteration complete: {output_dir / 'iteration_summary.json'} {output_dir / 'iteration.md'}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
