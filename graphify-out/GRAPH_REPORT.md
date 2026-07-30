# Graph Report - .  (2026-07-29)

## Corpus Check
- 24 files · ~11,709 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 165 nodes · 531 edges · 10 communities detected
- Extraction: 45% EXTRACTED · 55% INFERRED · 0% AMBIGUOUS · INFERRED: 291 edges (avg confidence: 0.66)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Community 0|Community 0]]
- [[_COMMUNITY_Community 1|Community 1]]
- [[_COMMUNITY_Community 2|Community 2]]
- [[_COMMUNITY_Community 3|Community 3]]
- [[_COMMUNITY_Community 4|Community 4]]
- [[_COMMUNITY_Community 5|Community 5]]
- [[_COMMUNITY_Community 6|Community 6]]
- [[_COMMUNITY_Community 7|Community 7]]
- [[_COMMUNITY_Community 8|Community 8]]
- [[_COMMUNITY_Community 9|Community 9]]

## God Nodes (most connected - your core abstractions)
1. `run_benchmark()` - 33 edges
2. `CacheState` - 30 edges
3. `LiveKVTracker` - 23 edges
4. `CacheConfig` - 20 edges
5. `DistributedCacheConfig` - 20 edges
6. `LiveKVAllocation` - 19 edges
7. `LiveKVSnapshot` - 19 edges
8. `ExecutionPlan` - 19 edges
9. `PrefillStageResult` - 19 edges
10. `DecodeStageResult` - 19 edges

## Surprising Connections (you probably didn't know these)
- `apply_lpx_offload()` --calls--> `run_benchmark()`  [INFERRED]
  lpx_runtime/offload.py → benchmarks/simulator.py
- `_workload()` --calls--> `RequestTrace`  [INFERRED]
  tests/test_platform.py → kvcacheforge_x/models.py
- `_cluster()` --calls--> `ClusterConfig`  [INFERRED]
  tests/test_platform.py → kvcacheforge_x/models.py
- `test_compute_amplified_strategy_beats_gpu_only_baseline()` --calls--> `KernelConfig`  [INFERRED]
  tests/test_platform.py → kvcacheforge_x/models.py
- `test_compute_amplified_strategy_beats_gpu_only_baseline()` --calls--> `run_benchmark()`  [INFERRED]
  tests/test_platform.py → benchmarks/simulator.py

## Communities

### Community 0 - "Community 0"
Cohesion: 0.13
Nodes (14): CacheState, remote_transfer_latency_ms(), _account_cache_stage(), _account_power_stage(), _build_execution_plan(), _build_locality_hints(), _initialize_cache_state(), _initialize_workers() (+6 more)

### Community 1 - "Community 1"
Cohesion: 0.16
Nodes (23): benchmark(), iterate(), matrix(), schema(), tune(), _write_bundle(), load_cluster(), _load_csv_requests() (+15 more)

### Community 2 - "Community 2"
Cohesion: 0.32
Nodes (24): Enum, BaselineDelta, BenchmarkSummary, ClusterConfig, EvictionPolicy, KernelConfig, RequestResult, RequestTrace (+16 more)

### Community 3 - "Community 3"
Cohesion: 0.14
Nodes (13): BaseModel, IterationCandidate, IterationSummary, LPXConfig, OutputBundle, Recommendation, ScenarioConfig, ScenarioMatrixRecord (+5 more)

### Community 4 - "Community 4"
Cohesion: 0.41
Nodes (15): CacheConfig, DistributedCacheConfig, SchedulerConfig, StrategyConfig, recommend_optimizations(), render_summary_report(), build_gpu_only_baseline(), _cluster() (+7 more)

### Community 5 - "Community 5"
Cohesion: 0.23
Nodes (9): estimate_attention_ms_per_token(), estimate_hbm_stall_pct(), estimate_l2_hit_rate(), estimate_occupancy_pct(), kernel_speedup_factor(), apply_lpx_offload(), effective_kv_bytes_per_token(), kv_compression_factor() (+1 more)

### Community 6 - "Community 6"
Cohesion: 0.29
Nodes (10): _apply_cluster_transforms(), _apply_request_transforms(), apply_scenario(), _apply_strategy_transforms(), _find_iteration_gaps(), run_strategy_matrix(), summarize_iterations(), _weighted_score() (+2 more)

### Community 7 - "Community 7"
Cohesion: 0.2
Nodes (1): Request scheduling policies.

### Community 8 - "Community 8"
Cohesion: 0.83
Nodes (3): build_paper_backed_strategies(), _clone(), _dedupe_by_name()

### Community 9 - "Community 9"
Cohesion: 0.67
Nodes (1): CacheEntry

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `run_benchmark()` connect `Community 0` to `Community 1`, `Community 2`, `Community 4`, `Community 5`, `Community 6`?**
  _High betweenness centrality (0.284) - this node is a cross-community bridge._
- **Why does `CacheState` connect `Community 0` to `Community 9`, `Community 2`, `Community 4`?**
  _High betweenness centrality (0.121) - this node is a cross-community bridge._
- **Why does `run_strategy_matrix()` connect `Community 6` to `Community 0`, `Community 1`, `Community 3`, `Community 4`?**
  _High betweenness centrality (0.103) - this node is a cross-community bridge._
- **Are the 22 inferred relationships involving `run_benchmark()` (e.g. with `test_compute_amplified_strategy_beats_gpu_only_baseline()` and `test_baseline_delta_report_mode_emits_control_comparison()`) actually correct?**
  _`run_benchmark()` has 22 INFERRED edges - model-reasoned connections that need verification._
- **Are the 15 inferred relationships involving `CacheState` (e.g. with `CacheConfig` and `DistributedCacheConfig`) actually correct?**
  _`CacheState` has 15 INFERRED edges - model-reasoned connections that need verification._
- **Are the 17 inferred relationships involving `LiveKVTracker` (e.g. with `CacheState` and `LookupResult`) actually correct?**
  _`LiveKVTracker` has 17 INFERRED edges - model-reasoned connections that need verification._
- **Are the 18 inferred relationships involving `CacheConfig` (e.g. with `CacheEntry` and `LookupResult`) actually correct?**
  _`CacheConfig` has 18 INFERRED edges - model-reasoned connections that need verification._