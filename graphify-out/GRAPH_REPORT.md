# Graph Report - .  (2026-07-29)

## Corpus Check
- 25 files · ~12,472 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 175 nodes · 549 edges · 11 communities detected
- Extraction: 46% EXTRACTED · 54% INFERRED · 0% AMBIGUOUS · INFERRED: 294 edges (avg confidence: 0.66)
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
- [[_COMMUNITY_Community 10|Community 10]]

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
- `_workload()` --calls--> `RequestTrace`  [INFERRED]
  tests/test_platform.py → kvcacheforge_x/models.py
- `_cluster()` --calls--> `ClusterConfig`  [INFERRED]
  tests/test_platform.py → kvcacheforge_x/models.py
- `test_compute_amplified_strategy_beats_gpu_only_baseline()` --calls--> `KernelConfig`  [INFERRED]
  tests/test_platform.py → kvcacheforge_x/models.py
- `test_compute_amplified_strategy_beats_gpu_only_baseline()` --calls--> `run_benchmark()`  [INFERRED]
  tests/test_platform.py → benchmarks/simulator.py
- `test_compute_amplified_strategy_beats_gpu_only_baseline()` --calls--> `recommend_optimizations()`  [INFERRED]
  tests/test_platform.py → benchmarks/recommender.py

## Communities

### Community 0 - "Community 0"
Cohesion: 0.13
Nodes (22): estimate_attention_ms_per_token(), estimate_hbm_stall_pct(), estimate_l2_hit_rate(), estimate_occupancy_pct(), kernel_speedup_factor(), apply_lpx_offload(), assign_worker(), _score_request() (+14 more)

### Community 1 - "Community 1"
Cohesion: 0.1
Nodes (19): BaseModel, schema(), model_field_names(), IterationCandidate, IterationSummary, LPXConfig, OutputBundle, Recommendation (+11 more)

### Community 2 - "Community 2"
Cohesion: 0.2
Nodes (20): benchmark(), iterate(), matrix(), tune(), _write_bundle(), load_cluster(), _load_csv_requests(), _load_jsonl_requests() (+12 more)

### Community 3 - "Community 3"
Cohesion: 0.39
Nodes (22): Enum, BaselineDelta, BenchmarkSummary, ClusterConfig, EvictionPolicy, KernelConfig, RequestResult, RequestTrace (+14 more)

### Community 4 - "Community 4"
Cohesion: 0.18
Nodes (4): CacheEntry, CacheState, _account_cache_stage(), test_cache_state_skips_persistence_when_prefix_reuse_is_disabled()

### Community 5 - "Community 5"
Cohesion: 0.45
Nodes (14): CacheConfig, DistributedCacheConfig, SchedulerConfig, StrategyConfig, render_summary_report(), build_gpu_only_baseline(), _cluster(), test_baseline_delta_report_mode_emits_control_comparison() (+6 more)

### Community 6 - "Community 6"
Cohesion: 0.2
Nodes (1): Request scheduling policies.

### Community 7 - "Community 7"
Cohesion: 0.33
Nodes (9): cuda_memory_gb(), gpu_name(), load_prompts(), main(), parse_args(), percentile(), run_benchmark(), test_transformers_adapter_percentile_handles_small_samples() (+1 more)

### Community 8 - "Community 8"
Cohesion: 0.52
Nodes (6): _apply_cluster_transforms(), _apply_request_transforms(), apply_scenario(), _apply_strategy_transforms(), run_strategy_matrix(), _weighted_score()

### Community 9 - "Community 9"
Cohesion: 0.67
Nodes (2): effective_kv_bytes_per_token(), kv_compression_factor()

### Community 10 - "Community 10"
Cohesion: 0.83
Nodes (3): build_paper_backed_strategies(), _clone(), _dedupe_by_name()

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `run_benchmark()` connect `Community 0` to `Community 1`, `Community 2`, `Community 3`, `Community 4`, `Community 5`, `Community 8`?**
  _High betweenness centrality (0.267) - this node is a cross-community bridge._
- **Why does `CacheState` connect `Community 4` to `Community 0`, `Community 3`, `Community 5`?**
  _High betweenness centrality (0.115) - this node is a cross-community bridge._
- **Why does `run_strategy_matrix()` connect `Community 8` to `Community 0`, `Community 1`, `Community 2`, `Community 5`?**
  _High betweenness centrality (0.095) - this node is a cross-community bridge._
- **Are the 22 inferred relationships involving `run_benchmark()` (e.g. with `test_compute_amplified_strategy_beats_gpu_only_baseline()` and `test_baseline_delta_report_mode_emits_control_comparison()`) actually correct?**
  _`run_benchmark()` has 22 INFERRED edges - model-reasoned connections that need verification._
- **Are the 15 inferred relationships involving `CacheState` (e.g. with `CacheConfig` and `DistributedCacheConfig`) actually correct?**
  _`CacheState` has 15 INFERRED edges - model-reasoned connections that need verification._
- **Are the 17 inferred relationships involving `LiveKVTracker` (e.g. with `CacheState` and `LookupResult`) actually correct?**
  _`LiveKVTracker` has 17 INFERRED edges - model-reasoned connections that need verification._
- **Are the 18 inferred relationships involving `CacheConfig` (e.g. with `CacheEntry` and `LookupResult`) actually correct?**
  _`CacheConfig` has 18 INFERRED edges - model-reasoned connections that need verification._