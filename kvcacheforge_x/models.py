from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EvictionPolicy(str, Enum):
    PAGED_LRU = "paged_lru"
    PREFIX_PRIORITY = "prefix_priority"
    SLA_PRIORITY = "sla_priority"
    BURST_RESERVE = "burst_reserve"


class SchedulerPolicy(str, Enum):
    FIFO = "fifo"
    PREFIX_LOCALITY = "prefix_locality"
    ADAPTIVE = "adaptive"
    RL_PROXY = "rl_proxy"


class ServingBackend(str, Enum):
    HUGGING_FACE_TRANSFORMERS = "huggingface_transformers"
    VLLM = "vllm"
    SGLANG = "sglang"
    TENSORRT_LLM = "tensorrt_llm"
    LLAMA_CPP = "llama_cpp"


class RequestTrace(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    request_id: str
    arrived_at_ms: int = Field(ge=0)
    prefix_id: str
    prompt_tokens: int = Field(gt=0)
    decode_tokens: int = Field(gt=0)
    tenant: str = "default"
    priority: int = Field(default=1, ge=1, le=5)
    sla_ms: int = Field(default=2_000, gt=0)
    streaming: bool = False
    warm_prefill: bool = False


class LPXConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    enabled: bool = True
    ffn_tokens_per_s: float = Field(default=5_000.0, gt=0)
    transfer_bandwidth_gbps: float = Field(default=320.0, gt=0)
    deterministic_pipeline_latency_ms: float = Field(default=0.25, ge=0)
    power_w: float = Field(default=130.0, gt=0)


class ClusterConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    name: str = "default-cluster"
    node_count: int = Field(default=2, gt=0)
    gpus_per_node: int = Field(default=4, gt=0)
    prefill_tokens_per_s: float = Field(default=20_000.0, gt=0)
    decode_tokens_per_s: float = Field(default=1_500.0, gt=0)
    hbm_bandwidth_gbps: float = Field(default=3_200.0, gt=0)
    kv_bytes_per_token: int = Field(default=262_144, gt=0)
    gpu_power_w: float = Field(default=700.0, gt=0)
    idle_power_w: float = Field(default=95.0, gt=0)
    rack_rdma_bandwidth_gbps: float = Field(default=200.0, gt=0)
    lpx: LPXConfig = Field(default_factory=LPXConfig)

    @property
    def total_gpus(self) -> int:
        return self.node_count * self.gpus_per_node


class CacheConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    eviction_policy: EvictionPolicy = EvictionPolicy.PAGED_LRU
    capacity_tokens: int = Field(default=24_000, gt=0)
    page_size_tokens: int = Field(default=128, gt=0)
    reserve_tokens: int = Field(default=4_096, ge=0)
    prefix_reuse: bool = True
    remote_shared_cache: bool = True
    predictive_warming: bool = False
    adaptive_page_sizing: bool = True
    sliding_window_tokens: int | None = Field(default=None, gt=0)
    quantization_bits: int = Field(default=16)

    @field_validator("quantization_bits")
    @classmethod
    def validate_bits(cls, value: int) -> int:
        if value not in {4, 8, 16}:
            raise ValueError("quantization_bits must be one of 4, 8, or 16")
        return value

    @property
    def compression_factor(self) -> float:
        return 16.0 / float(self.quantization_bits)

    @property
    def effective_capacity_tokens(self) -> int:
        return int(self.capacity_tokens * self.compression_factor)


class DistributedCacheConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    enabled: bool = True
    rdma_bandwidth_gbps: float = Field(default=200.0, gt=0)
    remote_hit_penalty_ms: float = Field(default=0.45, ge=0)
    smartnic_prefetch: bool = False
    prefetch_gain: float = Field(default=0.20, ge=0.0, le=0.9)


class KernelConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    persistent_attention: bool = True
    sliding_window_attention: bool = False
    async_memcpy: bool = True
    kv_gather_fusion: bool = True
    cuda_graph_replay: bool = True
    custom_speedup: float = Field(default=1.0, gt=0)


class SchedulerConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    policy: SchedulerPolicy = SchedulerPolicy.ADAPTIVE
    batching_window_ms: float = Field(default=2.0, ge=0)
    decode_lane_reserve_pct: float = Field(default=0.15, ge=0.0, le=0.9)


class StrategyConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    name: str = "baseline"
    cache: CacheConfig = Field(default_factory=CacheConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    kernel: KernelConfig = Field(default_factory=KernelConfig)
    distributed_cache: DistributedCacheConfig = Field(default_factory=DistributedCacheConfig)
    enable_lpx_offload: bool = False
    research_basis: list[str] = Field(default_factory=list)
    notes: str = ""


class RequestResult(BaseModel):
    request_id: str
    worker_id: int
    node_id: int
    arrival_ms: float
    start_ms: float
    finish_ms: float
    ttft_ms: float
    total_latency_ms: float
    tpot_ms: float
    prefix_reuse_tokens: int
    local_cache_hit: bool
    remote_cache_hit: bool
    eviction_count: int
    kv_memory_tokens: int
    reusable_kv_tokens: int
    live_kv_tokens: int
    cluster_live_kv_tokens: int
    energy_joules: float
    hbm_stall_pct: float
    l2_hit_rate: float
    occupancy_pct: float


class BenchmarkSummary(BaseModel):
    strategy_name: str
    request_count: int
    total_input_tokens: int
    total_output_tokens: int
    throughput_tps: float
    ttft_ms_p50: float
    ttft_ms_p95: float
    latency_ms_p50: float
    latency_ms_p95: float
    latency_ms_p99: float
    tpot_ms_p50: float
    cache_hit_rate: float
    remote_hit_rate: float
    eviction_rate: float
    fragmentation_rate: float
    gpu_busy_pct: float
    hbm_stall_pct: float
    avg_l2_hit_rate: float
    avg_occupancy_pct: float
    avg_reusable_kv_tokens: float
    avg_live_kv_tokens: float
    peak_memory_gb: float
    peak_reusable_kv_gb: float
    peak_live_kv_gb: float
    peak_total_kv_gb: float
    tokens_per_watt: float
    users_per_gpu: float
    decode_efficiency: float
    makespan_ms: float


class ServingBenchmarkResult(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    backend: ServingBackend
    model: str
    gpu: str
    prompt_tokens: int = Field(gt=0)
    decode_tokens: int = Field(gt=0)
    concurrency: int = Field(gt=0)
    ttft_ms_p50: float = Field(ge=0)
    ttft_ms_p95: float = Field(ge=0)
    ttft_ms_p99: float | None = Field(default=None, ge=0)
    latency_ms_p50: float = Field(ge=0)
    latency_ms_p95: float = Field(ge=0)
    latency_ms_p99: float | None = Field(default=None, ge=0)
    tokens_per_second: float = Field(gt=0)
    peak_vram_gb: float | None = Field(default=None, ge=0)
    kv_memory_gb: float | None = Field(default=None, ge=0)
    gpu_utilization_pct: float | None = Field(default=None, ge=0, le=100)
    cost_per_1k_tokens_usd: float | None = Field(default=None, ge=0)
    warmup_iterations: int = Field(default=0, ge=0)
    measured_iterations: int = Field(gt=0)
    command: str
    notes: str = ""

    @field_validator("model", "gpu", "command")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be empty")
        return stripped

    @model_validator(mode="after")
    def validate_percentile_order(self) -> "ServingBenchmarkResult":
        if self.ttft_ms_p95 < self.ttft_ms_p50:
            raise ValueError("ttft_ms_p95 must be greater than or equal to ttft_ms_p50")
        if self.ttft_ms_p99 is not None and self.ttft_ms_p99 < self.ttft_ms_p95:
            raise ValueError("ttft_ms_p99 must be greater than or equal to ttft_ms_p95")
        if self.latency_ms_p95 < self.latency_ms_p50:
            raise ValueError("latency_ms_p95 must be greater than or equal to latency_ms_p50")
        if self.latency_ms_p99 is not None and self.latency_ms_p99 < self.latency_ms_p95:
            raise ValueError("latency_ms_p99 must be greater than or equal to latency_ms_p95")
        return self


class BaselineDelta(BaseModel):
    baseline_strategy_name: str
    ttft_ms_p50_delta: float
    ttft_ms_p50_delta_pct: float
    latency_ms_p99_delta: float
    latency_ms_p99_delta_pct: float
    users_per_gpu_delta: float
    users_per_gpu_delta_pct: float
    hbm_stall_pct_delta: float
    hbm_stall_pct_delta_pct: float
    tokens_per_watt_delta: float
    tokens_per_watt_delta_pct: float


class Recommendation(BaseModel):
    cause: str
    suggested_fix: str
    rationale: str


class OutputBundle(BaseModel):
    summary_path: Path
    report_path: Path


class TuningRecord(BaseModel):
    strategy_name: str
    throughput_tps: float
    latency_ms_p99: float
    decode_efficiency: float
    score: float
    notes: str = ""
    research_basis: list[str] = Field(default_factory=list)


class SchemaBundle(BaseModel):
    trace_fields: list[str]
    cluster_fields: list[str]
    strategy_fields: list[str]
    scenario_fields: list[str]

    @model_validator(mode="after")
    def ensure_non_empty(self) -> "SchemaBundle":
        if not self.trace_fields or not self.cluster_fields or not self.strategy_fields or not self.scenario_fields:
            raise ValueError("schema bundle lists cannot be empty")
        return self


class ScenarioConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    name: str
    weight: float = Field(default=1.0, gt=0)
    arrival_burst_factor: float = Field(default=1.0, gt=0)
    prompt_scale: float = Field(default=1.0, gt=0)
    decode_scale: float = Field(default=1.0, gt=0)
    network_delay_scale: float = Field(default=1.0, gt=0)
    hbm_bandwidth_scale: float = Field(default=1.0, gt=0)
    prefill_speed_scale: float = Field(default=1.0, gt=0)
    decode_speed_scale: float = Field(default=1.0, gt=0)
    kv_capacity_scale: float = Field(default=1.0, gt=0)
    power_scale: float = Field(default=1.0, gt=0)
    failed_nodes: int = Field(default=0, ge=0)
    notes: str = ""


class ScenarioMatrixRecord(BaseModel):
    scenario_name: str
    strategy_name: str
    scenario_weight: float
    weighted_score: float
    strategy_notes: str = ""
    research_basis: list[str] = Field(default_factory=list)
    summary: BenchmarkSummary
    baseline_summary: BenchmarkSummary
    baseline_delta: BaselineDelta


class IterationCandidate(BaseModel):
    strategy_name: str
    aggregate_score: float
    scenario_scores: dict[str, float]
    avg_latency_ms_p99: float
    avg_tokens_per_watt: float
    avg_hbm_stall_pct: float
    notes: str = ""
    research_basis: list[str] = Field(default_factory=list)


class IterationSummary(BaseModel):
    winner_strategy_name: str
    candidates: list[IterationCandidate]
    scenario_names: list[str]
    scenario_winners: dict[str, str] = Field(default_factory=dict)
    gap_findings: list[str]
