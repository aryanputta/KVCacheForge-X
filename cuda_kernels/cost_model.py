from __future__ import annotations

from kvcacheforge_x.models import CacheConfig, ClusterConfig, KernelConfig
from quantization.policies import effective_kv_bytes_per_token


def kernel_speedup_factor(kernel: KernelConfig) -> float:
    speedup = kernel.custom_speedup
    if kernel.persistent_attention:
        speedup += 0.07
    if kernel.async_memcpy:
        speedup += 0.04
    if kernel.kv_gather_fusion:
        speedup += 0.03
    if kernel.cuda_graph_replay:
        speedup += 0.02
    if kernel.sliding_window_attention:
        speedup += 0.03
    return max(1.0, speedup)


def estimate_attention_ms_per_token(
    context_tokens: int,
    reusable_tokens: int,
    live_tokens: int,
    cluster_contention_tokens: int,
    cluster: ClusterConfig,
    cache: CacheConfig,
    kernel: KernelConfig,
) -> float:
    bytes_per_token = effective_kv_bytes_per_token(cluster.kv_bytes_per_token, cache.quantization_bits)
    bandwidth_gbs = cluster.hbm_bandwidth_gbps / 8.0
    raw_ms = (context_tokens * bytes_per_token / (bandwidth_gbs * 1_000_000_000.0)) * 1_000.0
    capacity = max(float(cache.effective_capacity_tokens), 1.0)
    reusable_pressure = reusable_tokens / capacity
    live_pressure = live_tokens / capacity
    contention_pressure = cluster_contention_tokens / capacity
    stall_multiplier = (
        1.0
        + max(0.0, reusable_pressure - 0.35) * 0.95
        + (live_pressure * 0.70)
        + (contention_pressure * 0.30)
    )
    return raw_ms * stall_multiplier / kernel_speedup_factor(kernel)


def estimate_hbm_stall_pct(
    context_tokens: int,
    reusable_tokens: int,
    live_tokens: int,
    cluster_contention_tokens: int,
    cluster: ClusterConfig,
    cache: CacheConfig,
    kernel: KernelConfig,
    enable_lpx_offload: bool,
) -> float:
    capacity = max(float(cache.effective_capacity_tokens), 1.0)
    reusable_pressure = reusable_tokens / capacity
    live_pressure = live_tokens / capacity
    contention_pressure = cluster_contention_tokens / capacity
    context_term = min(45.0, context_tokens / 220.0)
    pressure_term = (
        max(0.0, reusable_pressure - 0.35) * 38.0
        + live_pressure * 26.0
        + contention_pressure * 16.0
    )
    quant_relief = (cache.compression_factor - 1.0) * 7.5
    kernel_relief = (kernel_speedup_factor(kernel) - 1.0) * 18.0
    offload_relief = 6.0 if enable_lpx_offload else 0.0
    return max(0.0, min(95.0, context_term + pressure_term - quant_relief - kernel_relief - offload_relief))


def estimate_l2_hit_rate(cache: CacheConfig, kernel: KernelConfig) -> float:
    base = 0.42
    if cache.quantization_bits == 8:
        base += 0.06
    if cache.quantization_bits == 4:
        base += 0.10
    if cache.adaptive_page_sizing:
        base += 0.05
    if kernel.kv_gather_fusion:
        base += 0.04
    if kernel.sliding_window_attention or cache.sliding_window_tokens is not None:
        base += 0.03
    return min(0.96, base)


def estimate_occupancy_pct(kernel: KernelConfig, queue_depth: int) -> float:
    base = 58.0 + min(22.0, queue_depth * 3.0)
    if kernel.persistent_attention:
        base += 8.0
    if kernel.async_memcpy:
        base += 4.0
    return min(98.0, base)
