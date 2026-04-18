from __future__ import annotations

from dataclasses import dataclass

from kvcacheforge_x.models import ClusterConfig


@dataclass
class OffloadResult:
    ffn_ms: float
    transfer_ms: float
    gpu_busy_ms_saved: float
    lpx_energy_joules: float


def apply_lpx_offload(
    decode_tokens: int,
    base_ffn_ms: float,
    cluster: ClusterConfig,
    enabled: bool,
) -> OffloadResult:
    if not enabled or not cluster.lpx.enabled:
        return OffloadResult(
            ffn_ms=base_ffn_ms,
            transfer_ms=0.0,
            gpu_busy_ms_saved=0.0,
            lpx_energy_joules=0.0,
        )

    lpx_compute_ms = (decode_tokens / cluster.lpx.ffn_tokens_per_s) * 1_000.0
    activation_bytes = decode_tokens * max(cluster.kv_bytes_per_token // 8, 8_192)
    lpx_bandwidth_gbs = cluster.lpx.transfer_bandwidth_gbps / 8.0
    transfer_ms = (activation_bytes / (lpx_bandwidth_gbs * 1_000_000_000.0)) * 1_000.0
    transfer_ms += cluster.lpx.deterministic_pipeline_latency_ms

    accelerated_ffn_ms = min(base_ffn_ms * 0.5, lpx_compute_ms)
    total_ffn_ms = accelerated_ffn_ms + transfer_ms
    gpu_busy_ms_saved = max(0.0, base_ffn_ms - accelerated_ffn_ms)
    lpx_energy_joules = (total_ffn_ms / 1_000.0) * cluster.lpx.power_w
    return OffloadResult(
        ffn_ms=total_ffn_ms,
        transfer_ms=transfer_ms,
        gpu_busy_ms_saved=gpu_busy_ms_saved,
        lpx_energy_joules=lpx_energy_joules,
    )

