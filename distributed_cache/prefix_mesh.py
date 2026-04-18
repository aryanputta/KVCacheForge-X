from __future__ import annotations


def remote_transfer_latency_ms(
    reused_tokens: int,
    kv_bytes_per_token: int,
    rdma_bandwidth_gbps: float,
    base_penalty_ms: float,
    smartnic_prefetch: bool,
    prefetch_gain: float,
) -> float:
    if reused_tokens <= 0:
        return 0.0
    bandwidth_gbs = rdma_bandwidth_gbps / 8.0
    transfer_bytes = reused_tokens * kv_bytes_per_token
    transfer_ms = (transfer_bytes / (bandwidth_gbs * 1_000_000_000.0)) * 1_000.0
    total_ms = transfer_ms + base_penalty_ms
    if smartnic_prefetch:
        total_ms *= max(0.1, 1.0 - prefetch_gain)
    return total_ms

