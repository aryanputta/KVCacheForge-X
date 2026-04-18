from __future__ import annotations


def kv_compression_factor(bits: int) -> float:
    return 16.0 / float(bits)


def effective_kv_bytes_per_token(base_bytes: int, bits: int) -> int:
    return max(1, int(base_bytes / kv_compression_factor(bits)))


def quality_guardrail_penalty(bits: int) -> float:
    if bits == 16:
        return 0.0
    if bits == 8:
        return 0.02
    return 0.08

