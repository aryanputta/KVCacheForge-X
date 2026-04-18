from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from distributed_cache.prefix_mesh import remote_transfer_latency_ms
from kvcacheforge_x.models import CacheConfig, DistributedCacheConfig, EvictionPolicy, RequestTrace


@dataclass
class CacheEntry:
    prefix_id: str
    tokens: int
    pages: int
    page_size_tokens: int
    last_used_ms: float
    reuse_count: int
    priority: int
    sla_ms: int
    tenant: str
    reserved: bool = False

    @property
    def allocated_tokens(self) -> int:
        return self.pages * self.page_size_tokens


@dataclass
class LookupResult:
    local_hit: bool = False
    remote_hit: bool = False
    reused_tokens: int = 0
    remote_latency_ms: float = 0.0


class CacheState:
    def __init__(
        self,
        worker_count: int,
        cache_config: CacheConfig,
        distributed_cache: DistributedCacheConfig,
        kv_bytes_per_token: int,
        rdma_bandwidth_gbps: float,
    ) -> None:
        self.worker_count = worker_count
        self.cache_config = cache_config
        self.distributed_cache = distributed_cache
        self.kv_bytes_per_token = kv_bytes_per_token
        self.rdma_bandwidth_gbps = rdma_bandwidth_gbps
        self._entries: list[dict[str, CacheEntry]] = [dict() for _ in range(worker_count)]
        self.evictions = 0
        self.peak_allocated_tokens = 0

    def preview(self, worker_id: int, request: RequestTrace) -> LookupResult:
        return self.lookup(worker_id, request, request.arrived_at_ms, mutate=False)

    def lookup(self, worker_id: int, request: RequestTrace, now_ms: float, mutate: bool = True) -> LookupResult:
        if not self.cache_config.prefix_reuse:
            return LookupResult()
        local_entry = self._entries[worker_id].get(request.prefix_id)
        if local_entry is not None:
            if mutate:
                local_entry.last_used_ms = now_ms
                local_entry.reuse_count += 1
            return LookupResult(
                local_hit=True,
                reused_tokens=min(local_entry.tokens, request.prompt_tokens),
            )
        if not (self.distributed_cache.enabled and self.cache_config.remote_shared_cache):
            return LookupResult()
        best_remote: CacheEntry | None = None
        for other_worker_id, entries in enumerate(self._entries):
            if other_worker_id == worker_id:
                continue
            remote_entry = entries.get(request.prefix_id)
            if remote_entry is None:
                continue
            if best_remote is None:
                best_remote = remote_entry
                continue
            current_key = (min(remote_entry.tokens, request.prompt_tokens), remote_entry.last_used_ms)
            best_key = (min(best_remote.tokens, request.prompt_tokens), best_remote.last_used_ms)
            if current_key > best_key:
                best_remote = remote_entry
        if best_remote is None:
            return LookupResult()
        if mutate:
            best_remote.last_used_ms = now_ms
            best_remote.reuse_count += 1
        reused_tokens = min(best_remote.tokens, request.prompt_tokens)
        latency_ms = remote_transfer_latency_ms(
            reused_tokens=reused_tokens,
            kv_bytes_per_token=self.kv_bytes_per_token,
            rdma_bandwidth_gbps=min(self.distributed_cache.rdma_bandwidth_gbps, self.rdma_bandwidth_gbps),
            base_penalty_ms=self.distributed_cache.remote_hit_penalty_ms,
            smartnic_prefetch=self.distributed_cache.smartnic_prefetch,
            prefetch_gain=self.distributed_cache.prefetch_gain,
        )
        return LookupResult(
            remote_hit=True,
            reused_tokens=reused_tokens,
            remote_latency_ms=latency_ms,
        )

    def store(self, worker_id: int, request: RequestTrace, now_ms: float) -> None:
        if not self.cache_config.prefix_reuse and not self.cache_config.predictive_warming:
            return
        existing = self._entries[worker_id].get(request.prefix_id)
        token_budget = request.prompt_tokens if existing is None else max(existing.tokens, request.prompt_tokens)
        page_size = self.page_size_tokens_for(token_budget)
        pages = ceil(token_budget / page_size)
        reserved = request.priority >= 4 or token_budget >= max(self.cache_config.reserve_tokens, 1)
        self._entries[worker_id][request.prefix_id] = CacheEntry(
            prefix_id=request.prefix_id,
            tokens=token_budget,
            pages=pages,
            page_size_tokens=page_size,
            last_used_ms=now_ms,
            reuse_count=1 if existing is None else existing.reuse_count + 1,
            priority=request.priority if existing is None else max(existing.priority, request.priority),
            sla_ms=request.sla_ms if existing is None else min(existing.sla_ms, request.sla_ms),
            tenant=request.tenant,
            reserved=reserved if existing is None else (existing.reserved or reserved),
        )
        self._ensure_capacity(worker_id, now_ms)
        self.peak_allocated_tokens = max(self.peak_allocated_tokens, self.total_allocated_tokens())

    def page_size_tokens_for(self, token_count: int) -> int:
        if not self.cache_config.adaptive_page_sizing:
            return self.cache_config.page_size_tokens
        if token_count <= 512:
            return min(self.cache_config.page_size_tokens, 64)
        if token_count >= 4_096:
            return max(self.cache_config.page_size_tokens, 256)
        return self.cache_config.page_size_tokens

    def current_allocated_tokens(self, worker_id: int) -> int:
        return sum(entry.allocated_tokens for entry in self._entries[worker_id].values())

    def current_live_tokens(self, worker_id: int) -> int:
        return sum(entry.tokens for entry in self._entries[worker_id].values())

    def total_allocated_tokens(self) -> int:
        return sum(self.current_allocated_tokens(worker_id) for worker_id in range(self.worker_count))

    def total_fragmentation_rate(self) -> float:
        allocated = 0
        wasted = 0
        for entries in self._entries:
            for entry in entries.values():
                allocated += entry.allocated_tokens
                wasted += entry.allocated_tokens - entry.tokens
        if allocated == 0:
            return 0.0
        return wasted / allocated

    def _ensure_capacity(self, worker_id: int, now_ms: float) -> None:
        capacity = self.cache_config.effective_capacity_tokens
        entries = self._entries[worker_id]
        while self.current_allocated_tokens(worker_id) > capacity and entries:
            victim_key = self._pick_victim(entries, now_ms)
            entries.pop(victim_key, None)
            self.evictions += 1

    def _pick_victim(self, entries: dict[str, CacheEntry], now_ms: float) -> str:
        policy = self.cache_config.eviction_policy
        if policy == EvictionPolicy.PAGED_LRU:
            return min(entries.items(), key=lambda item: item[1].last_used_ms)[0]
        if policy == EvictionPolicy.PREFIX_PRIORITY:
            return min(entries.items(), key=lambda item: self._prefix_priority_score(item[1], now_ms))[0]
        if policy == EvictionPolicy.SLA_PRIORITY:
            return min(entries.items(), key=lambda item: self._sla_priority_score(item[1], now_ms))[0]
        return self._burst_reserve_victim(entries, now_ms)

    def _prefix_priority_score(self, entry: CacheEntry, now_ms: float) -> tuple[float, float]:
        age_ms = max(0.0, now_ms - entry.last_used_ms)
        keep_score = (entry.reuse_count * 3.0) + (entry.priority * 2.0) - (age_ms / 1_000.0)
        return keep_score, age_ms

    def _sla_priority_score(self, entry: CacheEntry, now_ms: float) -> tuple[float, float]:
        age_ms = max(0.0, now_ms - entry.last_used_ms)
        keep_score = (10_000.0 / entry.sla_ms) + (entry.priority * 5.0) + entry.reuse_count - (age_ms / 1_500.0)
        return keep_score, age_ms

    def _burst_reserve_victim(self, entries: dict[str, CacheEntry], now_ms: float) -> str:
        reserved_tokens = sum(entry.tokens for entry in entries.values() if entry.reserved)
        if reserved_tokens > self.cache_config.reserve_tokens:
            reserved_pool = {key: entry for key, entry in entries.items() if entry.reserved}
            return min(reserved_pool.items(), key=lambda item: self._prefix_priority_score(item[1], now_ms))[0]
        non_reserved = {key: entry for key, entry in entries.items() if not entry.reserved}
        if non_reserved:
            return min(non_reserved.items(), key=lambda item: item[1].last_used_ms)[0]
        return min(entries.items(), key=lambda item: item[1].last_used_ms)[0]
