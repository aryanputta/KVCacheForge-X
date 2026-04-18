from __future__ import annotations

from dataclasses import dataclass
from math import inf
from typing import Sequence

from kvcacheforge_x.models import RequestTrace, SchedulerConfig, SchedulerPolicy


@dataclass
class WorkerState:
    worker_id: int
    node_id: int
    available_at_ms: float = 0.0
    busy_ms: float = 0.0


@dataclass
class LocalityHint:
    worker_id: int
    local_reuse_tokens: int = 0
    remote_reuse_tokens: int = 0


def assign_worker(
    request: RequestTrace,
    workers: Sequence[WorkerState],
    hints: dict[int, LocalityHint],
    scheduler: SchedulerConfig,
) -> WorkerState:
    best_worker: WorkerState | None = None
    best_score = inf
    for worker in workers:
        hint = hints.get(worker.worker_id, LocalityHint(worker.worker_id))
        queue_delay_ms = max(0.0, worker.available_at_ms - request.arrived_at_ms)
        score = _score_request(queue_delay_ms, request, hint, scheduler)
        if score < best_score:
            best_score = score
            best_worker = worker
    if best_worker is None:
        raise RuntimeError("no workers available")
    return best_worker


def _score_request(
    queue_delay_ms: float,
    request: RequestTrace,
    hint: LocalityHint,
    scheduler: SchedulerConfig,
) -> float:
    local_bonus_ms = hint.local_reuse_tokens / 256.0
    remote_bonus_ms = hint.remote_reuse_tokens / 768.0
    priority_bonus_ms = request.priority * 4.0
    sla_bonus_ms = min(20.0, 10_000.0 / request.sla_ms)

    if scheduler.policy == SchedulerPolicy.FIFO:
        return queue_delay_ms
    if scheduler.policy == SchedulerPolicy.PREFIX_LOCALITY:
        return queue_delay_ms - local_bonus_ms - (0.5 * remote_bonus_ms)
    if scheduler.policy == SchedulerPolicy.ADAPTIVE:
        reserve_penalty_ms = request.decode_tokens * scheduler.decode_lane_reserve_pct * 0.1
        return queue_delay_ms - (1.4 * local_bonus_ms) - (0.8 * remote_bonus_ms) - priority_bonus_ms - sla_bonus_ms + reserve_penalty_ms

    batch_bonus_ms = min(scheduler.batching_window_ms * 2.5, request.prompt_tokens / 512.0)
    return queue_delay_ms - (1.6 * local_bonus_ms) - remote_bonus_ms - priority_bonus_ms - sla_bonus_ms - batch_bonus_ms

