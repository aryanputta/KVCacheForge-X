from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, TypeAdapter

from kvcacheforge_x.models import ClusterConfig, RequestTrace, ScenarioConfig, StrategyConfig

T = TypeVar("T", bound=BaseModel)


def load_requests(path: Path) -> list[RequestTrace]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return _load_jsonl_requests(path)
    if suffix == ".csv":
        return _load_csv_requests(path)
    raise ValueError(f"unsupported request trace format: {path}")


def _load_jsonl_requests(path: Path) -> list[RequestTrace]:
    requests: list[RequestTrace] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            requests.append(RequestTrace.model_validate(json.loads(line)))
    return requests


def _load_csv_requests(path: Path) -> list[RequestTrace]:
    requests: list[RequestTrace] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            requests.append(RequestTrace.model_validate(row))
    return requests


def load_cluster(path: Path) -> ClusterConfig:
    return _load_model(path, ClusterConfig)


def load_strategy(path: Path) -> StrategyConfig:
    return _load_model(path, StrategyConfig)


def load_scenarios(path: Path) -> list[ScenarioConfig]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("scenario config must be a JSON list")
    return [ScenarioConfig.model_validate(item) for item in payload]


def _load_model(path: Path, model_type: type[T]) -> T:
    return model_type.model_validate(json.loads(path.read_text(encoding="utf-8")))


def write_json(path: Path, payload: Any) -> None:
    serializable = payload
    if isinstance(payload, BaseModel):
        serializable = payload.model_dump(mode="json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serializable, indent=2, sort_keys=True), encoding="utf-8")


def write_markdown(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def model_field_names(model_type: type[BaseModel]) -> list[str]:
    adapter = TypeAdapter(model_type)
    schema = adapter.json_schema()
    props = schema.get("properties", {})
    return sorted(str(key) for key in props)
