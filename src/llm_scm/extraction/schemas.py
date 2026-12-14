from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from llm_scm.common.schemas import ChunkRecord


@dataclass(slots=True)
class ExtractionResult:
    run_no: int
    chunk_id: str
    requested_model_alias: str
    actual_model_alias: str
    model_provider: str
    model_name: str
    raw_response: str
    parsed_json: Dict[str, Any]
    parsed_ok: bool
    token_usage: Dict[str, int]
    chunk: ChunkRecord
    fallback_used: bool
    fallback_reason: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["chunk"] = self.chunk.to_dict()
        return out


@dataclass(slots=True)
class ConsensusResult:
    chunk_id: str
    requested_model_alias: str
    actual_model_alias: str
    model_provider: str
    model_name: str
    raw_response: str
    parsed_json: Dict[str, Any]
    parsed_ok: bool
    token_usage: Dict[str, int]
    chunk: ChunkRecord
    source_runs: List[int]
    source_record_count: int
    fallback_used: bool
    fallback_reason: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["chunk"] = self.chunk.to_dict()
        return out
