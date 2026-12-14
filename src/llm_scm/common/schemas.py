from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Literal, Optional


@dataclass(slots=True)
class DocumentRecord:
    doc_id: str
    pdf_path: str
    mineru_dir: str
    full_md_path: str
    text_length: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ChunkRecord:
    chunk_id: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int
    content: str
    content_length: int
    token_estimate: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class FilterResult:
    run_no: int
    chunk_id: str
    decision: Literal["yes", "no", "unknown"]
    confidence: Optional[float]
    reason: str
    raw_response: str
    parsed_ok: bool
    token_usage: Dict[str, int]
    chunk: ChunkRecord

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["chunk"] = self.chunk.to_dict()
        return out


@dataclass(slots=True)
class ExtractionResult:
    run_no: int
    chunk_id: str
    model_provider: str
    model_name: str
    raw_response: str
    parsed_json: Dict[str, Any]
    parsed_ok: bool
    token_usage: Dict[str, int]
    chunk: ChunkRecord

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["chunk"] = self.chunk.to_dict()
        return out


@dataclass(slots=True)
class ConsensusResult:
    chunk_id: str
    model_provider: str
    model_name: str
    raw_response: str
    parsed_json: Dict[str, Any]
    parsed_ok: bool
    token_usage: Dict[str, int]
    chunk: ChunkRecord
    source_runs: List[int]
    source_record_count: int

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["chunk"] = self.chunk.to_dict()
        return out
