from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from llm_scm.resolution.io_utils import load_json, load_jsonl


@dataclass(slots=True)
class BatchSource:
    source_batch_id: str
    batch_dir: str
    batch_meta: Dict[str, Any]
    batch_summary: Dict[str, Any]
    documents: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]


def load_pipeline_batch(batch_dir: str) -> BatchSource:
    root = Path(batch_dir).resolve()
    return BatchSource(
        source_batch_id=root.name,
        batch_dir=str(root),
        batch_meta=load_json(root / "batch_meta.json"),
        batch_summary=load_json(root / "batch_summary.json"),
        documents=load_jsonl(root / "aggregate" / "all_document_index.jsonl"),
        relationships=load_jsonl(root / "aggregate" / "all_supply_relationships.jsonl"),
    )


def load_v7_batch(batch_dir: str) -> BatchSource:
    return load_pipeline_batch(batch_dir)
