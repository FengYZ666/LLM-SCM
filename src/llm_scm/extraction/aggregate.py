from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

from llm_scm.common.io_utils import ensure_dir, summarize_token_usage, write_json, write_jsonl


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _merge_usage(rows: List[Dict[str, int]]) -> Dict[str, int]:
    return summarize_token_usage(rows)


def build_batch_aggregates(
    batch_run_dir: str,
    manifest_rows: List[Dict[str, Any]],
    batch_errors: List[Dict[str, Any]],
) -> Dict[str, Any]:
    batch_dir = Path(batch_run_dir).resolve()
    aggregate_dir = batch_dir / "aggregate"
    ensure_dir(str(aggregate_dir))

    all_indexes: List[Dict[str, Any]] = []
    all_relationships: List[Dict[str, Any]] = []
    all_consensus_records: List[Dict[str, Any]] = []
    all_extraction_records: List[Dict[str, Any]] = []
    usage_rows: List[Dict[str, int]] = []

    for row in manifest_rows:
        if row.get("status") not in {"success", "skipped_existing"}:
            continue

        doc_dir = Path(str(row["out_dir"]))
        index_path = doc_dir / "final" / "document_index.json"
        final_path = doc_dir / "final" / "final_extractions.json"
        if not index_path.exists() or not final_path.exists():
            batch_errors.append(
                {
                    "doc_key": row.get("doc_key"),
                    "stage": "aggregate",
                    "error_type": "missing_output_file",
                    "error_message": f"missing {index_path.name} or {final_path.name}",
                }
            )
            continue

        index_obj = _load_json(index_path)
        final_obj = _load_json(final_path)

        index_row = dict(index_obj)
        index_row.setdefault("doc_key", row.get("doc_key"))
        index_row.setdefault("source_dir_name", row.get("source_dir_name"))
        index_row.setdefault("status", row.get("status"))
        all_indexes.append(index_row)

        usage = index_obj.get("token_usage", {})
        if isinstance(usage, dict):
            usage_rows.append(
                {
                    "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                    "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                    "total_tokens": int(usage.get("total_tokens", 0) or 0),
                }
            )

        for rel in final_obj.get("supply_relationships", []) or []:
            if not isinstance(rel, dict):
                continue
            rel_row = dict(rel)
            rel_row.setdefault("doc_key", row.get("doc_key"))
            rel_row.setdefault("doc_id", row.get("doc_id"))
            rel_row.setdefault("pdf_path", row.get("pdf_path"))
            rel_row.setdefault("source_dir_name", row.get("source_dir_name"))
            all_relationships.append(rel_row)

        for rec in final_obj.get("consensus_records", []) or []:
            if not isinstance(rec, dict):
                continue
            rec_row = dict(rec)
            rec_row.setdefault("doc_key", row.get("doc_key"))
            rec_row.setdefault("doc_id", row.get("doc_id"))
            rec_row.setdefault("pdf_path", row.get("pdf_path"))
            rec_row.setdefault("source_dir_name", row.get("source_dir_name"))
            all_consensus_records.append(rec_row)

        for rec in final_obj.get("extraction_records", []) or []:
            if not isinstance(rec, dict):
                continue
            rec_row = dict(rec)
            rec_row.setdefault("doc_key", row.get("doc_key"))
            rec_row.setdefault("doc_id", row.get("doc_id"))
            rec_row.setdefault("pdf_path", row.get("pdf_path"))
            rec_row.setdefault("source_dir_name", row.get("source_dir_name"))
            all_extraction_records.append(rec_row)

    write_jsonl(str(aggregate_dir / "all_document_index.jsonl"), all_indexes)
    write_jsonl(str(aggregate_dir / "all_supply_relationships.jsonl"), all_relationships)
    write_jsonl(str(aggregate_dir / "all_consensus_records.jsonl"), all_consensus_records)
    write_jsonl(str(aggregate_dir / "all_extraction_records.jsonl"), all_extraction_records)
    write_jsonl(str(batch_dir / "batch_errors.jsonl"), batch_errors)

    success_rows = [row for row in manifest_rows if row.get("status") == "success"]
    skipped_rows = [row for row in manifest_rows if row.get("status") == "skipped_existing"]
    failed_rows = [row for row in manifest_rows if row.get("status") == "failed"]
    invalid_rows = [row for row in manifest_rows if row.get("status") == "invalid_input"]

    doc_summaries = []
    for row in manifest_rows:
        doc_summaries.append(
            {
                "doc_key": row.get("doc_key"),
                "doc_id": row.get("doc_id"),
                "status": row.get("status"),
                "chunk_count": row.get("chunk_count", 0),
                "filter_yes_count": row.get("filter_yes_count", 0),
                "extract_count": row.get("extract_count", 0),
                "consensus_count": row.get("consensus_count", 0),
                "relationship_count": row.get("relationship_count", 0),
                "extract_fallback_count": row.get("extract_fallback_count", 0),
                "consensus_fallback_count": row.get("consensus_fallback_count", 0),
                "elapsed_ms": row.get("elapsed_ms"),
                "error_count": row.get("error_count", 0),
            }
        )

    summary = {
        "batch_run_dir": str(batch_dir),
        "doc_count_total": len(manifest_rows),
        "doc_count_success": len(success_rows),
        "doc_count_skipped_existing": len(skipped_rows),
        "doc_count_failed": len(failed_rows),
        "doc_count_invalid_input": len(invalid_rows),
        "chunk_count_total": sum(int(row.get("chunk_count", 0) or 0) for row in manifest_rows),
        "filter_yes_count_total": sum(int(row.get("filter_yes_count", 0) or 0) for row in manifest_rows),
        "extract_count_total": sum(int(row.get("extract_count", 0) or 0) for row in manifest_rows),
        "consensus_count_total": sum(int(row.get("consensus_count", 0) or 0) for row in manifest_rows),
        "relationship_count_total": sum(int(row.get("relationship_count", 0) or 0) for row in manifest_rows),
        "extract_fallback_count_total": sum(int(row.get("extract_fallback_count", 0) or 0) for row in manifest_rows),
        "consensus_fallback_count_total": sum(int(row.get("consensus_fallback_count", 0) or 0) for row in manifest_rows),
        "token_usage_total": _merge_usage(usage_rows),
        "doc_summaries": doc_summaries,
        "outputs": {
            "all_document_index_jsonl": os.path.abspath(aggregate_dir / "all_document_index.jsonl"),
            "all_supply_relationships_jsonl": os.path.abspath(aggregate_dir / "all_supply_relationships.jsonl"),
            "all_consensus_records_jsonl": os.path.abspath(aggregate_dir / "all_consensus_records.jsonl"),
            "all_extraction_records_jsonl": os.path.abspath(aggregate_dir / "all_extraction_records.jsonl"),
            "batch_errors_jsonl": os.path.abspath(batch_dir / "batch_errors.jsonl"),
        },
    }
    write_json(str(batch_dir / "batch_summary.json"), summary)
    return summary
