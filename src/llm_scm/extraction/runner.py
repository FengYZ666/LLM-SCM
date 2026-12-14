from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List

from llm_scm.common.chunker import build_chunks
from llm_scm.common.config import PipelineConfig
from llm_scm.common.fullmd_ingest import load_fullmd_document
from llm_scm.common.io_utils import ensure_dir, write_json, write_jsonl
from llm_scm.common.llm_clients import create_json_chat_client, normalize_model_alias

from llm_scm.extraction.consensus_stage import run_consensus_stage
from llm_scm.extraction.discovery import DiscoveredDocument
from llm_scm.extraction.extract_stage import run_extract_stage
from llm_scm.extraction.filter_stage import run_filter_stage
from llm_scm.extraction.profile_stage import (
    format_document_profile_for_prompt,
    normalize_document_profile,
    run_document_profile_stage,
)


def _zero_usage() -> Dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _write_empty_required_files(doc_dir: str, filter_runs: int, extract_runs: int) -> None:
    write_jsonl(os.path.join(doc_dir, "chunks", "chunks.jsonl"), [])
    for i in range(1, filter_runs + 1):
        write_jsonl(os.path.join(doc_dir, "filter", f"filter_run_{i:02d}.jsonl"), [])
    write_jsonl(os.path.join(doc_dir, "filter", "filter_yes_union.jsonl"), [])
    for i in range(1, extract_runs + 1):
        write_jsonl(os.path.join(doc_dir, "extract", f"extract_run_{i:02d}.jsonl"), [])
    write_jsonl(os.path.join(doc_dir, "consensus", "chunk_consensus.jsonl"), [])
    write_json(
        os.path.join(doc_dir, "final", "final_extractions.json"),
        {"supply_relationships": [], "extraction_records": [], "consensus_records": []},
    )


def _required_output_paths(doc_dir: str) -> List[str]:
    return [
        os.path.join(doc_dir, "run_meta.json"),
        os.path.join(doc_dir, "final", "document_index.json"),
        os.path.join(doc_dir, "final", "final_extractions.json"),
    ]


def _load_existing_manifest_row(doc: DiscoveredDocument, doc_dir: str) -> Dict[str, Any]:
    index_path = os.path.join(doc_dir, "final", "document_index.json")
    run_meta_path = os.path.join(doc_dir, "run_meta.json")
    index_obj: Dict[str, Any] = {}
    run_meta_obj: Dict[str, Any] = {}
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            index_obj = json.load(f)
    if os.path.exists(run_meta_path):
        with open(run_meta_path, "r", encoding="utf-8") as f:
            run_meta_obj = json.load(f)

    return {
        **doc.to_dict(),
        "status": "skipped_existing",
        "out_dir": doc_dir,
        "elapsed_ms": run_meta_obj.get("elapsed_ms"),
        "chunk_count": index_obj.get("chunk_count", 0),
        "filter_yes_count": index_obj.get("filter_yes_count", 0),
        "extract_count": index_obj.get("extract_count", 0),
        "consensus_count": index_obj.get("consensus_count", 0),
        "relationship_count": index_obj.get("relationship_count", 0),
        "extract_fallback_count": index_obj.get("extract_fallback_count", 0),
        "consensus_fallback_count": index_obj.get("consensus_fallback_count", 0),
        "error_count": len(index_obj.get("errors", []) or []),
        "errors": index_obj.get("errors", []) or [],
        "llm": index_obj.get("llm"),
    }


def _norm_relation_key(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    for suffix in ["股份有限公司", "有限责任公司", "有限公司"]:
        text = text.replace(suffix, "")
    return re.sub(r"\s+", "", text)


def _build_naive_final_relationships(extract_run_results: List[List[Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[tuple[str, str, str], Dict[str, Any]] = {}
    for run_results in extract_run_results:
        for rec in run_results:
            rels = rec.parsed_json.get("supply_relationships", [])
            if not isinstance(rels, list):
                continue
            for rel in rels:
                if not isinstance(rel, dict):
                    continue
                rel_with_meta = dict(rel)
                rel_with_meta.setdefault("chunk_id", rec.chunk_id)
                rel_with_meta.setdefault("doc_id", rec.chunk.doc_id)
                key = (
                    _norm_relation_key(rel_with_meta.get("supplier")),
                    _norm_relation_key(rel_with_meta.get("buyer")),
                    _norm_relation_key(rel_with_meta.get("product")),
                )
                existing = grouped.get(key)
                if existing is None:
                    grouped[key] = rel_with_meta
                    continue
                if len(str(rel_with_meta.get("evidence") or "")) > len(str(existing.get("evidence") or "")):
                    grouped[key] = rel_with_meta
    return sorted(
        grouped.values(),
        key=lambda row: (
            str(row.get("supplier") or ""),
            str(row.get("buyer") or ""),
            str(row.get("product") or ""),
            str(row.get("chunk_id") or ""),
        ),
    )


def run_document_pipeline(
    doc: DiscoveredDocument,
    batch_run_id: str,
    batch_run_dir: str,
    args: Any,
) -> Dict[str, Any]:
    doc_dir = os.path.join(batch_run_dir, "docs", doc.doc_key)
    required_outputs = _required_output_paths(doc_dir)
    if args.resume and all(os.path.exists(path) for path in required_outputs):
        return _load_existing_manifest_row(doc=doc, doc_dir=doc_dir)

    started_at = time.time()
    pipeline_errors: List[str] = []
    zero_usage = _zero_usage()
    filter_usage = dict(zero_usage)
    extract_usage = dict(zero_usage)
    consensus_usage = dict(zero_usage)
    profile_usage = dict(zero_usage)
    filter_per_run_usage: List[Dict[str, int]] = []
    extract_per_run_usage: List[Dict[str, int]] = []
    chunk_count = 0
    filter_yes_count = 0
    extract_count = 0
    consensus_count = 0
    relationship_count = 0
    extract_fallback_count = 0
    consensus_fallback_count = 0
    document_profile = normalize_document_profile({})
    document_profile_raw = ""
    document_profile_parsed_ok = False

    try:
        for subdir in ["ingest", "chunks", "filter", "extract", "consensus", "final"]:
            ensure_dir(os.path.join(doc_dir, subdir))

        prompt_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "prompts"))
        cfg = PipelineConfig(
            chunk_target_chars=args.chunk_target_chars,
            chunk_overlap_chars=args.chunk_overlap_chars,
            filter_runs=args.filter_runs,
            extract_runs=args.extract_runs,
        )
        model_alias = normalize_model_alias(args.model)
        fallback_model_alias = normalize_model_alias(args.fallback_model)
        if fallback_model_alias == model_alias:
            fallback_model_alias = None

        print(f"[doc start] {doc.doc_key}")
        print(f"  pdf={doc.pdf_path}")
        print(f"  mineru_dir={doc.mineru_dir}")

        document_record, full_text = load_fullmd_document(pdf_path=doc.pdf_path, mineru_dir=doc.mineru_dir)

        write_json(os.path.join(doc_dir, "ingest", "document.json"), document_record.to_dict())
        with open(os.path.join(doc_dir, "ingest", "full_text.md"), "w", encoding="utf-8") as f:
            f.write(full_text)

        llm_client = None
        fallback_llm_client = None
        try:
            llm_client = create_json_chat_client(model_alias=model_alias, model_name=args.model_name)
        except Exception as e:  # noqa: BLE001
            pipeline_errors.append(f"llm_client_init_failed: {e}")
        if llm_client is not None and fallback_model_alias is not None:
            try:
                fallback_llm_client = create_json_chat_client(model_alias=fallback_model_alias, model_name=None)
            except Exception as e:  # noqa: BLE001
                pipeline_errors.append(f"fallback_llm_client_init_failed: {e}")

        if llm_client is not None and not getattr(args, "disable_document_profile", False):
            (
                document_profile,
                document_profile_raw,
                document_profile_parsed_ok,
                profile_usage,
                profile_errors,
            ) = run_document_profile_stage(
                full_text=full_text,
                prompt_path=os.path.join(prompt_dir, "document_profile_extract.txt"),
                client=llm_client,
                temperature=0.0,
                max_tokens=cfg.max_tokens,
                retry_once=cfg.llm_retry_once,
                max_retries=cfg.llm_max_retries,
            )
            pipeline_errors.extend(profile_errors)
        elif getattr(args, "disable_document_profile", False):
            pipeline_errors.append("document_profile_disabled_for_experiment")
        write_json(
            os.path.join(doc_dir, "ingest", "document_profile.json"),
            {
                "parsed_ok": document_profile_parsed_ok,
                "profile": document_profile,
                "raw_response": document_profile_raw,
                "token_usage": profile_usage,
            },
        )
        document_profile_text = format_document_profile_for_prompt(document_profile)

        chunks = build_chunks(
            text=full_text,
            doc_id=document_record.doc_id,
            target_chars=cfg.chunk_target_chars,
            overlap_chars=cfg.chunk_overlap_chars,
        )
        chunk_count = len(chunks)
        write_jsonl(os.path.join(doc_dir, "chunks", "chunks.jsonl"), [c.to_dict() for c in chunks])

        if not chunks:
            _write_empty_required_files(doc_dir, cfg.filter_runs, cfg.extract_runs)
            pipeline_errors.append("empty_document_after_ingest")
            llm_client = None
            fallback_llm_client = None

        filter_run_results: List[List[Any]] = []
        yes_union_chunks = []
        if chunks and llm_client is not None:
            filter_run_results, yes_union_chunks, filter_errors, filter_usage, filter_per_run_usage = run_filter_stage(
                chunks=chunks,
                prompt_path=os.path.join(prompt_dir, "filter_supply_yesno.txt"),
                runs=cfg.filter_runs,
                client=llm_client,
                document_profile_text=document_profile_text,
                temperature=cfg.filter_temperature,
                max_tokens=cfg.max_tokens,
                min_split_chars=cfg.min_split_chars,
                retry_once=cfg.llm_retry_once,
                max_retries=cfg.llm_max_retries,
                backoff_base_seconds=cfg.llm_backoff_base_seconds,
                backoff_max_seconds=cfg.llm_backoff_max_seconds,
                concurrency=args.concurrency,
                verbose=args.verbose,
            )
            pipeline_errors.extend(filter_errors)
            filter_yes_count = len(yes_union_chunks)
            for run_no, recs in enumerate(filter_run_results, start=1):
                write_jsonl(os.path.join(doc_dir, "filter", f"filter_run_{run_no:02d}.jsonl"), [r.to_dict() for r in recs])

            source_runs_map: Dict[str, List[int]] = {}
            for run_no, recs in enumerate(filter_run_results, start=1):
                for rec in recs:
                    if rec.decision == "yes":
                        source_runs_map.setdefault(rec.chunk_id, [])
                        if run_no not in source_runs_map[rec.chunk_id]:
                            source_runs_map[rec.chunk_id].append(run_no)

            write_jsonl(
                os.path.join(doc_dir, "filter", "filter_yes_union.jsonl"),
                [
                    {
                        "chunk_id": c.chunk_id,
                        "source_runs": sorted(source_runs_map.get(c.chunk_id, [])),
                        "chunk": c.to_dict(),
                    }
                    for c in yes_union_chunks
                ],
            )
        else:
            for i in range(1, cfg.filter_runs + 1):
                write_jsonl(os.path.join(doc_dir, "filter", f"filter_run_{i:02d}.jsonl"), [])
            write_jsonl(os.path.join(doc_dir, "filter", "filter_yes_union.jsonl"), [])

        extract_run_results: List[List[Any]] = []
        if yes_union_chunks and llm_client is not None:
            extract_run_results, extract_errors, extract_usage, extract_per_run_usage = run_extract_stage(
                chunks=yes_union_chunks,
                text_prompt_path=os.path.join(prompt_dir, "extract_supply_text.txt"),
                runs=cfg.extract_runs,
                client=llm_client,
                fallback_client=fallback_llm_client,
                requested_model_alias=model_alias,
                document_profile_text=document_profile_text,
                temperature=cfg.extract_temperature,
                max_tokens=cfg.max_tokens,
                min_split_chars=cfg.min_split_chars,
                retry_once=cfg.llm_retry_once,
                max_retries=cfg.llm_max_retries,
                backoff_base_seconds=cfg.llm_backoff_base_seconds,
                backoff_max_seconds=cfg.llm_backoff_max_seconds,
                concurrency=args.concurrency,
                verbose=args.verbose,
            )
            pipeline_errors.extend(extract_errors)
            for run_no, recs in enumerate(extract_run_results, start=1):
                write_jsonl(os.path.join(doc_dir, "extract", f"extract_run_{run_no:02d}.jsonl"), [r.to_dict() for r in recs])
        else:
            for i in range(1, cfg.extract_runs + 1):
                write_jsonl(os.path.join(doc_dir, "extract", f"extract_run_{i:02d}.jsonl"), [])

        extraction_records = []
        for run_results in extract_run_results:
            for rec in run_results:
                extraction_records.append(rec.to_dict())
        extract_count = len(extraction_records)
        extract_fallback_count = sum(1 for rec in extraction_records if rec.get("fallback_used"))

        consensus_records = []
        supply_relationships = []
        if extract_run_results and llm_client is not None and not getattr(args, "disable_consensus", False):
            consensus_results, consensus_errors, consensus_usage = run_consensus_stage(
                extract_run_results=extract_run_results,
                prompt_path=os.path.join(prompt_dir, "consensus_chunk_extract.txt"),
                client=llm_client,
                fallback_client=fallback_llm_client,
                requested_model_alias=model_alias,
                document_profile_text=document_profile_text,
                temperature=cfg.consensus_temperature,
                max_tokens=cfg.max_tokens,
                retry_once=cfg.llm_retry_once,
                max_retries=cfg.llm_max_retries,
                backoff_base_seconds=cfg.llm_backoff_base_seconds,
                backoff_max_seconds=cfg.llm_backoff_max_seconds,
                concurrency=args.concurrency,
                verbose=args.verbose,
            )
            pipeline_errors.extend(consensus_errors)
            write_jsonl(os.path.join(doc_dir, "consensus", "chunk_consensus.jsonl"), [r.to_dict() for r in consensus_results])
            for rec in consensus_results:
                consensus_records.append(rec.to_dict())
                rels = rec.parsed_json.get("supply_relationships", [])
                if isinstance(rels, list):
                    for rel in rels:
                        if isinstance(rel, dict):
                            rel_with_meta = dict(rel)
                            rel_with_meta.setdefault("chunk_id", rec.chunk_id)
                            rel_with_meta.setdefault("doc_id", rec.chunk.doc_id)
                            supply_relationships.append(rel_with_meta)
        elif extract_run_results and getattr(args, "disable_consensus", False):
            pipeline_errors.append("consensus_disabled_for_experiment")
            write_jsonl(os.path.join(doc_dir, "consensus", "chunk_consensus.jsonl"), [])
            supply_relationships = _build_naive_final_relationships(extract_run_results)
        else:
            write_jsonl(os.path.join(doc_dir, "consensus", "chunk_consensus.jsonl"), [])

        consensus_count = len(consensus_records)
        relationship_count = len(supply_relationships)
        consensus_fallback_count = sum(1 for rec in consensus_records if rec.get("fallback_used"))

        final_payload = {
            "supply_relationships": supply_relationships,
            "extraction_records": extraction_records,
            "consensus_records": consensus_records,
        }
        write_json(os.path.join(doc_dir, "final", "final_extractions.json"), final_payload)

        total_usage = {
            "prompt_tokens": profile_usage["prompt_tokens"] + filter_usage["prompt_tokens"] + extract_usage["prompt_tokens"] + consensus_usage["prompt_tokens"],
            "completion_tokens": profile_usage["completion_tokens"] + filter_usage["completion_tokens"] + extract_usage["completion_tokens"] + consensus_usage["completion_tokens"],
            "total_tokens": profile_usage["total_tokens"] + filter_usage["total_tokens"] + extract_usage["total_tokens"] + consensus_usage["total_tokens"],
        }

        elapsed_ms = int((time.time() - started_at) * 1000)
        llm_info = {
            "model_alias": model_alias,
            "model_provider": getattr(llm_client, "provider", None) if llm_client is not None else None,
            "model_name": getattr(llm_client, "model", None) if llm_client is not None else args.model_name,
            "fallback_model_alias": fallback_model_alias,
            "fallback_model_provider": getattr(fallback_llm_client, "provider", None) if fallback_llm_client is not None else None,
            "fallback_model_name": getattr(fallback_llm_client, "model", None) if fallback_llm_client is not None else None,
        }
        run_meta = {
            "run_id": doc.doc_key,
            "batch_run_id": batch_run_id,
            "doc_key": doc.doc_key,
            "pdf_path": doc.pdf_path,
            "mineru_dir": doc.mineru_dir,
            "full_md_path": document_record.full_md_path,
            "out_dir": doc_dir,
            "elapsed_ms": elapsed_ms,
            "config": vars(args),
            "chunk_target_chars": cfg.chunk_target_chars,
            "chunk_overlap_chars": cfg.chunk_overlap_chars,
            "chunk_count": chunk_count,
            "document_profile_parsed_ok": document_profile_parsed_ok,
            "filter_yes_count": filter_yes_count,
            "extract_count": extract_count,
            "consensus_count": consensus_count,
            "relationship_count": relationship_count,
            "extract_fallback_count": extract_fallback_count,
            "consensus_fallback_count": consensus_fallback_count,
            "document_profile": document_profile,
            "llm": llm_info,
            "token_usage": {
                "document_profile_total": profile_usage,
                "filter_total": filter_usage,
                "extract_total": extract_usage,
                "consensus_total": consensus_usage,
                "filter_per_run": filter_per_run_usage,
                "extract_per_run": extract_per_run_usage,
                "total": total_usage,
            },
            "errors": pipeline_errors,
        }
        write_json(os.path.join(doc_dir, "run_meta.json"), run_meta)

        index = {
            "run_id": doc.doc_key,
            "batch_run_id": batch_run_id,
            "doc_key": doc.doc_key,
            "pdf_path": doc.pdf_path,
            "mineru_dir": doc.mineru_dir,
            "full_md_path": document_record.full_md_path,
            "chunk_count": chunk_count,
            "document_profile_parsed_ok": document_profile_parsed_ok,
            "document_profile": document_profile,
            "filter_yes_count": filter_yes_count,
            "extract_count": extract_count,
            "consensus_count": consensus_count,
            "relationship_count": relationship_count,
            "extract_fallback_count": extract_fallback_count,
            "consensus_fallback_count": consensus_fallback_count,
            "llm": llm_info,
            "elapsed_ms": elapsed_ms,
            "token_usage": total_usage,
            "token_usage_detail": run_meta["token_usage"],
            "errors": pipeline_errors,
            "outputs": {
                "document_json": os.path.abspath(os.path.join(doc_dir, "ingest", "document.json")),
                "document_profile_json": os.path.abspath(os.path.join(doc_dir, "ingest", "document_profile.json")),
                "full_text_md": os.path.abspath(os.path.join(doc_dir, "ingest", "full_text.md")),
                "chunks_jsonl": os.path.abspath(os.path.join(doc_dir, "chunks", "chunks.jsonl")),
                "filter_yes_union_jsonl": os.path.abspath(os.path.join(doc_dir, "filter", "filter_yes_union.jsonl")),
                "extract_run_jsonl_list": [
                    os.path.abspath(os.path.join(doc_dir, "extract", f"extract_run_{i:02d}.jsonl"))
                    for i in range(1, cfg.extract_runs + 1)
                ],
                "chunk_consensus_jsonl": os.path.abspath(os.path.join(doc_dir, "consensus", "chunk_consensus.jsonl")),
                "final_extractions_json": os.path.abspath(os.path.join(doc_dir, "final", "final_extractions.json")),
                "run_meta_json": os.path.abspath(os.path.join(doc_dir, "run_meta.json")),
            },
        }
        write_json(os.path.join(doc_dir, "final", "document_index.json"), index)

        print(f"[doc done] {doc.doc_key} relationships={relationship_count} errors={len(pipeline_errors)}")
        return {
            **doc.to_dict(),
            "status": "success",
            "out_dir": doc_dir,
            "elapsed_ms": elapsed_ms,
            "chunk_count": chunk_count,
            "filter_yes_count": filter_yes_count,
            "extract_count": extract_count,
            "consensus_count": consensus_count,
            "relationship_count": relationship_count,
            "extract_fallback_count": extract_fallback_count,
            "consensus_fallback_count": consensus_fallback_count,
            "error_count": len(pipeline_errors),
            "errors": pipeline_errors,
            "llm": llm_info,
        }
    except Exception as e:  # noqa: BLE001
        elapsed_ms = int((time.time() - started_at) * 1000)
        pipeline_errors.append(f"document_pipeline_failed: {e}")
        try:
            ensure_dir(doc_dir)
            failure_meta = {
                "run_id": doc.doc_key,
                "batch_run_id": batch_run_id,
                "doc_key": doc.doc_key,
                "pdf_path": doc.pdf_path,
                "mineru_dir": doc.mineru_dir,
                "out_dir": doc_dir,
                "elapsed_ms": elapsed_ms,
                "config": vars(args),
                "chunk_count": chunk_count,
                "filter_yes_count": filter_yes_count,
                "extract_count": extract_count,
                "consensus_count": consensus_count,
                "relationship_count": relationship_count,
                "document_profile_parsed_ok": document_profile_parsed_ok,
                "document_profile": document_profile,
                "llm": {
                    "model_alias": args.model,
                    "model_provider": None,
                    "model_name": args.model_name,
                    "fallback_model_alias": args.fallback_model,
                    "fallback_model_provider": None,
                    "fallback_model_name": None,
                },
                "token_usage": {
                    "document_profile_total": profile_usage,
                    "filter_total": filter_usage,
                    "extract_total": extract_usage,
                    "consensus_total": consensus_usage,
                    "filter_per_run": filter_per_run_usage,
                    "extract_per_run": extract_per_run_usage,
                    "total": _zero_usage(),
                },
                "errors": pipeline_errors,
            }
            write_json(os.path.join(doc_dir, "run_meta.json"), failure_meta)
        except Exception:
            pass

        print(f"[doc failed] {doc.doc_key} error={e}")
        return {
            **doc.to_dict(),
            "status": "failed",
            "out_dir": doc_dir,
            "elapsed_ms": elapsed_ms,
            "chunk_count": chunk_count,
            "filter_yes_count": filter_yes_count,
            "extract_count": extract_count,
            "consensus_count": consensus_count,
            "relationship_count": relationship_count,
            "extract_fallback_count": extract_fallback_count,
            "consensus_fallback_count": consensus_fallback_count,
            "document_profile_parsed_ok": document_profile_parsed_ok,
            "error_count": len(pipeline_errors),
            "errors": pipeline_errors,
            "llm": {
                "model_alias": args.model,
                "model_provider": None,
                "model_name": args.model_name,
                "fallback_model_alias": args.fallback_model,
                "fallback_model_provider": None,
                "fallback_model_name": None,
            },
        }
