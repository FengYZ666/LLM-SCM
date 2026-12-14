from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from llm_scm.common.run_config import load_config_section, preparse_config
from llm_scm.resolution.build_mentions import build_document_rows, build_unique_mentions
from llm_scm.resolution.company_fusion import fuse_company_entities
from llm_scm.resolution.company_normalizer import resolve_company_mentions
from llm_scm.resolution.io_utils import ensure_dir, load_json, write_json, write_jsonl_sorted
from llm_scm.resolution.llm_resolver import LLMResolver
from llm_scm.resolution.load_v7_batch import load_pipeline_batch
from llm_scm.resolution.product_normalizer import resolve_product_mentions
from llm_scm.resolution.time_normalizer import (
    build_document_time_contexts,
    normalize_relationship_times,
)


TOTAL_STAGES = 9
MATERIAL_COMPANY_STATUSES = {"matched_entity", "matched_group_only", "candidate_new_entity"}
MATERIAL_PRODUCT_STATUSES = {"matched_level2", "matched_level1", "lithium_other"}
DATA_DIR = Path(__file__).resolve().parent / "data"


def _stage_log(stage_no: int, title: str, detail: str | None = None) -> None:
    pct = stage_no * 100.0 / TOTAL_STAGES
    suffix = f" | {detail}" if detail else ""
    print(f"[stage {stage_no}/{TOTAL_STAGES} {pct:.1f}%] {title}{suffix}", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    config_args = preparse_config(argv)
    config_defaults = load_config_section(config_args.config, "resolution")
    parser = argparse.ArgumentParser(description="Postprocess v6 codex: normalize pipeline batch output and add time fields")
    parser.add_argument("--config", default=config_args.config, help="Path to .toml or .json run config")
    parser.add_argument("--input-batch", default="output/pipeline_v8/chain_01", help="Path to pipeline_v7 or pipeline_v8 batch output dir")
    parser.add_argument("--out-root", default="output/postprocess/postprocess_v6_codex", help="Output root")
    parser.add_argument("--run-id", default=None, help="Optional fixed output run id")
    parser.add_argument("--company-registry", default=str(DATA_DIR / "company_registry_expanded.json"))
    parser.add_argument("--company-aliases", default=str(DATA_DIR / "company_aliases_expanded.json"))
    parser.add_argument("--company-relations", default=str(DATA_DIR / "company_relations_expanded.json"))
    parser.add_argument("--company-constraints", default=str(DATA_DIR / "company_constraints.json"))
    parser.add_argument("--company-packages", default=str(DATA_DIR / "company_packages.json"))
    parser.add_argument("--product-taxonomy", default=str(DATA_DIR / "product_taxonomy.json"))
    parser.add_argument("--product-aliases", default=str(DATA_DIR / "product_aliases.json"))
    parser.add_argument("--enable-llm", dest="enable_llm", action="store_true", help="Enable LLM for unresolved mentions and provisional fusion")
    parser.add_argument("--no-enable-llm", dest="enable_llm", action="store_false", help="Disable LLM and only use deterministic resolution")
    parser.add_argument("--model", default="google/gemini-3-flash-preview", help="Primary LLM alias")
    parser.add_argument("--fallback-model", nargs="*", default=["thu_deepseek", "kimi2.5"], help="Fallback LLM aliases")
    parser.add_argument("--llm-concurrency", type=int, default=100, help="Single-mention LLM concurrency")
    parser.add_argument("--company-fusion-batch-size", type=int, default=100, help="Batch size for provisional company fusion")
    parser.add_argument("--company-fusion-max-rounds", type=int, default=3, help="Max iterative rounds for provisional company fusion")
    parser.set_defaults(**config_defaults)
    return parser.parse_args(argv)


def _prepare_output_dirs(run_dir: str) -> Dict[str, str]:
    subdirs = {
        "meta": os.path.join(run_dir, "meta"),
        "canonical": os.path.join(run_dir, "canonical"),
        "resolved": os.path.join(run_dir, "resolved"),
        "review": os.path.join(run_dir, "review"),
        "evidence": os.path.join(run_dir, "evidence"),
    }
    ensure_dir(run_dir)
    for path in subdirs.values():
        ensure_dir(path)
    return subdirs


def _unwrap_companies(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        return list(payload.get("companies") or [])
    raise ValueError("invalid company registry payload")


def _unwrap_company_aliases(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        return list(payload.get("aliases") or [])
    raise ValueError("invalid company aliases payload")


def _unwrap_company_relations(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        return list(payload.get("relations") or [])
    raise ValueError("invalid company relations payload")


def _unwrap_product_taxonomy(taxonomy_payload: Any, alias_payload: Any) -> List[Dict[str, Any]]:
    if isinstance(taxonomy_payload, dict):
        nodes = list(taxonomy_payload.get("nodes") or [])
    elif isinstance(taxonomy_payload, list):
        nodes = list(taxonomy_payload)
    else:
        raise ValueError("invalid product taxonomy payload")

    alias_map: Dict[str, List[str]] = {}
    if isinstance(alias_payload, dict):
        for product_id, row in (alias_payload.get("aliases_by_product_id") or {}).items():
            alias_map[str(product_id)] = list(row.get("aliases") or [])

    merged = []
    for row in nodes:
        product_id = str(row["product_id"])
        merged.append(
            {
                **row,
                "aliases": sorted(set([str(row.get("canonical_name") or "")] + alias_map.get(product_id, []))),
            }
        )
    return merged


def _index_company_resolutions(rows: List[Dict[str, Any]], role: str) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("role") != role:
            continue
        out[str(row["raw_value"])].append(row)
    return out


def _index_product_resolutions(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[str(row["raw_value"])].append(row)
    return out


def _expand_relation_rows(
    relationships: List[Dict[str, Any]],
    supplier_map: Dict[str, List[Dict[str, Any]]],
    buyer_map: Dict[str, List[Dict[str, Any]]],
    product_map: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    total = len(relationships)
    report_every = max(1, total // 20) if total else 1
    next_report = 1
    for idx, rel in enumerate(relationships, start=1):
        suppliers = supplier_map.get(str(rel.get("supplier")), []) or [None]
        buyers = buyer_map.get(str(rel.get("buyer")), []) or [None]
        products = product_map.get(str(rel.get("product")), []) or [None]
        for supplier_row in suppliers:
            for buyer_row in buyers:
                for product_row in products:
                    rows.append(
                        {
                            **rel,
                            "supplier_entity_id": supplier_row.get("resolved_entity_id") if supplier_row else None,
                            "supplier_entity_name": supplier_row.get("resolved_entity_name") if supplier_row else None,
                            "supplier_analysis_node_id": supplier_row.get("resolved_analysis_node_id") if supplier_row else None,
                            "supplier_analysis_node_name": supplier_row.get("resolved_analysis_node_name") if supplier_row else None,
                            "supplier_resolution_status": supplier_row.get("resolution_status") if supplier_row else "null",
                            "buyer_entity_id": buyer_row.get("resolved_entity_id") if buyer_row else None,
                            "buyer_entity_name": buyer_row.get("resolved_entity_name") if buyer_row else None,
                            "buyer_analysis_node_id": buyer_row.get("resolved_analysis_node_id") if buyer_row else None,
                            "buyer_analysis_node_name": buyer_row.get("resolved_analysis_node_name") if buyer_row else None,
                            "buyer_resolution_status": buyer_row.get("resolution_status") if buyer_row else "null",
                            "product_leaf_id": product_row.get("resolved_product_leaf_id") if product_row else None,
                            "product_level1_id": product_row.get("resolved_level1_id") if product_row else None,
                            "product_level1": product_row.get("resolved_level1") if product_row else None,
                            "product_level2": product_row.get("resolved_level2") if product_row else None,
                            "product_scope": product_row.get("scope") if product_row else None,
                            "product_resolution_status": product_row.get("resolution_status") if product_row else "null",
                        }
                    )
        if idx == total or idx >= next_report:
            pct = idx * 100.0 / total if total else 100.0
            print(f"[expand] {idx}/{total} ({pct:.1f}%) relationships -> {len(rows)} normalized rows", flush=True)
            next_report = idx + report_every
    return rows


def _filter_relationship_rows(
    rows: List[Dict[str, Any]],
    allowed_company_statuses: set[str],
    allowed_product_statuses: set[str],
) -> List[Dict[str, Any]]:
    filtered: List[Dict[str, Any]] = []
    for row in rows:
        supplier_status = str(row.get("supplier_resolution_status") or "unknown")
        buyer_status = str(row.get("buyer_resolution_status") or "unknown")
        product_status = str(row.get("product_resolution_status") or "unknown")
        if supplier_status not in allowed_company_statuses or buyer_status not in allowed_company_statuses:
            continue
        if product_status not in allowed_product_statuses:
            continue
        filtered.append(row)
    return filtered


def main() -> int:
    args = parse_args()
    started_at = time.time()

    _stage_log(1, "load batch", os.path.abspath(args.input_batch))
    source = load_pipeline_batch(os.path.abspath(args.input_batch))
    out_root = os.path.abspath(args.out_root)
    ensure_dir(out_root)
    run_id = args.run_id or source.source_batch_id
    run_dir = os.path.join(out_root, run_id)
    subdirs = _prepare_output_dirs(run_dir)
    _stage_log(1, "batch loaded", f"documents={len(source.documents)} relationships={len(source.relationships)}")

    _stage_log(2, "load master data")
    company_registry_payload = load_json(os.path.abspath(args.company_registry))
    company_aliases_payload = load_json(os.path.abspath(args.company_aliases))
    company_relations_payload = load_json(os.path.abspath(args.company_relations))
    company_constraints_payload = load_json(os.path.abspath(args.company_constraints))
    company_packages_payload = load_json(os.path.abspath(args.company_packages))
    product_taxonomy_payload = load_json(os.path.abspath(args.product_taxonomy))
    product_aliases_payload = load_json(os.path.abspath(args.product_aliases))

    company_registry = _unwrap_companies(company_registry_payload)
    company_aliases = _unwrap_company_aliases(company_aliases_payload)
    company_relations = _unwrap_company_relations(company_relations_payload)
    product_taxonomy = _unwrap_product_taxonomy(product_taxonomy_payload, product_aliases_payload)

    llm_resolver = LLMResolver(
        primary_alias=args.model,
        fallback_aliases=list(args.fallback_model),
        enabled=bool(args.enable_llm),
        concurrency=args.llm_concurrency,
    )
    _stage_log(
        2,
        "master data ready",
        f"companies={len(company_registry)} aliases={len(company_aliases)} products={len(product_taxonomy)} llm={'on' if llm_resolver.enabled else 'off'}",
    )

    _stage_log(3, "build mentions")
    document_rows = build_document_rows(source)
    doc_time_contexts = build_document_time_contexts(source.documents)
    document_rows = [
        {
            **row,
            "prospectus_year": doc_time_contexts.get(str(row.get("doc_key")), {}).get("prospectus_year"),
            "report_period_start_year": doc_time_contexts.get(str(row.get("doc_key")), {}).get("report_period_start_year"),
            "report_period_end_year": doc_time_contexts.get(str(row.get("doc_key")), {}).get("report_period_end_year"),
        }
        for row in document_rows
    ]
    company_mentions, product_mentions, _doc_map = build_unique_mentions(source)
    _stage_log(3, "mentions built", f"company_mentions={len(company_mentions)} product_mentions={len(product_mentions)}")

    _stage_log(4, "normalize companies", f"items={len(company_mentions)}")
    company_resolutions, company_review_rows, provisional_entities, mention_memory_rows = resolve_company_mentions(
        company_mentions=company_mentions,
        company_registry=company_registry,
        company_aliases=company_aliases,
        llm_resolver=llm_resolver if llm_resolver.enabled else None,
        company_constraints=company_constraints_payload,
        company_packages=list(company_packages_payload.get("packages") or []) if isinstance(company_packages_payload, dict) else list(company_packages_payload or []),
    )
    _stage_log(
        4,
        "company mentions done",
        f"resolved={len(company_resolutions)} provisional={len(provisional_entities)} review={len(company_review_rows)}",
    )

    _stage_log(5, "fuse provisional companies", f"batch_size={args.company_fusion_batch_size} max_rounds={args.company_fusion_max_rounds}")
    company_resolutions, effective_company_registry, effective_company_aliases, effective_company_relations, fusion_rounds, fusion_events = fuse_company_entities(
        company_registry=company_registry,
        company_aliases=company_aliases,
        company_relations=company_relations,
        company_resolutions=company_resolutions,
        provisional_entities=provisional_entities,
        llm_resolver=llm_resolver if llm_resolver.enabled else None,
        batch_size=args.company_fusion_batch_size,
        max_rounds=args.company_fusion_max_rounds,
    )
    _stage_log(
        5,
        "company fusion done",
        f"effective_companies={len(effective_company_registry)} fusion_events={len(fusion_events)}",
    )

    _stage_log(6, "normalize products", f"items={len(product_mentions)}")
    product_resolutions, product_review_rows = resolve_product_mentions(
        product_mentions=product_mentions,
        taxonomy_rows=product_taxonomy,
        llm_resolver=llm_resolver if llm_resolver.enabled else None,
    )
    _stage_log(6, "products done", f"resolved={len(product_resolutions)} review={len(product_review_rows)}")

    supplier_map = _index_company_resolutions(company_resolutions, role="supplier")
    buyer_map = _index_company_resolutions(company_resolutions, role="buyer")
    product_map = _index_product_resolutions(product_resolutions)
    _stage_log(7, "expand relationships", f"items={len(source.relationships)}")
    normalized_relationships = _expand_relation_rows(source.relationships, supplier_map, buyer_map, product_map)
    _stage_log(8, "normalize times", f"items={len(normalized_relationships)}")
    normalized_relationships, time_resolution_rows, time_review_rows = normalize_relationship_times(
        normalized_relationships,
        doc_time_contexts=doc_time_contexts,
        llm_resolver=llm_resolver if llm_resolver.enabled else None,
    )
    material_relationships = _filter_relationship_rows(
        normalized_relationships,
        allowed_company_statuses=MATERIAL_COMPANY_STATUSES,
        allowed_product_statuses=MATERIAL_PRODUCT_STATUSES,
    )
    _stage_log(
        8,
        "relationships done",
        f"all={len(normalized_relationships)} material={len(material_relationships)}",
    )

    _stage_log(9, "write outputs", run_dir)
    write_jsonl_sorted(Path(subdirs["evidence"]) / "documents.jsonl", document_rows, "document_id")
    write_jsonl_sorted(Path(subdirs["evidence"]) / "company_mentions.jsonl", company_mentions, "mention_id")
    write_jsonl_sorted(Path(subdirs["evidence"]) / "product_mentions.jsonl", product_mentions, "mention_id")

    write_json(Path(subdirs["canonical"]) / "company_registry_effective.json", {"companies": effective_company_registry})
    write_json(Path(subdirs["canonical"]) / "company_aliases_effective.json", {"aliases": effective_company_aliases})
    write_json(Path(subdirs["canonical"]) / "company_relations_effective.json", {"relations": effective_company_relations})
    write_json(
        Path(subdirs["canonical"]) / "company_constraints_effective.json",
        {
            "source_constraints": os.path.abspath(args.company_constraints),
            "constraints": company_constraints_payload,
        },
    )
    write_json(
        Path(subdirs["canonical"]) / "company_packages_effective.json",
        {
            "source_packages": os.path.abspath(args.company_packages),
            "packages": list(company_packages_payload.get("packages") or []) if isinstance(company_packages_payload, dict) else list(company_packages_payload or []),
        },
    )
    write_json(
        Path(subdirs["canonical"]) / "product_taxonomy_effective.json",
        {
            "source_taxonomy": os.path.abspath(args.product_taxonomy),
            "source_aliases": os.path.abspath(args.product_aliases),
            "nodes": product_taxonomy,
        },
    )

    write_jsonl_sorted(Path(subdirs["resolved"]) / "company_mention_resolution.jsonl", company_resolutions, "resolution_id")
    write_jsonl_sorted(Path(subdirs["resolved"]) / "company_mention_memory.jsonl", mention_memory_rows, "memory_id")
    write_jsonl_sorted(Path(subdirs["resolved"]) / "product_mention_resolution.jsonl", product_resolutions, "resolution_id")
    write_jsonl_sorted(Path(subdirs["resolved"]) / "time_resolution.jsonl", time_resolution_rows, "resolution_id")
    write_jsonl_sorted(Path(subdirs["resolved"]) / "normalized_relationships.jsonl", normalized_relationships, "doc_key")
    write_jsonl_sorted(Path(subdirs["resolved"]) / "normalized_relationships_material.jsonl", material_relationships, "doc_key")
    write_jsonl_sorted(Path(subdirs["resolved"]) / "company_fusion_events.jsonl", fusion_events, "event_id")

    write_jsonl_sorted(Path(subdirs["review"]) / "company_review.jsonl", company_review_rows, "raw_value")
    write_jsonl_sorted(Path(subdirs["review"]) / "product_review.jsonl", product_review_rows, "raw_value")
    write_jsonl_sorted(Path(subdirs["review"]) / "time_review.jsonl", time_review_rows, "time_raw")
    write_json(Path(subdirs["meta"]) / "company_fusion_rounds.json", {"rounds": fusion_rounds})

    summary = {
        "source_batch_id": source.source_batch_id,
        "source_batch_dir": source.batch_dir,
        "output_dir": run_dir,
        "llm_enabled": bool(args.enable_llm and llm_resolver.enabled),
        "llm_model_alias": llm_resolver.available_model_alias(),
        "document_count": len(document_rows),
        "relationship_count": len(source.relationships),
        "company_mention_count": len(company_mentions),
        "product_mention_count": len(product_mentions),
        "company_matched_entity_count": sum(1 for row in company_resolutions if row.get("resolution_status") == "matched_entity"),
        "company_group_only_count": sum(1 for row in company_resolutions if row.get("resolution_status") == "matched_group_only"),
        "company_candidate_new_count": sum(1 for row in company_resolutions if row.get("resolution_status") == "candidate_new_entity"),
        "product_level2_count": sum(1 for row in product_resolutions if row.get("resolution_status") == "matched_level2"),
        "product_level1_count": sum(1 for row in product_resolutions if row.get("resolution_status") == "matched_level1"),
        "product_lithium_other_count": sum(1 for row in product_resolutions if row.get("resolution_status") == "lithium_other"),
        "product_out_of_scope_count": sum(1 for row in product_resolutions if row.get("resolution_status") == "out_of_scope"),
        "time_explicit_count": sum(1 for row in normalized_relationships if row.get("time_status") == "explicit"),
        "time_inferred_count": sum(1 for row in normalized_relationships if row.get("time_status") == "inferred"),
        "time_unknown_count": sum(1 for row in normalized_relationships if row.get("time_status") == "unknown"),
        "time_missing_count": sum(1 for row in normalized_relationships if row.get("time_status") == "missing"),
        "normalized_relationship_count": len(normalized_relationships),
        "normalized_relationship_material_count": len(material_relationships),
        "elapsed_ms": int((time.time() - started_at) * 1000),
    }
    run_meta = {
        "run_id": run_id,
        "input_batch": os.path.abspath(args.input_batch),
        "out_root": out_root,
        "output_dir": run_dir,
        "config": vars(args),
        "summary": summary,
    }
    write_json(Path(subdirs["meta"]) / "summary.json", summary)
    write_json(Path(subdirs["meta"]) / "run_meta.json", run_meta)

    _stage_log(9, "outputs written", f"elapsed_ms={summary['elapsed_ms']}")
    print("[done]", flush=True)
    print(f"output={run_dir}")
    print(f"company_mentions={summary['company_mention_count']} product_mentions={summary['product_mention_count']}")
    print(
        f"normalized_relationships={summary['normalized_relationship_count']} "
        f"material_relationships={summary['normalized_relationship_material_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
