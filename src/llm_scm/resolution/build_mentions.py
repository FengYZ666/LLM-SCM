from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple

from llm_scm.resolution.load_v7_batch import BatchSource
from llm_scm.common.normalize_text import stable_hash


def build_document_rows(source: BatchSource) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for doc in source.documents:
        profile = doc.get("document_profile") or {}
        rows.append(
            {
                "document_id": doc.get("doc_key"),
                "doc_key": doc.get("doc_key"),
                "doc_id": doc.get("doc_id"),
                "source_dir_name": doc.get("source_dir_name"),
                "document_title": profile.get("document_title"),
                "document_type": profile.get("document_type"),
                "subject_company_name": profile.get("subject_company_name"),
                "subject_company_short_name": profile.get("subject_company_short_name"),
                "subject_aliases": profile.get("subject_aliases") or [],
            }
        )
    return rows


def build_unique_mentions(source: BatchSource) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    doc_map = {doc.get("doc_key"): doc for doc in source.documents}
    company_acc: Dict[Tuple[str, str], Dict[str, Any]] = {}
    product_acc: Dict[str, Dict[str, Any]] = {}

    for rel in source.relationships:
        doc = doc_map.get(rel.get("doc_key"), {})
        profile = doc.get("document_profile") or {}
        evidence = rel.get("evidence")
        for role_key in ["supplier", "buyer"]:
            raw_value = rel.get(role_key)
            if not raw_value:
                continue
            key = (role_key, str(raw_value))
            row = company_acc.setdefault(
                key,
                {
                    "mention_id": stable_hash("cm", source.source_batch_id, role_key, raw_value),
                    "entity_kind": "company",
                    "role": role_key,
                    "raw_value": raw_value,
                    "frequency": 0,
                    "document_ids": set(),
                    "examples": [],
                    "relation_examples": [],
                    "document_subjects": set(),
                },
            )
            row["frequency"] += 1
            row["document_ids"].add(str(rel.get("doc_key")))
            subject = profile.get("subject_company_name")
            if subject:
                row["document_subjects"].add(str(subject))
            if evidence and evidence not in row["examples"] and len(row["examples"]) < 5:
                row["examples"].append(str(evidence))
            if len(row["relation_examples"]) < 5:
                row["relation_examples"].append(
                    {
                        "supplier": rel.get("supplier"),
                        "buyer": rel.get("buyer"),
                        "product": rel.get("product"),
                        "relation_type": rel.get("relation_type"),
                        "evidence": rel.get("evidence"),
                    }
                )

        raw_product = rel.get("product")
        if raw_product:
            row = product_acc.setdefault(
                str(raw_product),
                {
                    "mention_id": stable_hash("pm", source.source_batch_id, raw_product),
                    "entity_kind": "product",
                    "raw_value": raw_product,
                    "frequency": 0,
                    "document_ids": set(),
                    "examples": [],
                    "relation_examples": [],
                },
            )
            row["frequency"] += 1
            row["document_ids"].add(str(rel.get("doc_key")))
            if evidence and evidence not in row["examples"] and len(row["examples"]) < 5:
                row["examples"].append(str(evidence))
            if len(row["relation_examples"]) < 5:
                row["relation_examples"].append(
                    {
                        "supplier": rel.get("supplier"),
                        "buyer": rel.get("buyer"),
                        "product": rel.get("product"),
                        "relation_type": rel.get("relation_type"),
                        "evidence": rel.get("evidence"),
                    }
                )

    company_mentions = []
    for row in company_acc.values():
        row["document_ids"] = sorted(row["document_ids"])
        row["document_subjects"] = sorted(row["document_subjects"])
        company_mentions.append(row)
    product_mentions = []
    for row in product_acc.values():
        row["document_ids"] = sorted(row["document_ids"])
        product_mentions.append(row)
    company_mentions.sort(key=lambda row: (-int(row["frequency"]), str(row["role"]), str(row["raw_value"])))
    product_mentions.sort(key=lambda row: (-int(row["frequency"]), str(row["raw_value"])))
    return company_mentions, product_mentions, doc_map
