from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from difflib import SequenceMatcher
import re
from typing import Any, Dict, List, Tuple

from llm_scm.resolution.llm_resolver import LLMResolver
from llm_scm.common.normalize_text import (
    clean_company_display_name,
    company_block_key,
    normalize_company_name,
    normalize_company_name_loose,
    stable_hash,
)


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return min(len(a), len(b)) / max(len(a), len(b))
    return SequenceMatcher(a=a, b=b).ratio()


def _aggressive_name_key(text: str) -> str:
    text = clean_company_display_name(text or "")
    if not text:
        return ""
    text = normalize_company_name_loose(text).lower()
    for suffix in [
        "股份有限公司",
        "有限责任公司",
        "有限公司",
        "集团股份",
        "集团",
        "公司",
        "co.,ltd",
        "co.ltd",
        "coltd",
        "co",
        "limited",
        "ltd",
        "inc",
    ]:
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    text = re.sub(r"[\s\-\—\(\)（）\[\]【】·,，\./&+]+", "", text)
    return text.strip()


def _active_registry_rows(company_registry: List[Dict[str, Any]], provisional_entities: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    for row in company_registry:
        company_id = str(row["company_id"])
        if str(row.get("status")) == "merged":
            continue
        rows[company_id] = deepcopy(row)
    for row in provisional_entities:
        company_id = str(row["company_id"])
        if company_id not in rows:
            rows[company_id] = deepcopy(row)
        else:
            rows[company_id]["mention_count"] = int(rows[company_id].get("mention_count") or 0) + int(row.get("mention_count") or 0)
            rows[company_id]["doc_count"] = max(int(rows[company_id].get("doc_count") or 0), int(row.get("doc_count") or 0))
    for row in rows.values():
        row.setdefault("analysis_node_id", row["company_id"])
        row.setdefault("canonical_name_norm", normalize_company_name(row.get("canonical_name")))
        row.setdefault("loose_name_norm", normalize_company_name_loose(row.get("canonical_name")))
        row.setdefault("status", "canonical")
        row.setdefault("entity_type", "unknown")
        row.setdefault("observed_mentions", [])
        row.setdefault("sample_evidences", [])
        row.setdefault("top_products", [])
        row.setdefault("top_counterparties", [])
        row.setdefault("block_key", company_block_key(row.get("canonical_name")))
    return rows


def _apply_resolution_observations(registry_rows: Dict[str, Dict[str, Any]], company_resolutions: List[Dict[str, Any]]) -> None:
    product_counter: Dict[str, Counter[str]] = defaultdict(Counter)
    counterparty_counter: Dict[str, Counter[str]] = defaultdict(Counter)
    doc_sets: Dict[str, set[str]] = defaultdict(set)

    for row in company_resolutions:
        entity_id = row.get("resolved_entity_id")
        if not entity_id or str(entity_id) not in registry_rows:
            continue
        entity_id = str(entity_id)
        reg = registry_rows[entity_id]
        mention_text = clean_company_display_name(str(row.get("split_value") or row.get("raw_value") or ""))
        if mention_text:
            observed = reg.setdefault("observed_mentions", [])
            if not any(str(item.get("mention")) == mention_text for item in observed):
                observed.append(
                    {
                        "mention": mention_text,
                        "raw_value": row.get("raw_value"),
                        "count": int(row.get("frequency") or 0),
                    }
                )
        for doc_id in row.get("document_ids") or []:
            doc_sets[entity_id].add(str(doc_id))
        evidences = reg.setdefault("sample_evidences", [])
        for evidence in row.get("examples") or []:
            if evidence and evidence not in evidences and len(evidences) < 6:
                evidences.append(str(evidence))
        for item in row.get("relation_examples") or []:
            product = clean_company_display_name(str(item.get("product") or ""))
            if product:
                product_counter[entity_id][product] += 1
            if str(row.get("role")) == "supplier":
                counterparty = clean_company_display_name(str(item.get("buyer") or ""))
            else:
                counterparty = clean_company_display_name(str(item.get("supplier") or ""))
            if counterparty:
                counterparty_counter[entity_id][counterparty] += 1

    for entity_id, reg in registry_rows.items():
        if doc_sets.get(entity_id):
            reg["doc_count"] = max(int(reg.get("doc_count") or 0), len(doc_sets[entity_id]))
        if product_counter.get(entity_id):
            reg["top_products"] = [name for name, _count in product_counter[entity_id].most_common(6)]
        if counterparty_counter.get(entity_id):
            reg["top_counterparties"] = [name for name, _count in counterparty_counter[entity_id].most_common(6)]
        reg["mention_count"] = max(int(reg.get("mention_count") or 0), sum(int(item.get("count") or 0) for item in reg.get("observed_mentions") or []))


def _build_cluster_batches(rows: Dict[str, Dict[str, Any]], batch_size: int, coarse: bool = False) -> List[List[Dict[str, Any]]]:
    provisional_rows = [
        row
        for row in rows.values()
        if str(row.get("status")) == "provisional"
    ]
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in provisional_rows:
        if coarse:
            key = (_aggressive_name_key(str(row.get("canonical_name") or ""))[:3] or str(row.get("loose_name_norm") or row.get("canonical_name_norm") or "")[:2] or "#")
        else:
            key = str(row.get("block_key") or company_block_key(row.get("canonical_name")) or "#")
        buckets[key].append(row)

    batches: List[List[Dict[str, Any]]] = []
    for bucket_rows in buckets.values():
        if len(bucket_rows) < 2:
            continue
        bucket_rows.sort(key=lambda row: (str(row.get("loose_name_norm")), str(row.get("canonical_name"))))
        if len(bucket_rows) <= batch_size:
            batches.append(bucket_rows)
            continue
        for idx in range(0, len(bucket_rows), batch_size):
            chunk = bucket_rows[idx : idx + batch_size]
            if len(chunk) > 1:
                batches.append(chunk)
    return batches


def _cluster_guard(rows_by_id: Dict[str, Dict[str, Any]], entity_ids: List[str], decision: str) -> bool:
    if len(entity_ids) < 2:
        return False
    if decision == "merge_same_entity":
        norms = [
            _aggressive_name_key(str(rows_by_id[entity_id].get("canonical_name") or ""))
            or str(rows_by_id[entity_id].get("loose_name_norm") or rows_by_id[entity_id].get("canonical_name_norm") or "")
            for entity_id in entity_ids
        ]
        anchor = norms[0]
        return all(_similarity(anchor, item) >= 0.78 for item in norms[1:])
    return True


def _select_representative(rows_by_id: Dict[str, Dict[str, Any]], entity_ids: List[str], preferred_id: str | None = None) -> str:
    if preferred_id and preferred_id in rows_by_id and preferred_id in entity_ids:
        return preferred_id
    ranked = sorted(
        entity_ids,
        key=lambda entity_id: (
            int(rows_by_id[entity_id].get("doc_count") or 0),
            int(rows_by_id[entity_id].get("mention_count") or 0),
            len(str(rows_by_id[entity_id].get("canonical_name") or "")),
        ),
        reverse=True,
    )
    return ranked[0]


def _deterministic_clusters(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    grouped: Dict[str, List[str]] = defaultdict(list)
    for row in rows:
        key = _aggressive_name_key(str(row.get("canonical_name") or "")) or str(row.get("loose_name_norm") or row.get("canonical_name_norm") or "")
        if key:
            grouped[key].append(str(row["entity_id"]))
    clusters = []
    for entity_ids in grouped.values():
        if len(entity_ids) < 2:
            continue
        representative = sorted(entity_ids)[0]
        clusters.append(
            {
                "decision": "merge_same_entity",
                "entity_ids": entity_ids,
                "representative_entity_id": representative,
                "representative_name": rows[0]["canonical_name"],
                "reason": "same_aggressive_normalized_name",
            }
        )
    return {"clusters": clusters}


def _merge_alias_rows(base_aliases: List[Dict[str, Any]], registry_rows: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for row in base_aliases:
        key = (str(row.get("company_id")), str(row.get("alias")))
        if key in seen:
            continue
        out.append(deepcopy(row))
        seen.add(key)

    for row in registry_rows.values():
        if str(row.get("status")) == "merged":
            continue
        company_id = str(row["company_id"])
        names = {str(row.get("canonical_name") or ""), str(row.get("full_name") or "")}
        for item in row.get("observed_mentions") or []:
            if item.get("mention"):
                names.add(str(item["mention"]))
        for alias in names:
            alias = clean_company_display_name(alias)
            if not alias:
                continue
            key = (company_id, alias)
            if key in seen:
                continue
            out.append(
                {
                    "alias": alias,
                    "alias_norm": normalize_company_name(alias),
                    "company_id": company_id,
                    "alias_type": "observed_alias" if alias != row.get("canonical_name") else "canonical_name",
                    "confidence": 0.85,
                    "source": "postprocess_v6_codex",
                }
            )
            seen.add(key)
    out.sort(key=lambda row: (str(row.get("company_id")), str(row.get("alias"))))
    return out


def fuse_company_entities(
    company_registry: List[Dict[str, Any]],
    company_aliases: List[Dict[str, Any]],
    company_relations: List[Dict[str, Any]],
    company_resolutions: List[Dict[str, Any]],
    provisional_entities: List[Dict[str, Any]],
    llm_resolver: LLMResolver | None = None,
    batch_size: int = 100,
    max_rounds: int = 3,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows_by_id = _active_registry_rows(company_registry, provisional_entities)
    _apply_resolution_observations(rows_by_id, company_resolutions)
    effective_relations = [deepcopy(row) for row in company_relations]
    fusion_rounds: List[Dict[str, Any]] = []
    fusion_events: List[Dict[str, Any]] = []
    merge_map: Dict[str, str] = {}

    def _apply_cluster_result(cluster: Dict[str, Any], round_no: int, coarse: bool) -> int:
        decision = str(cluster.get("decision") or "")
        entity_ids = [str(item) for item in cluster.get("entity_ids") or [] if str(item) in rows_by_id and str(rows_by_id[str(item)].get("status")) != "merged"]
        if not _cluster_guard(rows_by_id, entity_ids, decision):
            return 0
        representative_id = _select_representative(rows_by_id, entity_ids, preferred_id=str(cluster.get("representative_entity_id") or ""))
        representative = rows_by_id[representative_id]
        changes = 0

        if decision == "merge_same_entity":
            for entity_id in entity_ids:
                if entity_id == representative_id:
                    continue
                row = rows_by_id[entity_id]
                if str(row.get("status")) == "merged":
                    continue
                merge_map[entity_id] = representative_id
                representative["mention_count"] = int(representative.get("mention_count") or 0) + int(row.get("mention_count") or 0)
                representative["doc_count"] = max(int(representative.get("doc_count") or 0), int(row.get("doc_count") or 0))
                representative["top_products"] = sorted(set(list(representative.get("top_products") or []) + list(row.get("top_products") or [])))[:8]
                representative["top_counterparties"] = sorted(set(list(representative.get("top_counterparties") or []) + list(row.get("top_counterparties") or [])))[:8]
                representative["sample_evidences"] = list(dict.fromkeys(list(representative.get("sample_evidences") or []) + list(row.get("sample_evidences") or [])))[:8]
                representative["observed_mentions"] = list(row.get("observed_mentions") or []) + list(representative.get("observed_mentions") or [])
                row["status"] = "merged"
                row["merged_to"] = representative_id
                changes += 1
            if changes > 0:
                fusion_events.append(
                    {
                        "event_id": stable_hash("fuse", round_no, representative_id, *sorted(entity_ids)),
                        "round_no": round_no,
                        "mode": "coarse" if coarse else "bucketed",
                        "decision": decision,
                        "entity_ids": sorted(entity_ids),
                        "representative_entity_id": representative_id,
                        "representative_name": representative.get("canonical_name"),
                        "reason": cluster.get("reason"),
                    }
                )
        elif decision == "same_group_only":
            group_id = str(representative.get("group_id") or representative_id)
            for entity_id in entity_ids:
                rows_by_id[entity_id]["group_id"] = group_id
                if entity_id != representative_id:
                    relation_row = {
                        "parent_company_id": representative_id,
                        "child_company_id": entity_id,
                        "relation_type": "same_group_only",
                        "confidence": 0.7,
                        "source": "postprocess_v6_codex_fusion",
                    }
                    if relation_row not in effective_relations:
                        effective_relations.append(relation_row)
                        changes += 1
            if changes > 0:
                fusion_events.append(
                    {
                        "event_id": stable_hash("grp", round_no, representative_id, *sorted(entity_ids)),
                        "round_no": round_no,
                        "mode": "coarse" if coarse else "bucketed",
                        "decision": decision,
                        "entity_ids": sorted(entity_ids),
                        "representative_entity_id": representative_id,
                        "representative_name": representative.get("canonical_name"),
                        "reason": cluster.get("reason"),
                    }
                )
        return changes

    def _run_batches(batches: List[List[Dict[str, Any]]], round_no: int, coarse: bool) -> int:
        if not batches:
            return 0
        if llm_resolver is not None and llm_resolver.enabled:
            requests = [
                {
                    "request_id": stable_hash("clq", round_no, coarse, idx),
                    "cluster_rows": [
                        {
                            "entity_id": row["company_id"],
                            "canonical_name": row["canonical_name"],
                            "normalized_name": row.get("loose_name_norm") or row.get("canonical_name_norm"),
                            "aliases": [item.get("mention") for item in row.get("observed_mentions") or [] if item.get("mention")],
                            "top_products": row.get("top_products") or [],
                            "top_counterparties": row.get("top_counterparties") or [],
                            "mention_count": row.get("mention_count") or 0,
                            "doc_count": row.get("doc_count") or 0,
                        }
                        for row in batch
                    ],
                }
                for idx, batch in enumerate(batches, start=1)
            ]
            outputs = llm_resolver.resolve_cluster_batches(requests)
        else:
            outputs = {
                stable_hash("clq", round_no, coarse, idx): _deterministic_clusters(
                    [
                        {
                            "entity_id": row["company_id"],
                            "canonical_name": row["canonical_name"],
                            "canonical_name_norm": row.get("canonical_name_norm"),
                            "loose_name_norm": row.get("loose_name_norm"),
                        }
                        for row in batch
                    ]
                )
                for idx, batch in enumerate(batches, start=1)
            }

        changes = 0
        for idx, batch in enumerate(batches, start=1):
            request_id = stable_hash("clq", round_no, coarse, idx)
            out = outputs.get(request_id, {})
            for cluster in out.get("clusters") or []:
                changes += _apply_cluster_result(cluster, round_no=round_no, coarse=coarse)
        fusion_rounds.append(
            {
                "round_no": round_no,
                "mode": "coarse" if coarse else "bucketed",
                "batch_count": len(batches),
                "active_provisional_count": sum(1 for row in rows_by_id.values() if str(row.get("status")) == "provisional"),
                "change_count": changes,
            }
        )
        return changes

    for round_no in range(1, max_rounds + 1):
        local_batches = _build_cluster_batches(rows_by_id, batch_size=batch_size, coarse=False)
        local_changes = _run_batches(local_batches, round_no=round_no, coarse=False)
        if local_changes == 0:
            break

    coarse_round_no = max_rounds + 1
    for _ in range(2):
        coarse_batches = _build_cluster_batches(rows_by_id, batch_size=batch_size, coarse=True)
        coarse_changes = _run_batches(coarse_batches, round_no=coarse_round_no, coarse=True)
        coarse_round_no += 1
        if coarse_changes == 0:
            break

    for row in company_resolutions:
        old_id = str(row.get("resolved_entity_id") or "")
        if old_id and old_id in merge_map:
            new_id = merge_map[old_id]
            row["resolved_entity_id"] = new_id
            row["resolved_entity_name"] = rows_by_id[new_id]["canonical_name"]
            row["resolved_analysis_node_id"] = rows_by_id[new_id].get("analysis_node_id") or new_id
            row["resolved_analysis_node_name"] = rows_by_id[new_id]["canonical_name"]
            row["fusion_applied"] = True

    effective_registry = [row for row in rows_by_id.values() if str(row.get("status")) != "merged"]
    effective_registry.sort(key=lambda row: str(row["company_id"]))
    effective_aliases = _merge_alias_rows(company_aliases, rows_by_id)
    effective_relations.sort(key=lambda row: (str(row.get("parent_company_id")), str(row.get("child_company_id")), str(row.get("relation_type"))))
    fusion_events.sort(key=lambda row: (int(row.get("round_no") or 0), str(row.get("representative_entity_id"))))
    return company_resolutions, effective_registry, effective_aliases, effective_relations, fusion_rounds, fusion_events
