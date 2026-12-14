from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
from typing import Any, Dict, List, Set, Tuple

from llm_scm.resolution.llm_resolver import LLMResolver
from llm_scm.common.normalize_text import (
    classify_company_mention,
    clean_company_display_name,
    company_block_key,
    looks_like_full_company_name,
    normalize_company_name,
    normalize_company_name_loose,
    split_multi_company_mention,
    stable_hash,
)


def _build_blocked_pairs(company_constraints: Dict[str, Any] | None) -> Set[frozenset[str]]:
    pairs: Set[frozenset[str]] = set()
    if not isinstance(company_constraints, dict):
        return pairs
    for row in company_constraints.get("do_not_merge_pairs") or []:
        if isinstance(row, dict):
            left = normalize_company_name_loose(str(row.get("left") or ""))
            right = normalize_company_name_loose(str(row.get("right") or ""))
        elif isinstance(row, (list, tuple)) and len(row) >= 2:
            left = normalize_company_name_loose(str(row[0] or ""))
            right = normalize_company_name_loose(str(row[1] or ""))
        else:
            continue
        if left and right and left != right:
            pairs.add(frozenset({left, right}))
    return pairs


def _constraint_blocks_company(
    split_value: str,
    company: Dict[str, Any],
    aliases_by_company: Dict[str, List[str]],
    blocked_pairs: Set[frozenset[str]],
) -> bool:
    if not blocked_pairs:
        return False
    mention_keys = {
        normalize_company_name_loose(split_value),
        normalize_company_name_loose(clean_company_display_name(split_value)),
    }
    mention_keys = {item for item in mention_keys if item}
    if not mention_keys:
        return False
    company_keys = {
        normalize_company_name_loose(str(company.get("canonical_name") or "")),
        normalize_company_name_loose(str(company.get("full_name") or "")),
    }
    company_id = str(company["company_id"])
    for alias in aliases_by_company.get(company_id, []):
        company_keys.add(normalize_company_name_loose(alias))
    company_keys = {item for item in company_keys if item}
    for m in mention_keys:
        for c in company_keys:
            if frozenset({m, c}) in blocked_pairs:
                return True
    return False


def _company_display_name(company: Dict[str, Any]) -> str:
    return str(company.get("canonical_name") or company.get("full_name") or company.get("company_id") or "")


def _resolve_company_ref(
    ref: Any,
    company_by_id: Dict[str, Dict[str, Any]],
    exact_index: Dict[str, List[str]],
    norm_index: Dict[str, List[str]],
    loose_norm_index: Dict[str, List[str]],
) -> str | None:
    if ref is None:
        return None
    text = clean_company_display_name(str(ref))
    if not text:
        return None
    if text in company_by_id:
        return text
    exact_hits = exact_index.get(text, [])
    if len(exact_hits) == 1:
        return exact_hits[0]
    norm = normalize_company_name(text)
    norm_hits = norm_index.get(norm, [])
    if len(norm_hits) == 1:
        return norm_hits[0]
    loose = normalize_company_name_loose(text)
    loose_hits = loose_norm_index.get(loose, [])
    if len(loose_hits) == 1:
        return loose_hits[0]
    return None


def _build_package_indices(
    company_packages: List[Dict[str, Any]] | None,
    company_by_id: Dict[str, Dict[str, Any]],
    exact_index: Dict[str, List[str]],
    norm_index: Dict[str, List[str]],
    loose_norm_index: Dict[str, List[str]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    group_alias_index: Dict[str, Dict[str, Any]] = {}
    entity_alias_index: Dict[str, Dict[str, Any]] = {}
    if not company_packages:
        return group_alias_index, entity_alias_index
    for pkg in company_packages:
        if not isinstance(pkg, dict):
            continue
        pkg_id = str(pkg.get("package_id") or pkg.get("analysis_node_id") or stable_hash("pkg", str(pkg)))
        analysis_node_id = str(pkg.get("analysis_node_id") or pkg_id)
        analysis_node_name = str(pkg.get("analysis_node_name") or analysis_node_id)
        analysis_ref = _resolve_company_ref(pkg.get("analysis_node_id") or pkg.get("analysis_node_name"), company_by_id, exact_index, norm_index, loose_norm_index)
        if analysis_ref and analysis_ref in company_by_id:
            analysis_node_id = str(company_by_id[analysis_ref].get("analysis_node_id") or analysis_ref)
            analysis_node_name = _company_display_name(company_by_id.get(analysis_node_id, company_by_id[analysis_ref]))
        group_payload = {
            "package_id": pkg_id,
            "analysis_node_id": analysis_node_id,
            "analysis_node_name": analysis_node_name,
            "notes": pkg.get("notes"),
        }
        for alias in pkg.get("group_aliases") or []:
            alias_text = clean_company_display_name(str(alias))
            for key in {
                alias_text,
                normalize_company_name(alias_text),
                normalize_company_name_loose(alias_text),
            }:
                if key:
                    group_alias_index[key] = group_payload
        alias_to_entity = pkg.get("alias_to_entity") or {}
        if isinstance(alias_to_entity, dict):
            for alias, target in alias_to_entity.items():
                target_id = _resolve_company_ref(target, company_by_id, exact_index, norm_index, loose_norm_index)
                if not target_id or target_id not in company_by_id:
                    continue
                company = company_by_id[target_id]
                entity_payload = {
                    "package_id": pkg_id,
                    "company_id": target_id,
                    "company_name": _company_display_name(company),
                    "analysis_node_id": str(company.get("analysis_node_id") or target_id),
                    "analysis_node_name": _company_display_name(company_by_id.get(str(company.get("analysis_node_id") or target_id), company)),
                    "notes": pkg.get("notes"),
                }
                alias_text = clean_company_display_name(str(alias))
                for key in {
                    alias_text,
                    normalize_company_name(alias_text),
                    normalize_company_name_loose(alias_text),
                }:
                    if key:
                        entity_alias_index[key] = entity_payload
    return group_alias_index, entity_alias_index


def _match_company_package(
    split_value: str,
    mention_type: str,
    group_alias_index: Dict[str, Dict[str, Any]],
    entity_alias_index: Dict[str, Dict[str, Any]],
) -> Dict[str, Any] | None:
    keys = [
        clean_company_display_name(split_value),
        normalize_company_name(split_value),
        normalize_company_name_loose(split_value),
    ]
    for key in keys:
        if key and key in entity_alias_index:
            payload = dict(entity_alias_index[key])
            payload["match_type"] = "entity"
            return payload
    if mention_type in {"group_reference", "short_entity", "subsidiary_like"}:
        for key in keys:
            if key and key in group_alias_index:
                payload = dict(group_alias_index[key])
                payload["match_type"] = "group"
                return payload
    return None


def _score_candidate(raw_norm: str, candidate_norm: str) -> float:
    if not raw_norm or not candidate_norm:
        return 0.0
    if raw_norm == candidate_norm:
        return 1.0
    if len(raw_norm) >= 3 and len(candidate_norm) >= 3 and (raw_norm in candidate_norm or candidate_norm in raw_norm):
        shorter = min(len(raw_norm), len(candidate_norm))
        longer = max(len(raw_norm), len(candidate_norm))
        return shorter / longer
    return SequenceMatcher(a=raw_norm, b=candidate_norm).ratio()


def _company_recall_query(raw_value: str) -> str:
    text = clean_company_display_name(raw_value)
    for pattern in [
        "及其下属子公司",
        "及其子公司",
        "下属子公司",
        "及下属公司",
        "及下属企业",
        "及其关联公司",
        "及关联公司",
        "供应体系",
    ]:
        text = text.replace(pattern, "")
    return text.strip()


def _build_registry_indices(
    company_registry: List[Dict[str, Any]],
    company_aliases: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[str]], Dict[str, List[str]], Dict[str, List[str]], Dict[str, List[str]]]:
    company_by_id = {str(row["company_id"]): row for row in company_registry}
    exact_index: Dict[str, List[str]] = defaultdict(list)
    norm_index: Dict[str, List[str]] = defaultdict(list)
    loose_norm_index: Dict[str, List[str]] = defaultdict(list)
    aliases_by_company: Dict[str, List[str]] = defaultdict(list)

    for row in company_registry:
        company_id = str(row["company_id"])
        for value in [row.get("canonical_name"), row.get("full_name")]:
            if not value:
                continue
            text = clean_company_display_name(str(value))
            norm = normalize_company_name(text)
            loose_norm = normalize_company_name_loose(text)
            exact_index[text].append(company_id)
            if norm:
                norm_index[norm].append(company_id)
            if loose_norm:
                loose_norm_index[loose_norm].append(company_id)
            aliases_by_company[company_id].append(text)

    for row in company_aliases:
        company_id = str(row["company_id"])
        text = clean_company_display_name(str(row["alias"]))
        norm = normalize_company_name(text)
        loose_norm = normalize_company_name_loose(text)
        exact_index[text].append(company_id)
        if norm:
            norm_index[norm].append(company_id)
        if loose_norm:
            loose_norm_index[loose_norm].append(company_id)
        aliases_by_company[company_id].append(text)

    for mapping in [exact_index, norm_index, loose_norm_index]:
        for key in list(mapping.keys()):
            mapping[key] = sorted(set(mapping[key]))
    for key in list(aliases_by_company.keys()):
        aliases_by_company[key] = sorted(set(aliases_by_company[key]))
    return company_by_id, exact_index, norm_index, loose_norm_index, aliases_by_company


def _candidate_rows(
    raw_value: str,
    company_registry: List[Dict[str, Any]],
    aliases_by_company: Dict[str, List[str]],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    raw_norm = normalize_company_name(_company_recall_query(raw_value))
    raw_loose = normalize_company_name_loose(_company_recall_query(raw_value))
    scored: List[Tuple[str, float]] = []
    for row in company_registry:
        company_id = str(row["company_id"])
        best = 0.0
        for alias in aliases_by_company.get(company_id, []):
            alias_norm = normalize_company_name(alias)
            alias_loose = normalize_company_name_loose(alias)
            score = max(
                _score_candidate(raw_norm, alias_norm),
                _score_candidate(raw_loose, alias_loose),
            )
            if raw_loose and alias_loose and raw_loose == alias_loose:
                score = max(score, 0.92)
            best = max(best, score)
        if best >= 0.55:
            scored.append((company_id, best))
    scored.sort(key=lambda item: item[1], reverse=True)
    out: List[Dict[str, Any]] = []
    for company_id, score in scored[:top_k]:
        row = next(item for item in company_registry if str(item["company_id"]) == company_id)
        out.append(
            {
                "company_id": company_id,
                "canonical_name": row["canonical_name"],
                "analysis_node_id": row.get("analysis_node_id") or company_id,
                "entity_type": row.get("entity_type", "unknown"),
                "aliases": aliases_by_company.get(company_id, []),
                "score": round(score, 4),
            }
        )
    return out


def _group_projection_from_candidates(
    base: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    company_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any] | None:
    mention_type = str(base.get("mention_type") or "")
    if mention_type not in {"group_reference", "short_entity", "subsidiary_like"}:
        return None
    if not candidates:
        return None
    if float(candidates[0].get("score") or 0.0) < 0.72:
        return None
    analysis_nodes = {
        str(candidate.get("analysis_node_id") or candidate.get("company_id") or "")
        for candidate in candidates[:3]
        if candidate.get("analysis_node_id") or candidate.get("company_id")
    }
    analysis_nodes.discard("")
    if len(analysis_nodes) != 1:
        return None
    analysis_node_id = next(iter(analysis_nodes))
    analysis_anchor = company_by_id.get(analysis_node_id)
    if not analysis_anchor and candidates:
        anchor_company = company_by_id.get(str(candidates[0].get("company_id") or ""))
        if anchor_company:
            analysis_anchor = company_by_id.get(str(anchor_company.get("analysis_node_id") or anchor_company.get("company_id") or "")) or anchor_company
    if not analysis_anchor:
        return None
    return {
        **base,
        "resolution_status": "matched_group_only",
        "resolved_entity_id": None,
        "resolved_entity_name": None,
        "resolved_analysis_node_id": analysis_node_id,
        "resolved_analysis_node_name": _company_display_name(analysis_anchor),
        "method": "candidate_group_projection",
        "confidence": "medium",
        "reason": "top_candidates_share_same_analysis_node",
    }


def _build_provisional_entity(base: Dict[str, Any]) -> Dict[str, Any]:
    company_id = stable_hash("tmp", base["normalized_value"] or base["split_value"])
    return {
        "company_id": company_id,
        "canonical_name": base["split_value"],
        "full_name": base["split_value"],
        "canonical_name_norm": base["normalized_value"],
        "loose_name_norm": normalize_company_name_loose(base["split_value"]),
        "entity_type": "provisional",
        "group_id": None,
        "analysis_node_id": company_id,
        "listed_company_id": None,
        "parent_company_id": None,
        "is_seed": False,
        "status": "provisional",
        "industry_scope": "unknown",
        "mention_count": int(base.get("frequency") or 0),
        "doc_count": len(base.get("document_ids") or []),
        "observed_mentions": [
            {
                "mention": base["split_value"],
                "raw_value": base["raw_value"],
                "count": int(base.get("frequency") or 0),
            }
        ],
        "sample_evidences": list(base.get("examples") or [])[:3],
        "top_products": [],
        "top_counterparties": [],
        "block_key": company_block_key(base["split_value"]),
    }


def _default_final_resolution(base: Dict[str, Any], provisional_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    mention_type = str(base.get("mention_type") or "")
    split_value = str(base.get("split_value") or "")
    examples = list(base.get("examples") or [])
    relation_examples = list(base.get("relation_examples") or [])
    looks_like_entity = mention_type in {"exact_entity", "subsidiary_like", "short_entity", "group_reference"} or looks_like_full_company_name(split_value)
    if looks_like_entity and (mention_type in {"exact_entity", "subsidiary_like"} or relation_examples or len(examples) >= 1):
        provisional = provisional_by_id.setdefault(stable_hash("tmp", base["normalized_value"] or split_value), _build_provisional_entity(base))
        return {
            **base,
            "resolution_status": "candidate_new_entity",
            "resolved_entity_id": provisional["company_id"],
            "resolved_entity_name": provisional["canonical_name"],
            "resolved_analysis_node_id": provisional["company_id"],
            "resolved_analysis_node_name": provisional["canonical_name"],
            "method": "v6_force_new_entity",
            "confidence": "low",
            "reason": "fallback_force_new_entity_after_unresolved_match",
        }
    return {
        **base,
        "resolution_status": "not_entity",
        "resolved_entity_id": None,
        "resolved_entity_name": None,
        "resolved_analysis_node_id": None,
        "resolved_analysis_node_name": None,
        "method": "v6_force_not_entity",
        "confidence": "low",
        "reason": "fallback_force_not_entity_after_unresolved_match",
    }


def resolve_company_mentions(
    company_mentions: List[Dict[str, Any]],
    company_registry: List[Dict[str, Any]],
    company_aliases: List[Dict[str, Any]],
    llm_resolver: LLMResolver | None = None,
    company_constraints: Dict[str, Any] | None = None,
    company_packages: List[Dict[str, Any]] | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    company_by_id, exact_index, norm_index, loose_norm_index, aliases_by_company = _build_registry_indices(company_registry, company_aliases)
    blocked_pairs = _build_blocked_pairs(company_constraints)
    group_alias_index, entity_alias_index = _build_package_indices(
        company_packages,
        company_by_id,
        exact_index,
        norm_index,
        loose_norm_index,
    )
    resolutions: List[Dict[str, Any]] = []
    review_rows: List[Dict[str, Any]] = []
    mention_memory_rows: List[Dict[str, Any]] = []
    provisional_by_id: Dict[str, Dict[str, Any]] = {}
    pending_requests: List[Dict[str, Any]] = []
    pending_meta: Dict[str, Dict[str, Any]] = {}

    for mention in company_mentions:
        raw_value = clean_company_display_name(str(mention["raw_value"]))
        mention_type = classify_company_mention(raw_value)
        split_values = split_multi_company_mention(raw_value) if mention_type == "multi_entity" else [raw_value]

        for split_value in split_values:
            normalized = normalize_company_name(split_value)
            normalized_loose = normalize_company_name_loose(split_value)
            request_id = stable_hash("crq", mention["mention_id"], split_value)
            base = {
                "resolution_id": stable_hash("cres", mention["mention_id"], split_value),
                "mention_id": mention["mention_id"],
                "role": mention["role"],
                "raw_value": mention["raw_value"],
                "split_value": split_value,
                "normalized_value": normalized,
                "normalized_loose": normalized_loose,
                "mention_type": mention_type,
                "frequency": mention["frequency"],
                "document_ids": mention["document_ids"],
                "examples": mention["examples"],
                "relation_examples": mention.get("relation_examples") or [],
            }

            if mention_type == "generic":
                row = {
                    **base,
                    "resolution_status": "not_entity",
                    "resolved_entity_id": None,
                    "resolved_entity_name": None,
                    "resolved_analysis_node_id": None,
                    "resolved_analysis_node_name": None,
                    "method": "rule_generic",
                    "confidence": "high",
                    "reason": "generic_company_reference",
                }
                resolutions.append(row)
                mention_memory_rows.append(
                    {
                        "memory_id": stable_hash("cmem", split_value),
                        "raw_mention": split_value,
                        "normalized_mention": normalized,
                        "resolution_status": row["resolution_status"],
                        "linked_entity_id": None,
                        "linked_analysis_node_id": None,
                        "seen_count": mention["frequency"],
                    }
                )
                continue

            exact_hits = exact_index.get(split_value, [])
            norm_hits = norm_index.get(normalized, [])
            loose_hits = loose_norm_index.get(normalized_loose, [])
            unique_hits = sorted(set(exact_hits + norm_hits))
            if len(unique_hits) == 1:
                company_id = unique_hits[0]
                company = company_by_id[company_id]
                if _constraint_blocks_company(split_value, company, aliases_by_company, blocked_pairs):
                    unique_hits = []
            if len(unique_hits) == 1:
                company_id = unique_hits[0]
                company = company_by_id[company_id]
                row = {
                    **base,
                    "resolution_status": "matched_entity",
                    "resolved_entity_id": company_id,
                    "resolved_entity_name": company["canonical_name"],
                    "resolved_analysis_node_id": company.get("analysis_node_id") or company_id,
                    "resolved_analysis_node_name": company_by_id.get(str(company.get("analysis_node_id") or company_id), company)["canonical_name"],
                    "method": "rule_exact" if len(exact_hits) == 1 else "rule_alias_norm",
                    "confidence": "high",
                    "reason": "exact_or_normalized_unique_match",
                }
                resolutions.append(row)
                mention_memory_rows.append(
                    {
                        "memory_id": stable_hash("cmem", split_value),
                        "raw_mention": split_value,
                        "normalized_mention": normalized,
                        "resolution_status": row["resolution_status"],
                        "linked_entity_id": row["resolved_entity_id"],
                        "linked_analysis_node_id": row["resolved_analysis_node_id"],
                        "seen_count": mention["frequency"],
                    }
                )
                continue

            package_match = _match_company_package(split_value, mention_type, group_alias_index, entity_alias_index)
            if package_match and package_match.get("match_type") == "entity":
                row = {
                    **base,
                    "resolution_status": "matched_entity",
                    "resolved_entity_id": package_match["company_id"],
                    "resolved_entity_name": package_match["company_name"],
                    "resolved_analysis_node_id": package_match["analysis_node_id"],
                    "resolved_analysis_node_name": package_match["analysis_node_name"],
                    "method": "package_alias_to_entity",
                    "confidence": "high",
                    "reason": "company_package_alias_to_entity",
                }
                resolutions.append(row)
                mention_memory_rows.append(
                    {
                        "memory_id": stable_hash("cmem", split_value),
                        "raw_mention": split_value,
                        "normalized_mention": normalized,
                        "resolution_status": row["resolution_status"],
                        "linked_entity_id": row["resolved_entity_id"],
                        "linked_analysis_node_id": row["resolved_analysis_node_id"],
                        "seen_count": mention["frequency"],
                    }
                )
                continue

            if mention_type == "group_reference" and len(loose_hits) == 1:
                company = company_by_id[loose_hits[0]]
                if _constraint_blocks_company(split_value, company, aliases_by_company, blocked_pairs):
                    loose_hits = []
            if mention_type == "group_reference" and len(loose_hits) == 1:
                company = company_by_id[loose_hits[0]]
                row = {
                    **base,
                    "resolution_status": "matched_group_only",
                    "resolved_entity_id": None,
                    "resolved_entity_name": None,
                    "resolved_analysis_node_id": company.get("analysis_node_id") or company["company_id"],
                    "resolved_analysis_node_name": company_by_id.get(str(company.get("analysis_node_id") or company["company_id"]), company)["canonical_name"],
                    "method": "rule_group_projection",
                    "confidence": "medium",
                    "reason": "group_reference_unique_analysis_node",
                }
                resolutions.append(row)
                mention_memory_rows.append(
                    {
                        "memory_id": stable_hash("cmem", split_value),
                        "raw_mention": split_value,
                        "normalized_mention": normalized,
                        "resolution_status": row["resolution_status"],
                        "linked_entity_id": None,
                        "linked_analysis_node_id": row["resolved_analysis_node_id"],
                        "seen_count": mention["frequency"],
                    }
                )
                continue

            if package_match and package_match.get("match_type") == "group":
                row = {
                    **base,
                    "resolution_status": "matched_group_only",
                    "resolved_entity_id": None,
                    "resolved_entity_name": None,
                    "resolved_analysis_node_id": package_match["analysis_node_id"],
                    "resolved_analysis_node_name": package_match["analysis_node_name"],
                    "method": "package_group_projection",
                    "confidence": "high",
                    "reason": "company_package_group_projection",
                }
                resolutions.append(row)
                mention_memory_rows.append(
                    {
                        "memory_id": stable_hash("cmem", split_value),
                        "raw_mention": split_value,
                        "normalized_mention": normalized,
                        "resolution_status": row["resolution_status"],
                        "linked_entity_id": None,
                        "linked_analysis_node_id": row["resolved_analysis_node_id"],
                        "seen_count": mention["frequency"],
                    }
                )
                continue

            candidates = _candidate_rows(split_value, company_registry, aliases_by_company, top_k=5)
            candidates = [
                item
                for item in candidates
                if not _constraint_blocks_company(
                    split_value,
                    company_by_id[str(item["company_id"])],
                    aliases_by_company,
                    blocked_pairs,
                )
            ]
            candidate_group_row = _group_projection_from_candidates(base, candidates, company_by_id)
            if candidate_group_row:
                resolutions.append(candidate_group_row)
                mention_memory_rows.append(
                    {
                        "memory_id": stable_hash("cmem", split_value),
                        "raw_mention": split_value,
                        "normalized_mention": normalized,
                        "resolution_status": candidate_group_row["resolution_status"],
                        "linked_entity_id": None,
                        "linked_analysis_node_id": candidate_group_row["resolved_analysis_node_id"],
                        "seen_count": mention["frequency"],
                    }
                )
                continue
            if len(candidates) == 1 and float(candidates[0]["score"]) >= 0.94:
                company = company_by_id[str(candidates[0]["company_id"])]
                row = {
                    **base,
                    "resolution_status": "matched_entity",
                    "resolved_entity_id": company["company_id"],
                    "resolved_entity_name": company["canonical_name"],
                    "resolved_analysis_node_id": company.get("analysis_node_id") or company["company_id"],
                    "resolved_analysis_node_name": company_by_id.get(str(company.get("analysis_node_id") or company["company_id"]), company)["canonical_name"],
                    "method": "rule_candidate_high",
                    "confidence": "medium",
                    "reason": "single_high_score_candidate",
                }
                resolutions.append(row)
                mention_memory_rows.append(
                    {
                        "memory_id": stable_hash("cmem", split_value),
                        "raw_mention": split_value,
                        "normalized_mention": normalized,
                        "resolution_status": row["resolution_status"],
                        "linked_entity_id": row["resolved_entity_id"],
                        "linked_analysis_node_id": row["resolved_analysis_node_id"],
                        "seen_count": mention["frequency"],
                    }
                )
                continue

            if not candidates and looks_like_full_company_name(split_value) and mention_type in {"exact_entity", "subsidiary_like"}:
                provisional = provisional_by_id.setdefault(stable_hash("tmp", normalized or split_value), _build_provisional_entity(base))
                row = {
                    **base,
                    "resolution_status": "candidate_new_entity",
                    "resolved_entity_id": provisional["company_id"],
                    "resolved_entity_name": provisional["canonical_name"],
                    "resolved_analysis_node_id": provisional["company_id"],
                    "resolved_analysis_node_name": provisional["canonical_name"],
                    "method": "rule_new_full_name",
                    "confidence": "medium",
                    "reason": "full_company_name_after_registry_miss",
                }
                resolutions.append(row)
                mention_memory_rows.append(
                    {
                        "memory_id": stable_hash("cmem", split_value),
                        "raw_mention": split_value,
                        "normalized_mention": normalized,
                        "resolution_status": row["resolution_status"],
                        "linked_entity_id": row["resolved_entity_id"],
                        "linked_analysis_node_id": row["resolved_analysis_node_id"],
                        "seen_count": mention["frequency"],
                    }
                )
                continue

            if llm_resolver is not None and llm_resolver.enabled:
                pending_requests.append(
                    {
                        "request_id": request_id,
                        "raw_value": split_value,
                        "mention_type": mention_type,
                        "examples": mention["examples"],
                        "relation_examples": mention.get("relation_examples") or [],
                        "candidates": candidates,
                    }
                )
                pending_meta[request_id] = base
                continue

            row = _default_final_resolution(base, provisional_by_id)
            resolutions.append(row)
            review_rows.append({**base, "review_type": "forced_final_resolution", "candidate_rows": candidates, "final_row": row})
            mention_memory_rows.append(
                {
                    "memory_id": stable_hash("cmem", split_value),
                    "raw_mention": split_value,
                    "normalized_mention": normalized,
                    "resolution_status": row["resolution_status"],
                    "linked_entity_id": None,
                    "linked_analysis_node_id": None,
                    "seen_count": mention["frequency"],
                }
            )

    llm_results = llm_resolver.resolve_many(pending_requests, entity_type="company") if llm_resolver is not None else {}
    for request in pending_requests:
        request_id = str(request["request_id"])
        base = pending_meta[request_id]
        out = llm_results.get(request_id, {})
        decision = str(out.get("decision") or "")
        selected_company_id = out.get("selected_company_id")
        if decision == "matched_entity" and selected_company_id in company_by_id:
            company = company_by_id[str(selected_company_id)]
            row = {
                **base,
                "resolution_status": "matched_entity",
                "resolved_entity_id": company["company_id"],
                "resolved_entity_name": company["canonical_name"],
                "resolved_analysis_node_id": company.get("analysis_node_id") or company["company_id"],
                "resolved_analysis_node_name": company_by_id.get(str(company.get("analysis_node_id") or company["company_id"]), company)["canonical_name"],
                "method": "llm",
                "confidence": "medium",
                "reason": str(out.get("reason") or ""),
            }
        elif decision == "matched_group_only" and selected_company_id in company_by_id:
            company = company_by_id[str(selected_company_id)]
            analysis_node_id = str(company.get("analysis_node_id") or company["company_id"])
            row = {
                **base,
                "resolution_status": "matched_group_only",
                "resolved_entity_id": None,
                "resolved_entity_name": None,
                "resolved_analysis_node_id": analysis_node_id,
                "resolved_analysis_node_name": company_by_id.get(analysis_node_id, company)["canonical_name"],
                "method": "llm",
                "confidence": "medium",
                "reason": str(out.get("reason") or ""),
            }
        elif decision == "candidate_new_entity":
            provisional = provisional_by_id.setdefault(stable_hash("tmp", base["normalized_value"] or base["split_value"]), _build_provisional_entity(base))
            row = {
                **base,
                "resolution_status": "candidate_new_entity",
                "resolved_entity_id": provisional["company_id"],
                "resolved_entity_name": provisional["canonical_name"],
                "resolved_analysis_node_id": provisional["company_id"],
                "resolved_analysis_node_name": provisional["canonical_name"],
                "method": "llm",
                "confidence": "low",
                "reason": str(out.get("reason") or ""),
            }
            review_rows.append({**base, "review_type": "candidate_new_entity", "llm_output": out, "candidate_rows": request["candidates"]})
        elif decision == "not_entity":
            row = {
                **base,
                "resolution_status": "not_entity",
                "resolved_entity_id": None,
                "resolved_entity_name": None,
                "resolved_analysis_node_id": None,
                "resolved_analysis_node_name": None,
                "method": "llm",
                "confidence": "medium",
                "reason": str(out.get("reason") or ""),
            }
        else:
            row = _default_final_resolution(base, provisional_by_id)
            row["method"] = "llm_force_final"
            row["reason"] = str(out.get("reason") or row["reason"])
            review_rows.append({**base, "review_type": "forced_final_resolution", "llm_output": out, "candidate_rows": request["candidates"], "final_row": row})

        resolutions.append(row)
        mention_memory_rows.append(
            {
                "memory_id": stable_hash("cmem", base["split_value"]),
                "raw_mention": base["split_value"],
                "normalized_mention": base["normalized_value"],
                "resolution_status": row["resolution_status"],
                "linked_entity_id": row["resolved_entity_id"],
                "linked_analysis_node_id": row["resolved_analysis_node_id"],
                "seen_count": base["frequency"],
            }
        )

    resolutions.sort(key=lambda row: (str(row["role"]), str(row["raw_value"]), str(row["split_value"])))
    provisional_entities = sorted(provisional_by_id.values(), key=lambda row: str(row["company_id"]))
    mention_memory_rows.sort(key=lambda row: (str(row["raw_mention"]), str(row["memory_id"])))
    return resolutions, review_rows, provisional_entities, mention_memory_rows
