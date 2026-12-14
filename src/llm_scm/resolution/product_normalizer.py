from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Dict, List, Tuple

from llm_scm.resolution.llm_resolver import LLMResolver
from llm_scm.common.normalize_text import (
    classify_product_mention,
    clean_product_display_name,
    normalize_product_name,
    split_multi_product_mention,
    stable_hash,
)


def _score_candidate(raw_norm: str, candidate_norm: str) -> float:
    if not raw_norm or not candidate_norm:
        return 0.0
    if raw_norm == candidate_norm:
        return 1.0
    if len(raw_norm) >= 2 and len(candidate_norm) >= 2 and (raw_norm in candidate_norm or candidate_norm in raw_norm):
        return min(len(raw_norm), len(candidate_norm)) / max(len(raw_norm), len(candidate_norm))
    return SequenceMatcher(a=raw_norm, b=candidate_norm).ratio()


def _candidate_rows(raw_value: str, taxonomy_rows: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
    raw_norm = normalize_product_name(raw_value)
    scored: List[Tuple[Dict[str, Any], float]] = []
    for row in taxonomy_rows:
        best = 0.0
        for alias in row.get("aliases", []):
            best = max(best, _score_candidate(raw_norm, normalize_product_name(alias)))
        if best >= 0.5:
            scored.append((row, best))
    scored.sort(key=lambda item: item[1], reverse=True)
    out: List[Dict[str, Any]] = []
    for row, score in scored[:top_k]:
        out.append(
            {
                "product_leaf_id": row["product_id"],
                "level1": row["level1"],
                "level2": row["level2"],
                "scope": row.get("scope", "lithium_core"),
                "aliases": row.get("aliases", []),
                "score": round(score, 4),
            }
        )
    return out


def _level1_id(level1_name: str) -> str:
    return f"lvl1_{normalize_product_name(level1_name)}"


def _build_level1_candidates(taxonomy_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    names = sorted({str(row["level1"]) for row in taxonomy_rows if str(row.get("level1")) and str(row.get("level1")) != "其他"})
    names.append("其他锂电相关")
    return [{"level1_id": _level1_id(name), "level1_name": name} for name in names]


def _safe_exact_level2_hit(split_value: str, normalized: str, alias_exact: Dict[str, str], alias_norm: Dict[str, str], leaf_by_id: Dict[str, Dict[str, Any]]) -> str | None:
    exact_hit = alias_exact.get(split_value)
    if exact_hit:
        return exact_hit
    norm_hit = alias_norm.get(normalized)
    if not norm_hit:
        return None
    leaf = leaf_by_id[str(norm_hit)]
    canonical_norm = normalize_product_name(str(leaf.get("canonical_name") or ""))
    if normalized == canonical_norm:
        return norm_hit
    return None


def resolve_product_mentions(
    product_mentions: List[Dict[str, Any]],
    taxonomy_rows: List[Dict[str, Any]],
    llm_resolver: LLMResolver | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    leaf_by_id = {str(row["product_id"]): row for row in taxonomy_rows}
    level1_candidates = _build_level1_candidates(taxonomy_rows)
    all_level2_candidates = [
        {
            "product_leaf_id": row["product_id"],
            "level1": row["level1"],
            "level2": row["level2"],
            "scope": row.get("scope", "lithium_core"),
            "aliases": row.get("aliases", []),
            "score": 1.0,
        }
        for row in taxonomy_rows
        if str(row.get("scope") or "") != "other"
    ]
    valid_level1_ids = {row["level1_id"] for row in level1_candidates}
    alias_exact: Dict[str, str] = {}
    alias_norm: Dict[str, str] = {}
    for row in taxonomy_rows:
        for alias in row.get("aliases", []):
            alias_exact[clean_product_display_name(alias)] = str(row["product_id"])
            alias_norm[normalize_product_name(alias)] = str(row["product_id"])

    resolutions: List[Dict[str, Any]] = []
    review_rows: List[Dict[str, Any]] = []
    pending_requests: List[Dict[str, Any]] = []
    pending_meta: Dict[str, Dict[str, Any]] = {}

    for mention in product_mentions:
        raw_value = clean_product_display_name(str(mention["raw_value"]))
        mention_type = classify_product_mention(raw_value)
        split_values = split_multi_product_mention(raw_value) if mention_type == "multi_product" else [raw_value]

        for split_value in split_values:
            normalized = normalize_product_name(split_value)
            request_id = stable_hash("prq", mention["mention_id"], split_value)
            base = {
                "resolution_id": stable_hash("pres", mention["mention_id"], split_value),
                "mention_id": mention["mention_id"],
                "raw_value": mention["raw_value"],
                "split_value": split_value,
                "normalized_value": normalized,
                "mention_type": mention_type,
                "frequency": mention["frequency"],
                "document_ids": mention["document_ids"],
                "examples": mention["examples"],
            }

            leaf_id = _safe_exact_level2_hit(split_value, normalized, alias_exact, alias_norm, leaf_by_id)
            if leaf_id:
                leaf = leaf_by_id[str(leaf_id)]
                resolutions.append(
                    {
                        **base,
                        "resolution_status": "matched_level2",
                        "resolved_product_leaf_id": leaf["product_id"],
                        "resolved_level1_id": _level1_id(str(leaf["level1"])),
                        "resolved_level1": leaf["level1"],
                        "resolved_level2": leaf["level2"],
                        "scope": leaf.get("scope", "lithium_core"),
                        "method": "rule_exact",
                        "confidence": "high",
                        "reason": "exact_level2_match",
                    }
                )
                continue

            candidates = _candidate_rows(split_value, taxonomy_rows, top_k=8)
            if llm_resolver is not None and llm_resolver.enabled:
                pending_requests.append(
                    {
                        "request_id": request_id,
                        "raw_value": split_value,
                        "mention_type": mention_type,
                        "relation_examples": mention.get("relation_examples") or [],
                        "level1_candidates": level1_candidates,
                        "level2_candidates": all_level2_candidates,
                    }
                )
                pending_meta[request_id] = base
                continue

            resolutions.append(
                {
                    **base,
                    "resolution_status": "out_of_scope",
                    "resolved_product_leaf_id": None,
                    "resolved_level1_id": None,
                    "resolved_level1": None,
                    "resolved_level2": None,
                    "scope": "out_of_scope",
                    "method": "rule_out_of_scope",
                    "confidence": "low",
                    "reason": "no_exact_match_and_llm_disabled",
                }
            )
            review_rows.append({**base, "review_type": "llm_disabled_out_of_scope", "candidate_rows": candidates})

    llm_results = llm_resolver.resolve_many(pending_requests, entity_type="product") if llm_resolver is not None else {}
    for request in pending_requests:
        request_id = str(request["request_id"])
        base = pending_meta[request_id]
        out = llm_results.get(request_id, {})
        decision = str(out.get("resolution_level") or "")
        selected_leaf_id = out.get("selected_level2_id")
        selected_level1_id = out.get("selected_level1_id")
        if decision == "level2" and selected_leaf_id in leaf_by_id:
            leaf = leaf_by_id[str(selected_leaf_id)]
            resolutions.append(
                {
                    **base,
                    "resolution_status": "matched_level2",
                    "resolved_product_leaf_id": leaf["product_id"],
                    "resolved_level1_id": _level1_id(str(leaf["level1"])),
                    "resolved_level1": leaf["level1"],
                    "resolved_level2": leaf["level2"],
                    "scope": leaf.get("scope", "lithium_core"),
                    "method": "llm",
                    "confidence": "medium",
                    "reason": "llm_level2",
                }
            )
        elif decision == "level1" and selected_level1_id in valid_level1_ids:
            selected_level1_name = next(row["level1_name"] for row in level1_candidates if row["level1_id"] == selected_level1_id)
            resolutions.append(
                {
                    **base,
                    "resolution_status": "matched_level1",
                    "resolved_product_leaf_id": None,
                    "resolved_level1_id": selected_level1_id,
                    "resolved_level1": selected_level1_name,
                    "resolved_level2": None,
                    "scope": "lithium_core" if selected_level1_name != "其他锂电相关" else "lithium_related",
                    "method": "llm",
                    "confidence": "medium",
                    "reason": "llm_level1",
                }
            )
        elif decision == "lithium_other":
            resolutions.append(
                {
                    **base,
                    "resolution_status": "lithium_other",
                    "resolved_product_leaf_id": None,
                    "resolved_level1_id": _level1_id("其他锂电相关"),
                    "resolved_level1": "其他锂电相关",
                    "resolved_level2": None,
                    "scope": "lithium_related",
                    "method": "llm",
                    "confidence": "medium",
                    "reason": "llm_lithium_other",
                }
            )
        elif decision in {"out_of_scope", "not_product", "need_review"}:
            resolutions.append(
                {
                    **base,
                    "resolution_status": "out_of_scope",
                    "resolved_product_leaf_id": None,
                    "resolved_level1_id": None,
                    "resolved_level1": None,
                    "resolved_level2": None,
                    "scope": "out_of_scope",
                    "method": "llm",
                    "confidence": "medium",
                    "reason": f"llm_{decision}_mapped_to_out_of_scope",
                }
            )
        else:
            resolutions.append(
                {
                    **base,
                    "resolution_status": "out_of_scope",
                    "resolved_product_leaf_id": None,
                    "resolved_level1_id": None,
                    "resolved_level1": None,
                    "resolved_level2": None,
                    "scope": "out_of_scope",
                    "method": "llm",
                    "confidence": "low",
                    "reason": "llm_invalid_output_mapped_to_out_of_scope",
                }
            )
            review_rows.append({**base, "review_type": "invalid_llm_output_mapped_to_out_of_scope", "llm_output": out, "candidate_rows": request["level2_candidates"]})

    resolutions.sort(key=lambda row: (str(row["raw_value"]), str(row["split_value"])))
    return resolutions, review_rows
