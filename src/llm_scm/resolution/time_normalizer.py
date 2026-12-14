from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from llm_scm.resolution.llm_resolver import LLMResolver
from llm_scm.common.normalize_text import stable_hash


_YEAR_RE = re.compile(r"(?:19|20)\d{2}")
_EXPLICIT_RANGE_PATTERNS = [
    re.compile(
        r"(?P<y1>(?:19|20)\d{2})年(?:\d{1,2}月)?\s*(?:至|到|-|—|–|~|～)\s*(?P<y2>(?:19|20)\d{2})年(?:\d{1,2}月)?"
    ),
    re.compile(r"(?P<y1>(?:19|20)\d{2})年度?\s*(?:至|到|-|—|–|~|～)\s*(?P<y2>(?:19|20)\d{2})年度?"),
    re.compile(r"(?P<y1>(?:19|20)\d{2})\s*(?:至|到|-|—|–|~|～)\s*(?P<y2>(?:19|20)\d{2})(?:年|年度)?"),
]
_RELATIVE_HINT_RE = re.compile(r"报告期|至今|以来|近年来|长期以来|过去几年|近几年|最近几年|初期|早期")
_HEAD_YEAR_PATTERNS = [
    re.compile(r"招股说明书签署日期[^0-9]{0,20}((?:19|20)\d{2})年"),
    re.compile(r"发行日期[^0-9]{0,20}((?:19|20)\d{2})年"),
    re.compile(r"((?:19|20)\d{2})年\d{1,2}月\d{1,2}日"),
]


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except Exception:  # noqa: BLE001
        return None


def _extract_year_from_text(text: str) -> int | None:
    for pattern in _HEAD_YEAR_PATTERNS:
        match = pattern.search(text)
        if match:
            return int(match.group(1))
    years = [int(item.group(0)) for item in _YEAR_RE.finditer(text[:8000])]
    if years:
        return max(years)
    return None


def extract_prospectus_year(document_row: Dict[str, Any]) -> int | None:
    profile = document_row.get("document_profile") or {}
    profile_year = _safe_int(profile.get("document_year"))
    if profile_year is not None:
        return profile_year

    source_dir_name = str(document_row.get("source_dir_name") or "")
    pdf_path = str(document_row.get("pdf_path") or "")
    for text in [source_dir_name, Path(pdf_path).name]:
        match = re.search(r"((?:19|20)\d{2})-\d{2}-\d{2}", text)
        if match:
            return int(match.group(1))

    outputs = document_row.get("outputs") or {}
    full_text_path = outputs.get("full_text_md")
    if full_text_path:
        path = Path(str(full_text_path))
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                head = f.read(10000)
            return _extract_year_from_text(head)
    return None


def build_document_time_context(document_row: Dict[str, Any]) -> Dict[str, Any]:
    profile = document_row.get("document_profile") or {}
    document_type = str(profile.get("document_type") or "")
    prospectus_year = extract_prospectus_year(document_row) if document_type == "招股书" else None
    report_start = prospectus_year - 3 if prospectus_year is not None else None
    report_end = prospectus_year - 1 if prospectus_year is not None else None
    return {
        "doc_key": document_row.get("doc_key"),
        "document_type": document_type or None,
        "prospectus_year": prospectus_year,
        "report_period_start_year": report_start,
        "report_period_end_year": report_end,
    }


def build_document_time_contexts(documents: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(doc.get("doc_key")): build_document_time_context(doc) for doc in documents}


def parse_explicit_time_range(raw_value: str) -> Tuple[int | None, int | None] | None:
    text = str(raw_value or "").strip()
    if not text:
        return None

    for pattern in _EXPLICIT_RANGE_PATTERNS:
        match = pattern.search(text)
        if match:
            y1 = int(match.group("y1"))
            y2 = int(match.group("y2"))
            return (min(y1, y2), max(y1, y2))

    if _RELATIVE_HINT_RE.search(text):
        return None

    years = sorted({_safe_int(item.group(0)) for item in _YEAR_RE.finditer(text)})
    years = [year for year in years if year is not None]
    if len(years) >= 2 and re.fullmatch(r"[\d年年月度、,\s\-—–~～至到\.]+", text):
        return (years[0], years[-1])
    if len(years) == 1:
        return (years[0], years[0])
    return None


def _build_unknown_time(raw_value: str | None) -> Dict[str, Any]:
    return {
        "time_raw": raw_value or None,
        "time_start_year": None,
        "time_end_year": None,
        "time_status": "unknown" if raw_value else "missing",
    }


def normalize_relationship_times(
    relationships: List[Dict[str, Any]],
    doc_time_contexts: Dict[str, Dict[str, Any]],
    llm_resolver: LLMResolver | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    normalized_rows: List[Dict[str, Any]] = []
    time_resolution_rows: List[Dict[str, Any]] = []
    time_review_rows: List[Dict[str, Any]] = []

    pending_requests: Dict[str, Dict[str, Any]] = {}
    pending_indices: Dict[str, List[int]] = {}

    for idx, row in enumerate(relationships):
        raw_value = str(row.get("time") if row.get("time") not in (None, "") else row.get("time_period") or "").strip()
        doc_context = doc_time_contexts.get(str(row.get("doc_key")), {})

        if not raw_value:
            normalized_rows.append({**row, **_build_unknown_time(None)})
            continue

        explicit = parse_explicit_time_range(raw_value)
        if explicit is not None:
            start_year, end_year = explicit
            normalized_rows.append(
                {
                    **row,
                    "time_raw": raw_value,
                    "time_start_year": start_year,
                    "time_end_year": end_year,
                    "time_status": "explicit",
                }
            )
            time_resolution_rows.append(
                {
                    "resolution_id": stable_hash("tres", str(row.get("doc_key")), raw_value, start_year, end_year, "explicit"),
                    "doc_key": row.get("doc_key"),
                    "time_raw": raw_value,
                    "time_start_year": start_year,
                    "time_end_year": end_year,
                    "time_status": "explicit",
                    "method": "regex",
                    "prospectus_year": doc_context.get("prospectus_year"),
                }
            )
            continue

        request_id = stable_hash(
            "trq",
            raw_value,
            doc_context.get("prospectus_year"),
            doc_context.get("report_period_start_year"),
            doc_context.get("report_period_end_year"),
        )
        pending_requests.setdefault(
            request_id,
            {
                "request_id": request_id,
                "raw_value": raw_value,
                "prospectus_year": doc_context.get("prospectus_year"),
                "report_period_start_year": doc_context.get("report_period_start_year"),
                "report_period_end_year": doc_context.get("report_period_end_year"),
                "document_type": doc_context.get("document_type"),
            },
        )
        pending_indices.setdefault(request_id, []).append(idx)
        normalized_rows.append(dict(row))

    llm_results = llm_resolver.resolve_many(list(pending_requests.values()), entity_type="time") if llm_resolver is not None else {}

    for request_id, request in pending_requests.items():
        out = llm_results.get(request_id, {})
        category = str(out.get("category") or "").strip().upper()
        start_year = _safe_int(out.get("time_start_year"))
        end_year = _safe_int(out.get("time_end_year"))
        if category == "A" and start_year is not None and end_year is not None:
            status = "explicit"
            method = "llm"
        elif category in {"B", "C"} and start_year is not None and end_year is not None:
            status = "inferred"
            method = "llm"
        else:
            status = "unknown"
            start_year = None
            end_year = None
            method = "llm" if out else "unresolved"

        time_payload = {
            "time_raw": request["raw_value"],
            "time_start_year": start_year,
            "time_end_year": end_year,
            "time_status": status,
        }
        for idx in pending_indices.get(request_id, []):
            normalized_rows[idx] = {**normalized_rows[idx], **time_payload}

        time_resolution_rows.append(
            {
                "resolution_id": stable_hash("tres", request_id, status, start_year, end_year),
                "time_raw": request["raw_value"],
                "time_start_year": start_year,
                "time_end_year": end_year,
                "time_status": status,
                "method": method,
                "prospectus_year": request.get("prospectus_year"),
                "report_period_start_year": request.get("report_period_start_year"),
                "report_period_end_year": request.get("report_period_end_year"),
                "llm_output": out,
            }
        )
        if status == "unknown":
            time_review_rows.append(
                {
                    "time_raw": request["raw_value"],
                    "prospectus_year": request.get("prospectus_year"),
                    "report_period_start_year": request.get("report_period_start_year"),
                    "report_period_end_year": request.get("report_period_end_year"),
                    "llm_output": out,
                }
            )

    return normalized_rows, time_resolution_rows, time_review_rows
