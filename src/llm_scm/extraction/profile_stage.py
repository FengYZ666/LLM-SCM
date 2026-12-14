from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

from llm_scm.common.io_utils import load_prompt, parse_json_loose


_KEYWORDS = [
    "发行人",
    "公司名称",
    "中文名称",
    "股票简称",
    "证券简称",
    "主营业务",
    "主要从事",
    "公司简介",
    "以下简称",
]


def _is_retryable_error(err: Exception) -> bool:
    text = str(err).lower()
    patterns = [
        "429",
        "rate limit",
        "too many requests",
        "timeout",
        "timed out",
        "connection error",
        "temporarily unavailable",
        "service unavailable",
        "502",
        "503",
        "504",
    ]
    return any(p in text for p in patterns)


def _call_llm_with_retry(
    client: object,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: Optional[int],
    retry_once: bool,
    max_retries: int,
) -> Tuple[str, Dict[str, int]]:
    tries = max(2 if retry_once else 1, max_retries)
    last_err: Exception | None = None
    for _ in range(tries):
        try:
            return client.chat_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as e:  # noqa: BLE001
            last_err = e
            if not _is_retryable_error(e):
                time.sleep(0.4)
    raise RuntimeError(str(last_err) if last_err else "document_profile_llm_failed")


def _compact_text(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def build_profile_context(
    full_text: str,
    head_chars: int = 8000,
    snippet_window_chars: int = 500,
    max_snippets: int = 10,
) -> str:
    text = _compact_text(full_text)
    sections: List[str] = []
    head = text[:head_chars].strip()
    if head:
        sections.append(f"<head_excerpt>\n{head}\n</head_excerpt>")

    spans: List[Tuple[int, int, str]] = []
    lowered = text.lower()
    for keyword in _KEYWORDS:
        start_pos = 0
        hit_count = 0
        keyword_lower = keyword.lower()
        while hit_count < 2:
            idx = lowered.find(keyword_lower, start_pos)
            if idx < 0:
                break
            left = max(0, idx - snippet_window_chars)
            right = min(len(text), idx + len(keyword) + snippet_window_chars)
            spans.append((left, right, keyword))
            start_pos = idx + len(keyword)
            hit_count += 1

    spans.sort(key=lambda x: x[0])
    merged: List[Tuple[int, int, List[str]]] = []
    for left, right, keyword in spans:
        if not merged or left > merged[-1][1]:
            merged.append((left, right, [keyword]))
        else:
            prev_left, prev_right, prev_keywords = merged[-1]
            merged[-1] = (prev_left, max(prev_right, right), prev_keywords + [keyword])

    for left, right, keywords in merged[:max_snippets]:
        snippet = text[left:right].strip()
        if snippet:
            sections.append(
                f"<keyword_snippet keywords=\"{','.join(sorted(set(keywords)))}\">\n"
                f"{snippet}\n"
                "</keyword_snippet>"
            )

    return "\n\n".join(sections)


def _normalize_list(value: Any, max_items: int = 8) -> List[str]:
    items: List[str] = []
    if isinstance(value, list):
        source = value
    elif isinstance(value, str):
        source = re.split(r"[、,，;/；\n]+", value)
    else:
        source = []

    for item in source:
        text = str(item).strip()
        if text and text not in items:
            items.append(text)
        if len(items) >= max_items:
            break
    return items


def _parse_document_year(value: Any) -> Optional[int]:
    if isinstance(value, int):
        return value if 1900 <= value <= 2100 else None
    if isinstance(value, float) and value.is_integer():
        year = int(value)
        return year if 1900 <= year <= 2100 else None
    text = str(value or "").strip()
    if not text:
        return None
    match = re.search(r"(19|20)\d{2}", text)
    if not match:
        return None
    year = int(match.group(0))
    return year if 1900 <= year <= 2100 else None


def normalize_document_profile(parsed: Dict[str, Any]) -> Dict[str, Any]:
    subject_company_name = str(parsed.get("subject_company_name") or "").strip() or None
    subject_company_short_name = str(parsed.get("subject_company_short_name") or "").strip() or None
    aliases = _normalize_list(parsed.get("subject_aliases"))
    if subject_company_name and subject_company_name not in aliases:
        aliases.insert(0, subject_company_name)
    if subject_company_short_name and subject_company_short_name not in aliases:
        aliases.append(subject_company_short_name)

    document_title = str(parsed.get("document_title") or "").strip() or None
    document_year = _parse_document_year(parsed.get("document_year"))
    document_type = str(parsed.get("document_type") or "unknown").strip() or "unknown"
    document_summary = str(parsed.get("document_summary") or "").strip() or None
    main_businesses = _normalize_list(parsed.get("main_businesses"))

    conf_raw = parsed.get("profile_confidence")
    try:
        profile_confidence = float(conf_raw)
    except Exception:  # noqa: BLE001
        profile_confidence = 0.0
    profile_confidence = max(0.0, min(1.0, profile_confidence))

    evidence_obj = parsed.get("evidence")
    if not isinstance(evidence_obj, dict):
        evidence_obj = {}

    return {
        "subject_company_name": subject_company_name,
        "subject_company_short_name": subject_company_short_name,
        "subject_aliases": aliases,
        "document_title": document_title,
        "document_year": document_year,
        "document_type": document_type,
        "document_summary": document_summary,
        "main_businesses": main_businesses,
        "profile_confidence": profile_confidence,
        "evidence": {
            "title_evidence": str(evidence_obj.get("title_evidence") or "").strip() or None,
            "company_evidence": str(evidence_obj.get("company_evidence") or "").strip() or None,
            "business_evidence": str(evidence_obj.get("business_evidence") or "").strip() or None,
        },
    }


def format_document_profile_for_prompt(profile: Dict[str, Any]) -> str:
    alias_text = ", ".join(profile.get("subject_aliases") or []) or "null"
    businesses = profile.get("main_businesses") or []
    business_text = ", ".join(businesses) if businesses else "null"
    return "\n".join(
        [
            f"subject_company_name: {profile.get('subject_company_name') or 'null'}",
            f"subject_company_short_name: {profile.get('subject_company_short_name') or 'null'}",
            f"subject_aliases: {alias_text}",
            f"document_title: {profile.get('document_title') or 'null'}",
            f"document_year: {profile.get('document_year') if profile.get('document_year') is not None else 'null'}",
            f"document_type: {profile.get('document_type') or 'unknown'}",
            f"document_summary: {profile.get('document_summary') or 'null'}",
            f"main_businesses: {business_text}",
            f"profile_confidence: {profile.get('profile_confidence', 0.0):.2f}",
        ]
    )


def run_document_profile_stage(
    full_text: str,
    prompt_path: str,
    client: object,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    retry_once: bool = True,
    max_retries: int = 4,
) -> Tuple[Dict[str, Any], str, bool, Dict[str, int], List[str]]:
    system_prompt = load_prompt(prompt_path)
    profile_context = build_profile_context(full_text)
    user_prompt = (
        "请基于以下文档片段，识别这篇文档的主体公司、文档类型和主营信息，并输出 JSON。\n\n"
        f"{profile_context}"
    )
    errors: List[str] = []
    try:
        raw, usage = _call_llm_with_retry(
            client=client,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            retry_once=retry_once,
            max_retries=max_retries,
        )
    except Exception as e:  # noqa: BLE001
        errors.append(f"document_profile_stage_failed: {e}")
        return normalize_document_profile({}), "", False, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, errors

    parsed, parsed_ok = parse_json_loose(raw)
    profile = normalize_document_profile(parsed if isinstance(parsed, dict) else {})
    if not profile.get("subject_company_name"):
        parsed_ok = False
        errors.append("document_profile_missing_subject_company_name")
    return profile, raw, parsed_ok, usage, errors
