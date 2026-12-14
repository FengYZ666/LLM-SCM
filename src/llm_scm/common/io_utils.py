from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, Iterable, List
from zoneinfo import ZoneInfo


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def now_run_id(timezone_name: str = "Asia/Shanghai") -> str:
    return datetime.now(ZoneInfo(timezone_name)).strftime("%Y%m%d_%H%M%S")


def write_json(path: str, data: Dict[str, Any]) -> None:
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, records: Iterable[Dict[str, Any]]) -> None:
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def clean_model_json_text(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```json"):
        text = text[7:].strip()
    if text.startswith("```"):
        text = text[3:].strip()
    if text.endswith("```"):
        text = text[:-3].strip()
    return text


def parse_json_loose(raw_text: str) -> tuple[Dict[str, Any], bool]:
    text = clean_model_json_text(raw_text)
    try:
        return json.loads(text), True
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1]), True
            except json.JSONDecodeError:
                return {}, False
        return {}, False


def summarize_token_usage(rows: List[Dict[str, int]]) -> Dict[str, int]:
    total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for usage in rows:
        total["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
        total["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
        total["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
    return total
