from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from llm_scm.common.io_utils import ensure_dir, now_run_id, parse_json_loose, write_json, write_jsonl


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl_sorted(path: str | Path, rows: Iterable[Dict[str, Any]], sort_key: str) -> None:
    materialized = list(rows)
    materialized.sort(key=lambda row: (str(row.get(sort_key, "")), str(row)))
    write_jsonl(str(path), materialized)


__all__ = [
    "ensure_dir",
    "load_json",
    "load_jsonl",
    "now_run_id",
    "parse_json_loose",
    "write_json",
    "write_jsonl",
    "write_jsonl_sorted",
]
