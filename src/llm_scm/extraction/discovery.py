from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple


@dataclass(slots=True)
class DiscoveredDocument:
    doc_key: str
    doc_id: str
    pdf_path: str
    mineru_dir: str
    full_md_path: str
    source_dir_name: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _sanitize_name(value: str) -> str:
    cleaned = re.sub(r"[\\/:*?\"<>|]", "_", value.strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned.strip("._") or "document"


def _build_doc_key(pdf_path: Path, source_dir_name: str, used_keys: set[str]) -> str:
    base_name = _sanitize_name(pdf_path.stem)
    source_tail = _sanitize_name(source_dir_name[-8:])
    candidate = base_name
    if candidate in used_keys:
        candidate = f"{base_name}__{source_tail}"

    suffix = 2
    while candidate in used_keys:
        candidate = f"{base_name}__{suffix:02d}"
        suffix += 1

    used_keys.add(candidate)
    return candidate


def _pick_pdf_path(doc_dir: Path) -> Tuple[Path | None, str | None]:
    origin_pdfs = sorted(doc_dir.glob("*_origin.pdf"))
    if len(origin_pdfs) == 1:
        return origin_pdfs[0], None
    if len(origin_pdfs) > 1:
        return None, "multiple_origin_pdfs"

    all_pdfs = sorted(doc_dir.glob("*.pdf"))
    if len(all_pdfs) == 1:
        return all_pdfs[0], None
    if len(all_pdfs) > 1:
        return None, "multiple_pdfs_without_unique_origin"
    return None, "missing_pdf"


def discover_documents(
    input_root: str,
    include_keywords: List[str] | None = None,
    limit: int | None = None,
) -> Tuple[List[DiscoveredDocument], List[Dict[str, Any]]]:
    root = Path(input_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"input root not found: {root}")

    include_norm = [item.strip().lower() for item in (include_keywords or []) if item.strip()]
    ready_docs: List[DiscoveredDocument] = []
    invalid_rows: List[Dict[str, Any]] = []
    used_keys: set[str] = set()

    for doc_dir in sorted(root.iterdir(), key=lambda p: p.name):
        if not doc_dir.is_dir():
            continue

        source_dir_name = doc_dir.name
        match_text = source_dir_name.lower()
        if include_norm and not any(keyword in match_text for keyword in include_norm):
            continue

        full_md_path = doc_dir / "full.md"
        if not full_md_path.exists():
            invalid_rows.append(
                {
                    "doc_key": source_dir_name,
                    "doc_id": None,
                    "pdf_path": None,
                    "source_dir_name": source_dir_name,
                    "mineru_dir": str(doc_dir),
                    "full_md_path": str(full_md_path),
                    "status": "invalid_input",
                    "error": "missing_full_md",
                }
            )
            continue

        pdf_path, pdf_error = _pick_pdf_path(doc_dir)
        if pdf_path is None:
            invalid_rows.append(
                {
                    "doc_key": source_dir_name,
                    "doc_id": None,
                    "pdf_path": None,
                    "source_dir_name": source_dir_name,
                    "mineru_dir": str(doc_dir),
                    "full_md_path": str(full_md_path),
                    "status": "invalid_input",
                    "error": pdf_error,
                }
            )
            continue

        doc_key = _build_doc_key(pdf_path=pdf_path, source_dir_name=source_dir_name, used_keys=used_keys)
        ready_docs.append(
            DiscoveredDocument(
                doc_key=doc_key,
                doc_id=pdf_path.stem,
                pdf_path=str(pdf_path.resolve()),
                mineru_dir=str(doc_dir.resolve()),
                full_md_path=str(full_md_path.resolve()),
                source_dir_name=source_dir_name,
            )
        )

        if limit is not None and len(ready_docs) >= limit:
            break

    return ready_docs, invalid_rows
