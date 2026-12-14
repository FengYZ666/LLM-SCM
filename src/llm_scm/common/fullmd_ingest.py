from __future__ import annotations

import os
import re

from llm_scm.common.schemas import DocumentRecord


_BLANK_LINE_RE = re.compile(r"\n{3,}")


def infer_document_subject(pdf_path: str) -> str | None:
    base = os.path.splitext(os.path.basename(pdf_path))[0]
    parts = base.split("_")
    for candidate in parts[2:]:
        subject = candidate.split(":", 1)[0].strip()
        if subject:
            return subject
    return None


def load_fullmd_document(pdf_path: str, mineru_dir: str) -> tuple[DocumentRecord, str]:
    pdf_abs = os.path.abspath(pdf_path)
    mineru_abs = os.path.abspath(mineru_dir)
    full_md_path = os.path.join(mineru_abs, "full.md")
    if not os.path.exists(full_md_path):
        raise FileNotFoundError(f"full.md not found: {full_md_path}")

    with open(full_md_path, "r", encoding="utf-8") as f:
        text = f.read()

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    cleaned = _BLANK_LINE_RE.sub("\n\n", cleaned)
    doc_id = os.path.splitext(os.path.basename(pdf_abs))[0]
    record = DocumentRecord(
        doc_id=doc_id,
        pdf_path=pdf_abs,
        mineru_dir=mineru_abs,
        full_md_path=os.path.abspath(full_md_path),
        text_length=len(cleaned),
    )
    return record, cleaned
