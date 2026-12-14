from __future__ import annotations

import re
from typing import List, Optional, Tuple

from llm_scm.common.schemas import ChunkRecord


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}")


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    word_count = len(_WORD_RE.findall(text))
    remain_chars = max(0, len(text) - cjk_count)
    return max(1, int(cjk_count + word_count * 1.3 + remain_chars * 0.25))


def _extract_paragraphs(text: str) -> List[Tuple[int, int, str]]:
    paragraphs: List[Tuple[int, int, str]] = []
    text_len = len(text)
    start = 0

    for match in _PARAGRAPH_SPLIT_RE.finditer(text):
        end = match.start()
        para = text[start:end].strip()
        if para:
            paragraphs.append((start, end, para))
        start = match.end()

    if start < text_len:
        para = text[start:text_len].strip()
        if para:
            paragraphs.append((start, text_len, para))

    return paragraphs


def _build_chunk_record(
    doc_id: str,
    chunk_index: int,
    items: List[Tuple[int, int, str]],
) -> ChunkRecord:
    char_start = items[0][0]
    char_end = items[-1][1]
    content = "\n\n".join(item[2] for item in items)
    return ChunkRecord(
        chunk_id=f"c{chunk_index + 1:06d}",
        doc_id=doc_id,
        chunk_index=chunk_index,
        char_start=char_start,
        char_end=char_end,
        content=content,
        content_length=len(content),
        token_estimate=estimate_tokens(content),
    )


def build_chunks(
    text: str,
    doc_id: str,
    target_chars: int = 8000,
    overlap_chars: int = 800,
) -> List[ChunkRecord]:
    if target_chars <= 0:
        raise ValueError("target_chars must be > 0")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must be >= 0")
    if overlap_chars >= target_chars:
        raise ValueError("overlap_chars must be smaller than target_chars")

    if not text:
        return []

    paragraphs = _extract_paragraphs(text)
    if not paragraphs:
        return []

    chunks: List[ChunkRecord] = []
    chunk_index = 0
    current_items: List[Tuple[int, int, str]] = []
    current_len = 0

    def flush_current() -> None:
        nonlocal current_items, current_len, chunk_index
        if not current_items:
            return
        chunks.append(_build_chunk_record(doc_id=doc_id, chunk_index=chunk_index, items=current_items))
        chunk_index += 1

        if overlap_chars <= 0:
            current_items = []
            current_len = 0
            return

        overlap_items: List[Tuple[int, int, str]] = []
        overlap_len = 0
        for item in reversed(current_items):
            item_len = len(item[2])
            if overlap_items and overlap_len + item_len > overlap_chars:
                break
            overlap_items.append(item)
            overlap_len += item_len
            if overlap_len >= overlap_chars:
                break
        overlap_items.reverse()
        current_items = overlap_items
        current_len = sum(len(item[2]) for item in current_items)

    for item in paragraphs:
        item_len = len(item[2])
        projected_len = current_len + item_len + (2 if current_items else 0)
        if current_items and projected_len > target_chars:
            flush_current()
            projected_len = current_len + item_len + (2 if current_items else 0)

        if not current_items or projected_len <= target_chars:
            current_items.append(item)
            current_len = projected_len
        else:
            # Oversized single paragraph/table: keep it as one chunk intact.
            current_items = [item]
            current_len = item_len
            flush_current()
            current_items = []
            current_len = 0

    if current_items:
        flush_current()

    return chunks


def split_chunk_record(chunk: ChunkRecord) -> Optional[Tuple[ChunkRecord, ChunkRecord]]:
    paragraphs = _extract_paragraphs(chunk.content)
    if len(paragraphs) < 2:
        return None

    target_left = max(1, chunk.content_length // 2)
    left_items: List[Tuple[int, int, str]] = []
    right_items: List[Tuple[int, int, str]] = []
    left_len = 0

    for item in paragraphs:
        item_len = len(item[2]) + (2 if left_items else 0)
        if left_items and left_len + item_len > target_left:
            right_items.append(item)
        else:
            left_items.append(item)
            left_len += item_len

    if not left_items or not right_items:
        pivot = len(paragraphs) // 2
        left_items = paragraphs[:pivot]
        right_items = paragraphs[pivot:]

    if not left_items or not right_items:
        return None

    left_content = "\n\n".join(item[2] for item in left_items)
    right_content = "\n\n".join(item[2] for item in right_items)
    left = ChunkRecord(
        chunk_id=f"{chunk.chunk_id}.a",
        doc_id=chunk.doc_id,
        chunk_index=chunk.chunk_index,
        char_start=chunk.char_start,
        char_end=chunk.char_start + len(left_content),
        content=left_content,
        content_length=len(left_content),
        token_estimate=estimate_tokens(left_content),
    )
    right = ChunkRecord(
        chunk_id=f"{chunk.chunk_id}.b",
        doc_id=chunk.doc_id,
        chunk_index=chunk.chunk_index,
        char_start=left.char_end,
        char_end=chunk.char_end,
        content=right_content,
        content_length=len(right_content),
        token_estimate=estimate_tokens(right_content),
    )
    return left, right
