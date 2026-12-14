from __future__ import annotations

import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

from llm_scm.common.chunker import split_chunk_record
from llm_scm.common.io_utils import load_prompt, parse_json_loose, summarize_token_usage
from llm_scm.common.schemas import ChunkRecord, FilterResult


def _is_context_overflow_error(err: Exception) -> bool:
    text = str(err).lower()
    patterns = [
        "context",
        "maximum context",
        "prompt too long",
        "token limit",
        "length",
        "输入太长",
        "上下文",
    ]
    return any(p in text for p in patterns)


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


def _backoff_sleep(attempt_idx: int, base_seconds: float, max_seconds: float) -> None:
    exp = min(max_seconds, base_seconds * (2 ** attempt_idx))
    jitter = random.uniform(0, base_seconds)
    time.sleep(min(max_seconds, exp + jitter))


def _call_once_with_retry(
    client: object,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: Optional[int],
    retry_once: bool,
    max_retries: int,
    backoff_base_seconds: float,
    backoff_max_seconds: float,
) -> Tuple[str, Dict[str, int]]:
    tries = max(2 if retry_once else 1, max_retries)
    last_err: Exception | None = None
    for i in range(tries):
        try:
            return client.chat_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as e:  # noqa: BLE001
            last_err = e
            if i == tries - 1:
                raise
            if _is_retryable_error(e):
                _backoff_sleep(i, backoff_base_seconds, backoff_max_seconds)
            else:
                time.sleep(0.4)
    raise RuntimeError(str(last_err) if last_err else "unknown llm error")


def _parse_filter_decision(raw_text: str) -> Tuple[str, float | None, str, bool]:
    obj, ok = parse_json_loose(raw_text)
    decision = str(obj.get("decision", "")).strip().lower()
    if decision in {"yes", "是", "y"}:
        decision_norm = "yes"
    elif decision in {"no", "否", "n"}:
        decision_norm = "no"
    else:
        decision_norm = "unknown"

    conf_val = obj.get("confidence")
    confidence = None
    if isinstance(conf_val, (int, float)):
        confidence = float(conf_val)
    elif isinstance(conf_val, str):
        try:
            confidence = float(conf_val)
        except ValueError:
            confidence = None

    reason = str(obj.get("reason", "")).strip()
    return decision_norm, confidence, reason, ok


def run_filter_stage(
    chunks: List[ChunkRecord],
    prompt_path: str,
    runs: int,
    client: object,
    document_profile_text: str,
    temperature: float,
    max_tokens: Optional[int],
    min_split_chars: int,
    retry_once: bool,
    max_retries: int,
    backoff_base_seconds: float,
    backoff_max_seconds: float,
    concurrency: int,
    verbose: bool,
) -> Tuple[List[List[FilterResult]], List[ChunkRecord], List[str], Dict[str, int], List[Dict[str, int]]]:
    system_prompt = load_prompt(prompt_path)
    errors: List[str] = []
    usage_rows: List[Dict[str, int]] = []
    per_run_usage: List[Dict[str, int]] = []
    all_runs: List[List[FilterResult]] = []

    def process_one(chunk: ChunkRecord, run_no: int) -> Tuple[List[FilterResult], List[str], List[Dict[str, int]]]:
        prompt = (
            "请仅判断以下文本是否包含值得进入后续供应关系抽取的关系信息，输出 JSON。\n"
            f"<document_profile>\n{document_profile_text}\n</document_profile>\n\n"
            f"<chunk id=\"{chunk.chunk_id}\">\n{chunk.content}\n</chunk>"
        )
        try:
            raw, usage = _call_once_with_retry(
                client=client,
                system_prompt=system_prompt,
                user_prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                retry_once=retry_once,
                max_retries=max_retries,
                backoff_base_seconds=backoff_base_seconds,
                backoff_max_seconds=backoff_max_seconds,
            )
            decision, confidence, reason, parsed_ok = _parse_filter_decision(raw)
            return (
                [
                    FilterResult(
                        run_no=run_no,
                        chunk_id=chunk.chunk_id,
                        decision=decision,
                        confidence=confidence,
                        reason=reason,
                        raw_response=raw,
                        parsed_ok=parsed_ok,
                        token_usage=usage,
                        chunk=chunk,
                    )
                ],
                [],
                [usage],
            )
        except Exception as e:  # noqa: BLE001
            if _is_context_overflow_error(e) and chunk.content_length > min_split_chars:
                split_pair = split_chunk_record(chunk)
                if split_pair is not None:
                    left, right = split_pair
                    left_results, left_errs, left_usage = process_one(left, run_no)
                    right_results, right_errs, right_usage = process_one(right, run_no)
                    return left_results + right_results, left_errs + right_errs, left_usage + right_usage
            rec = FilterResult(
                run_no=run_no,
                chunk_id=chunk.chunk_id,
                decision="unknown",
                confidence=None,
                reason=f"llm_error: {e}",
                raw_response="",
                parsed_ok=False,
                token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                chunk=chunk,
            )
            return [rec], [f"filter_run_{run_no}_chunk_{chunk.chunk_id}: {e}"], []

    for run_no in range(1, runs + 1):
        run_results: List[FilterResult] = []
        run_usage_rows: List[Dict[str, int]] = []
        run_errors: List[str] = []
        total = len(chunks)
        processed = 0

        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            futures = [ex.submit(process_one, chunk, run_no) for chunk in chunks]
            for fut in as_completed(futures):
                recs, errs, usages = fut.result()
                run_results.extend(recs)
                run_errors.extend(errs)
                run_usage_rows.extend(usages)
                usage_rows.extend(usages)
                processed += 1
                pct = (processed / total * 100.0) if total else 100.0
                if verbose and recs:
                    print(
                        f"filter run={run_no} chunk={processed}/{total} ({pct:.2f}%) "
                        f"id={recs[0].chunk_id} decision={recs[0].decision}"
                    )
                elif not verbose:
                    print(f"filter run={run_no} chunk={processed}/{total} ({pct:.2f}%)", end="\r")

        errors.extend(run_errors)
        run_results.sort(key=lambda x: x.chunk_id)
        if not verbose:
            print()
        all_runs.append(run_results)
        per_run_usage.append(summarize_token_usage(run_usage_rows))

    yes_union_map: Dict[str, ChunkRecord] = {}
    for run_results in all_runs:
        for rec in run_results:
            if rec.decision == "yes":
                yes_union_map.setdefault(rec.chunk_id, rec.chunk)

    yes_union = list(yes_union_map.values())
    usage_total = summarize_token_usage(usage_rows)
    return all_runs, yes_union, errors, usage_total, per_run_usage
