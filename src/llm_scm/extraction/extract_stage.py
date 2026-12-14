from __future__ import annotations

import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

from llm_scm.common.chunker import split_chunk_record
from llm_scm.common.io_utils import load_prompt, parse_json_loose, summarize_token_usage
from llm_scm.common.schemas import ChunkRecord
from llm_scm.extraction.schemas import ExtractionResult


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


def _call_llm_with_retry(
    stage_name: str,
    chunk_id: str,
    model_alias: str,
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
    for i in range(tries):
        try:
            return client.chat_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            print(
                f"[{stage_name}] chunk={chunk_id} model={model_alias} api_retry={i + 1}/{tries} error={e}",
                flush=True,
            )
            if _is_retryable_error(e):
                _backoff_sleep(i, backoff_base_seconds, backoff_max_seconds)
            else:
                time.sleep(0.4)
    raise RuntimeError("llm retry failed")


def _normalize_relation(rel: Dict[str, object]) -> Dict[str, object]:
    normalized = {
        "supplier": rel.get("supplier"),
        "buyer": rel.get("buyer"),
        "product": rel.get("product"),
        "price": rel.get("price") if rel.get("price") not in (None, "") else rel.get("price_info"),
        "time": rel.get("time") if rel.get("time") not in (None, "") else rel.get("time_period"),
        "volume": rel.get("volume") if rel.get("volume") not in (None, "") else rel.get("volume_info"),
        "evidence": rel.get("evidence"),
    }
    return {key: value for key, value in normalized.items() if value not in (None, "", [], {})}


def _parse_extraction_payload(raw: str) -> Tuple[Dict[str, object], bool]:
    parsed, parsed_ok = parse_json_loose(raw)
    if "supply_relationships" not in parsed or not isinstance(parsed.get("supply_relationships"), list):
        parsed["supply_relationships"] = []
        parsed_ok = False
    else:
        normalized_rows: List[Dict[str, object]] = []
        for rel in parsed.get("supply_relationships", []):
            if not isinstance(rel, dict):
                parsed_ok = False
                continue
            normalized = _normalize_relation(rel)
            if not normalized:
                parsed_ok = False
                continue
            normalized_rows.append(normalized)
        parsed["supply_relationships"] = normalized_rows
    return parsed, parsed_ok


def _build_result(
    run_no: int,
    chunk: ChunkRecord,
    client: object,
    requested_model_alias: str,
    raw: str,
    usage: Dict[str, int],
    parsed: Dict[str, object],
    parsed_ok: bool,
    fallback_used: bool,
    fallback_reason: str | None,
) -> ExtractionResult:
    actual_model_alias = str(getattr(client, "model_alias", requested_model_alias))
    return ExtractionResult(
        run_no=run_no,
        chunk_id=chunk.chunk_id,
        requested_model_alias=requested_model_alias,
        actual_model_alias=actual_model_alias,
        model_provider=str(getattr(client, "provider", "unknown")),
        model_name=str(getattr(client, "model", "")),
        raw_response=raw,
        parsed_json=parsed,
        parsed_ok=parsed_ok,
        token_usage=usage,
        chunk=chunk,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
    )


def run_extract_stage(
    chunks: List[ChunkRecord],
    text_prompt_path: str,
    runs: int,
    client: object,
    fallback_client: object | None,
    requested_model_alias: str,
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
) -> Tuple[List[List[ExtractionResult]], List[str], Dict[str, int], List[Dict[str, int]]]:
    text_system_prompt = load_prompt(text_prompt_path)

    errors: List[str] = []
    usage_rows: List[Dict[str, int]] = []
    per_run_usage: List[Dict[str, int]] = []
    all_runs: List[List[ExtractionResult]] = []

    def process_one(chunk: ChunkRecord, run_no: int) -> Tuple[List[ExtractionResult], List[str], List[Dict[str, int]]]:
        prompt = (
            "请提取该 chunk 中的供应链信息，输出 JSON。\n"
            f"<document_profile>\n{document_profile_text}\n</document_profile>\n\n"
            f"<chunk id=\"{chunk.chunk_id}\">\n{chunk.content}\n</chunk>"
        )
        try:
            primary_raw = ""
            primary_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            parsed: Dict[str, object] = {"supply_relationships": []}
            parsed_ok = False
            local_usage_rows: List[Dict[str, int]] = []

            for _ in range(2):
                primary_attempt = len(local_usage_rows) + 1
                primary_raw, primary_usage = _call_llm_with_retry(
                    stage_name="extract",
                    chunk_id=chunk.chunk_id,
                    model_alias=requested_model_alias,
                    client=client,
                    system_prompt=text_system_prompt,
                    user_prompt=prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    retry_once=retry_once,
                    max_retries=max_retries,
                    backoff_base_seconds=backoff_base_seconds,
                    backoff_max_seconds=backoff_max_seconds,
                )
                local_usage_rows.append(primary_usage)
                parsed, parsed_ok = _parse_extraction_payload(primary_raw)
                if parsed_ok:
                    result = _build_result(
                        run_no=run_no,
                        chunk=chunk,
                        client=client,
                        requested_model_alias=requested_model_alias,
                        raw=primary_raw,
                        usage=primary_usage,
                        parsed=parsed,
                        parsed_ok=True,
                        fallback_used=False,
                        fallback_reason=None,
                    )
                    return [result], [], local_usage_rows
                if primary_attempt < 2:
                    print(
                        f"[extract] chunk={chunk.chunk_id} model={requested_model_alias} parse_retry={primary_attempt}/2",
                        flush=True,
                    )

            if fallback_client is not None:
                fallback_alias = str(getattr(fallback_client, "model_alias", "fallback"))
                print(
                    f"[extract] chunk={chunk.chunk_id} switch_to_fallback={fallback_alias} reason=parse_fail_primary",
                    flush=True,
                )
                fallback_raw = ""
                fallback_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                fallback_parsed: Dict[str, object] = {"supply_relationships": []}
                fallback_ok = False
                for fallback_attempt in range(1, 3):
                    fallback_raw, fallback_usage = _call_llm_with_retry(
                        stage_name="extract",
                        chunk_id=chunk.chunk_id,
                        model_alias=fallback_alias,
                        client=fallback_client,
                        system_prompt=text_system_prompt,
                        user_prompt=prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        retry_once=retry_once,
                        max_retries=max_retries,
                        backoff_base_seconds=backoff_base_seconds,
                        backoff_max_seconds=backoff_max_seconds,
                    )
                    local_usage_rows.append(fallback_usage)
                    fallback_parsed, fallback_ok = _parse_extraction_payload(fallback_raw)
                    if fallback_ok:
                        result = _build_result(
                            run_no=run_no,
                            chunk=chunk,
                            client=fallback_client,
                            requested_model_alias=requested_model_alias,
                            raw=fallback_raw,
                            usage=fallback_usage,
                            parsed=fallback_parsed,
                            parsed_ok=True,
                            fallback_used=True,
                            fallback_reason="parse_fail_primary",
                        )
                        return [result], [], local_usage_rows
                    if fallback_attempt < 2:
                        print(
                            f"[extract] chunk={chunk.chunk_id} model={fallback_alias} parse_retry={fallback_attempt}/2",
                            flush=True,
                        )

                result = _build_result(
                    run_no=run_no,
                    chunk=chunk,
                    client=fallback_client,
                    requested_model_alias=requested_model_alias,
                    raw=fallback_raw,
                    usage=fallback_usage,
                    parsed=fallback_parsed,
                    parsed_ok=False,
                    fallback_used=True,
                    fallback_reason="parse_fail_primary",
                )
                return [result], [f"extract_run_{run_no}_chunk_{chunk.chunk_id}: fallback_parse_failed"], local_usage_rows

            result = _build_result(
                run_no=run_no,
                chunk=chunk,
                client=client,
                requested_model_alias=requested_model_alias,
                raw=primary_raw,
                usage=primary_usage,
                parsed=parsed,
                parsed_ok=False,
                fallback_used=False,
                fallback_reason=None,
            )
            return [result], [f"extract_run_{run_no}_chunk_{chunk.chunk_id}: parse_failed_primary"], local_usage_rows
        except Exception as e:  # noqa: BLE001
            if _is_context_overflow_error(e) and chunk.content_length > min_split_chars:
                split_pair = split_chunk_record(chunk)
                if split_pair is not None:
                    left, right = split_pair
                    left_results, left_errors, left_usage = process_one(left, run_no)
                    right_results, right_errors, right_usage = process_one(right, run_no)
                    return left_results + right_results, left_errors + right_errors, left_usage + right_usage
            rec = ExtractionResult(
                run_no=run_no,
                chunk_id=chunk.chunk_id,
                requested_model_alias=requested_model_alias,
                actual_model_alias=str(getattr(client, "model_alias", requested_model_alias)),
                model_provider=str(getattr(client, "provider", "unknown")),
                model_name=str(getattr(client, "model", "")),
                raw_response="",
                parsed_json={"supply_relationships": []},
                parsed_ok=False,
                token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                chunk=chunk,
                fallback_used=False,
                fallback_reason=None,
            )
            return [rec], [f"extract_run_{run_no}_chunk_{chunk.chunk_id}: {e}"], []

    for run_no in range(1, runs + 1):
        run_results: List[ExtractionResult] = []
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
                        f"extract chunk={processed}/{total} ({pct:.2f}%) "
                        f"id={recs[0].chunk_id} actual={recs[0].actual_model_alias}"
                    )
                elif not verbose:
                    print(f"extract chunk={processed}/{total} ({pct:.2f}%)", end="\r")

        errors.extend(run_errors)
        run_results.sort(key=lambda x: x.chunk_id)
        if not verbose:
            print()
        all_runs.append(run_results)
        per_run_usage.append(summarize_token_usage(run_usage_rows))

    usage_total = summarize_token_usage(usage_rows)
    return all_runs, errors, usage_total, per_run_usage
