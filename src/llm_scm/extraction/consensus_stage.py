from __future__ import annotations

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

from llm_scm.common.io_utils import load_prompt, parse_json_loose, summarize_token_usage
from llm_scm.common.schemas import ExtractionResult as V6ExtractionResult
from llm_scm.extraction.schemas import ConsensusResult, ExtractionResult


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


def _compact_relation(rel: Dict[str, object]) -> Dict[str, object]:
    keep_order = [
        "candidate_id",
        "run_no",
        "supplier",
        "buyer",
        "product",
        "price",
        "time",
        "volume",
        "evidence",
        "source_candidate_ids",
        "support_runs",
    ]
    compact: Dict[str, object] = {}
    for key in keep_order:
        value = rel.get(key)
        if value in (None, "", [], {}):
            continue
        compact[key] = value
    return compact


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


def _build_candidate_rows(records: List[V6ExtractionResult | ExtractionResult]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for rec in records:
        rels = rec.parsed_json.get("supply_relationships", [])
        if not isinstance(rels, list):
            continue
        for idx, rel in enumerate(rels, start=1):
            if not isinstance(rel, dict):
                continue
            rows.append(
                _compact_relation(
                    {
                        "candidate_id": f"run{rec.run_no}_rel{idx}",
                        "run_no": rec.run_no,
                        "supplier": rel.get("supplier"),
                        "buyer": rel.get("buyer"),
                        "product": rel.get("product"),
                        "price": rel.get("price") if rel.get("price") not in (None, "") else rel.get("price_info"),
                        "time": rel.get("time") if rel.get("time") not in (None, "") else rel.get("time_period"),
                        "volume": rel.get("volume") if rel.get("volume") not in (None, "") else rel.get("volume_info"),
                        "evidence": rel.get("evidence"),
                    }
                )
            )
    return rows


def _norm_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    for suffix in ["股份有限公司", "有限责任公司", "有限公司"]:
        text = text.replace(suffix, "")
    return "".join(text.split())


def _select_preferred_value(values: List[object]) -> object:
    non_empty = [value for value in values if value not in (None, "", [], {})]
    if not non_empty:
        return None
    return max(non_empty, key=lambda x: len(str(x)))


def _fallback_union(candidates: List[Dict[str, object]]) -> Dict[str, object]:
    grouped: Dict[Tuple[str, str, str], Dict[str, object]] = {}
    for candidate in candidates:
        key = (
            _norm_text(candidate.get("supplier")),
            _norm_text(candidate.get("buyer")),
            _norm_text(candidate.get("product")),
        )
        bucket = grouped.setdefault(
            key,
            {
                "supplier_values": [],
                "buyer_values": [],
                "product_values": [],
                "price_values": [],
                "time_values": [],
                "volume_values": [],
                "evidence_values": [],
                "source_candidate_ids": [],
                "support_runs": set(),
            },
        )
        bucket["supplier_values"].append(candidate.get("supplier"))
        bucket["buyer_values"].append(candidate.get("buyer"))
        bucket["product_values"].append(candidate.get("product"))
        bucket["price_values"].append(candidate.get("price"))
        bucket["time_values"].append(candidate.get("time"))
        bucket["volume_values"].append(candidate.get("volume"))
        bucket["evidence_values"].append(candidate.get("evidence"))
        candidate_id = candidate.get("candidate_id")
        if candidate_id:
            bucket["source_candidate_ids"].append(str(candidate_id))
        run_no = candidate.get("run_no")
        if isinstance(run_no, int):
            bucket["support_runs"].add(run_no)

    merged_rows: List[Dict[str, object]] = []
    for bucket in grouped.values():
        merged_rows.append(
            _compact_relation(
                {
                    "supplier": _select_preferred_value(bucket["supplier_values"]),
                    "buyer": _select_preferred_value(bucket["buyer_values"]),
                    "product": _select_preferred_value(bucket["product_values"]),
                    "price": _select_preferred_value(bucket["price_values"]),
                    "time": _select_preferred_value(bucket["time_values"]),
                    "volume": _select_preferred_value(bucket["volume_values"]),
                    "evidence": _select_preferred_value(bucket["evidence_values"]),
                    "source_candidate_ids": sorted(set(bucket["source_candidate_ids"])),
                    "support_runs": sorted(bucket["support_runs"]),
                }
            )
        )
    return {"supply_relationships": merged_rows}


def _parse_consensus_payload(raw: str) -> Tuple[Dict[str, object], bool]:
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
    chunk_id: str,
    chunk: object,
    source_runs: List[int],
    source_record_count: int,
    client: object,
    requested_model_alias: str,
    raw: str,
    parsed: Dict[str, object],
    parsed_ok: bool,
    usage: Dict[str, int],
    fallback_used: bool,
    fallback_reason: str | None,
) -> ConsensusResult:
    actual_model_alias = str(getattr(client, "model_alias", requested_model_alias))
    return ConsensusResult(
        chunk_id=chunk_id,
        requested_model_alias=requested_model_alias,
        actual_model_alias=actual_model_alias,
        model_provider=str(getattr(client, "provider", "unknown")),
        model_name=str(getattr(client, "model", "")),
        raw_response=raw,
        parsed_json=parsed,
        parsed_ok=parsed_ok,
        token_usage=usage,
        chunk=chunk,
        source_runs=source_runs,
        source_record_count=source_record_count,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
    )


def run_consensus_stage(
    extract_run_results: List[List[V6ExtractionResult | ExtractionResult]],
    prompt_path: str,
    client: object,
    fallback_client: object | None,
    requested_model_alias: str,
    document_profile_text: str,
    temperature: float,
    max_tokens: Optional[int],
    retry_once: bool,
    max_retries: int,
    backoff_base_seconds: float,
    backoff_max_seconds: float,
    concurrency: int,
    verbose: bool,
) -> Tuple[List[ConsensusResult], List[str], Dict[str, int]]:
    system_prompt = load_prompt(prompt_path)
    errors: List[str] = []
    usage_rows: List[Dict[str, int]] = []

    grouped: Dict[str, List[V6ExtractionResult | ExtractionResult]] = {}
    for run_results in extract_run_results:
        for rec in run_results:
            grouped.setdefault(rec.chunk_id, []).append(rec)

    chunk_ids = sorted(grouped.keys())

    def process_one(chunk_id: str) -> Tuple[ConsensusResult, List[str], List[Dict[str, int]]]:
        records = sorted(grouped[chunk_id], key=lambda x: x.run_no)
        chunk = records[0].chunk
        source_runs = sorted({rec.run_no for rec in records})
        candidates = _build_candidate_rows(records)
        if not candidates:
            return (
                _build_result(
                    chunk_id=chunk_id,
                    chunk=chunk,
                    source_runs=source_runs,
                    source_record_count=len(records),
                    client=client,
                    requested_model_alias=requested_model_alias,
                    raw='{"supply_relationships":[]}',
                    parsed={"supply_relationships": []},
                    parsed_ok=True,
                    usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    fallback_used=False,
                    fallback_reason=None,
                ),
                [],
                [],
            )

        prompt = (
            "请基于同一个 chunk 的多次抽取结果，做去重、取并集、规范化和信息补全，输出 JSON。\n"
            f"<document_profile>\n{document_profile_text}\n</document_profile>\n\n"
            "<candidate_relationships>\n"
            f"{json.dumps(candidates, ensure_ascii=False, indent=2)}\n"
            "</candidate_relationships>"
        )

        primary_raw = ""
        primary_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        primary_parsed = {"supply_relationships": []}
        primary_ok = False
        local_usage_rows: List[Dict[str, int]] = []

        for primary_attempt in range(1, 3):
            try:
                primary_raw, primary_usage = _call_llm_with_retry(
                    stage_name="consensus",
                    chunk_id=chunk_id,
                    model_alias=requested_model_alias,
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
                local_usage_rows.append(primary_usage)
            except Exception:  # noqa: BLE001
                continue

            primary_parsed, primary_ok = _parse_consensus_payload(primary_raw)
            if primary_ok:
                return (
                    _build_result(
                        chunk_id=chunk_id,
                        chunk=chunk,
                        source_runs=source_runs,
                        source_record_count=len(records),
                        client=client,
                        requested_model_alias=requested_model_alias,
                        raw=primary_raw,
                        parsed=primary_parsed,
                        parsed_ok=True,
                        usage=primary_usage,
                        fallback_used=False,
                        fallback_reason=None,
                    ),
                    [],
                    local_usage_rows,
                )
            if primary_attempt < 2:
                print(
                    f"[consensus] chunk={chunk_id} model={requested_model_alias} parse_retry={primary_attempt}/2",
                    flush=True,
                )

        if fallback_client is not None:
            fallback_alias = str(getattr(fallback_client, "model_alias", "fallback"))
            print(
                f"[consensus] chunk={chunk_id} switch_to_fallback={fallback_alias} reason=parse_fail_primary",
                flush=True,
            )
            try:
                fallback_raw = ""
                fallback_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                fallback_parsed: Dict[str, object] = {"supply_relationships": []}
                fallback_ok = False
                for fallback_attempt in range(1, 3):
                    fallback_raw, fallback_usage = _call_llm_with_retry(
                        stage_name="consensus",
                        chunk_id=chunk_id,
                        model_alias=fallback_alias,
                        client=fallback_client,
                        system_prompt=system_prompt,
                        user_prompt=prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        retry_once=retry_once,
                        max_retries=max_retries,
                        backoff_base_seconds=backoff_base_seconds,
                        backoff_max_seconds=backoff_max_seconds,
                    )
                    local_usage_rows.append(fallback_usage)
                    fallback_parsed, fallback_ok = _parse_consensus_payload(fallback_raw)
                    if fallback_ok:
                        return (
                            _build_result(
                                chunk_id=chunk_id,
                                chunk=chunk,
                                source_runs=source_runs,
                                source_record_count=len(records),
                                client=fallback_client,
                                requested_model_alias=requested_model_alias,
                                raw=fallback_raw,
                                parsed=fallback_parsed,
                                parsed_ok=True,
                                usage=fallback_usage,
                                fallback_used=True,
                                fallback_reason="parse_fail_primary",
                            ),
                            [],
                            local_usage_rows,
                        )
                    if fallback_attempt < 2:
                        print(
                            f"[consensus] chunk={chunk_id} model={fallback_alias} parse_retry={fallback_attempt}/2",
                            flush=True,
                        )

                return (
                    _build_result(
                        chunk_id=chunk_id,
                        chunk=chunk,
                        source_runs=source_runs,
                        source_record_count=len(records),
                        client=fallback_client,
                        requested_model_alias=requested_model_alias,
                        raw=fallback_raw,
                        parsed=fallback_parsed,
                        parsed_ok=False,
                        usage=fallback_usage,
                        fallback_used=True,
                        fallback_reason="parse_fail_primary",
                    ),
                    [f"consensus_chunk_{chunk_id}: fallback_parse_failed"],
                    local_usage_rows,
                )
            except Exception:  # noqa: BLE001
                pass

        fallback = _fallback_union(candidates)
        return (
            _build_result(
                chunk_id=chunk_id,
                chunk=chunk,
                source_runs=source_runs,
                source_record_count=len(records),
                client=client,
                requested_model_alias=requested_model_alias,
                raw=primary_raw,
                parsed=fallback,
                parsed_ok=False,
                usage=primary_usage,
                fallback_used=False,
                fallback_reason=None,
            ),
            [f"consensus_chunk_{chunk_id}: fallback_to_union_after_parse_fail"],
            local_usage_rows,
        )

    results: List[ConsensusResult] = []
    total = len(chunk_ids)
    processed = 0
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futures = [ex.submit(process_one, chunk_id) for chunk_id in chunk_ids]
        for fut in as_completed(futures):
            result, errs, usages = fut.result()
            results.append(result)
            errors.extend(errs)
            usage_rows.extend(usages)
            processed += 1
            pct = (processed / total * 100.0) if total else 100.0
            if verbose:
                print(
                    f"consensus chunk={processed}/{total} ({pct:.2f}%) "
                    f"id={result.chunk_id} actual={result.actual_model_alias}"
                )
            else:
                print(f"consensus chunk={processed}/{total} ({pct:.2f}%)", end="\r")

    if not verbose and total:
        print()

    results.sort(key=lambda x: x.chunk_id)
    return results, errors, summarize_token_usage(usage_rows)
