from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from threading import Lock
from typing import Dict, List, Optional, Tuple

from llm_scm.common.llm_clients import create_json_chat_client, normalize_model_alias
from llm_scm.resolution.io_utils import parse_json_loose


@dataclass(slots=True)
class LLMResolver:
    primary_alias: str
    fallback_aliases: list[str] = field(default_factory=list)
    enabled: bool = False
    concurrency: int = 100
    _clients: Dict[str, object] = field(default_factory=dict)
    _cache: Dict[Tuple[object, ...], Dict[str, object]] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)

    def __post_init__(self) -> None:
        if not self.enabled:
            return
        for alias in [self.primary_alias] + list(self.fallback_aliases):
            try:
                normalized = normalize_model_alias(alias)
                self._clients[normalized] = create_json_chat_client(normalized)
            except Exception:
                continue
        if not self._clients:
            self.enabled = False

    def available_model_alias(self) -> Optional[str]:
        return next(iter(self._clients.keys()), None)

    def _resolve_one(self, system_prompt: str, user_prompt: str, max_tokens: int = 500) -> Dict[str, object]:
        for model_alias, client in self._clients.items():
            try:
                raw, _usage = client.chat_json(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                parsed, ok = parse_json_loose(raw)
                if ok and isinstance(parsed, dict):
                    parsed["llm_model_alias"] = model_alias
                    return parsed
            except Exception:
                continue
        return {}

    def resolve_company_candidate(
        self,
        raw_value: str,
        mention_type: str,
        examples: List[str],
        relation_examples: List[Dict[str, object]],
        candidates: List[Dict[str, object]],
    ) -> Dict[str, object]:
        if not self.enabled:
            return {}
        cache_key = ("company_mention", raw_value, tuple(str(item.get("company_id")) for item in candidates))
        with self._lock:
            cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        candidate_lines = []
        for idx, candidate in enumerate(candidates, start=1):
            alias_text = ", ".join(candidate.get("aliases", [])[:10]) or "(none)"
            candidate_lines.append(
                f"{idx}. company_id={candidate['company_id']} canonical_name={candidate['canonical_name']} "
                f"analysis_node_id={candidate['analysis_node_id']} entity_type={candidate['entity_type']} "
                f"score={candidate.get('score')} aliases={alias_text}"
            )

        evidence_text = "\n".join(f"- {item}" for item in examples[:4]) or "- (none)"
        relation_text = "\n".join(
            f"- supplier={item.get('supplier')} buyer={item.get('buyer')} product={item.get('product')} "
            f"relation_type={item.get('relation_type')} evidence={item.get('evidence')}"
            for item in relation_examples[:4]
        ) or "- (none)"
        system_prompt = (
            "你是公司实体规范化裁决器。"
            "你的任务不是自由搜索，而是在已有候选和上下文约束下做结构化判断。"
            "只输出 JSON："
            "{\"decision\":\"matched_entity|matched_group_only|candidate_new_entity|not_entity|need_review\","
            "\"selected_company_id\":\"候选 company_id 或 null\","
            "\"reason\":\"简短理由\"}"
        )
        user_prompt = (
            f"raw_value: {raw_value}\n"
            f"mention_type: {mention_type}\n"
            f"evidence_examples:\n{evidence_text}\n\n"
            f"relation_examples:\n{relation_text}\n\n"
            f"candidates:\n{chr(10).join(candidate_lines) if candidate_lines else '(none)'}\n\n"
            "规则：\n"
            "1. 如果是完整公司名且无候选，可输出 candidate_new_entity。\n"
            "2. 如果只是集团、地区简称或子公司口径，只能输出 matched_group_only 或 need_review。\n"
            "3. 泛称、匿名客户、多实体并列，不是公司实体，输出 not_entity。\n"
            "4. 没把握时输出 need_review。\n"
            "5. 不要把子公司强并成母公司法律实体。"
        )
        result = self._resolve_one(system_prompt, user_prompt, max_tokens=400)
        with self._lock:
            self._cache[cache_key] = result
        return result

    def resolve_product_candidate(
        self,
        raw_value: str,
        mention_type: str,
        relation_examples: List[Dict[str, object]],
        level1_candidates: List[Dict[str, object]],
        level2_candidates: List[Dict[str, object]],
    ) -> Dict[str, object]:
        if not self.enabled:
            return {}
        cache_key = (
            "product",
            raw_value,
            tuple(str(item.get("level1_id")) for item in level1_candidates),
            tuple(str(item.get("product_leaf_id")) for item in level2_candidates),
        )
        with self._lock:
            cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        level1_lines = []
        for idx, candidate in enumerate(level1_candidates, start=1):
            level1_lines.append(f"{idx}. level1_id={candidate['level1_id']} level1={candidate['level1_name']}")
        level2_lines = []
        for idx, candidate in enumerate(level2_candidates, start=1):
            alias_text = ", ".join(candidate.get("aliases", [])[:8]) or "(none)"
            level2_lines.append(
                f"{idx}. product_leaf_id={candidate['product_leaf_id']} level1={candidate['level1']} "
                f"level2={candidate['level2']} aliases={alias_text}"
            )
        relation_text = "\n".join(
            f"- supplier={item.get('supplier')} buyer={item.get('buyer')} product={item.get('product')} "
            f"relation_type={item.get('relation_type')} evidence={item.get('evidence')}"
            for item in relation_examples[:4]
        ) or "- (none)"
        system_prompt = (
            "你是锂电材料供应链产品分类裁决器。"
            "请根据上下文判断产品是否属于锂电材料供应链范围，以及能否落到二级或一级分类。"
            "必须给出终态分类，不允许输出 need_review。"
            "只输出 JSON："
            "{\"resolution_level\":\"level2|level1|lithium_other|out_of_scope\","
            "\"selected_level1_id\":\"候选 level1_id 或 null\","
            "\"selected_level2_id\":\"候选 product_leaf_id 或 null\"}"
        )
        user_prompt = (
            f"raw_value: {raw_value}\n"
            f"mention_type: {mention_type}\n"
            f"relation_examples:\n{relation_text}\n\n"
            f"level1_candidates:\n{chr(10).join(level1_lines)}\n\n"
            f"level2_candidates:\n{chr(10).join(level2_lines) if level2_lines else '(none)'}\n\n"
            "规则：\n"
            "1. 只有非常明确时才输出 level2。\n"
            "2. 只能确定大类时输出 level1。\n"
            "3. 原文太泛但能确定大类时输出 level1。\n"
            "4. 明显属于锂电材料供应链但 taxonomy 放不下时输出 lithium_other。\n"
            "5. 设备、工程、服务、泛称、非产品或明显超出锂电材料供应链范围时输出 out_of_scope。\n"
            "6. 不确定时也必须在 level1、lithium_other、out_of_scope 中选择最合理的一类。"
        )
        result = self._resolve_one(system_prompt, user_prompt, max_tokens=450)
        with self._lock:
            self._cache[cache_key] = result
        return result

    def resolve_time_candidate(
        self,
        raw_value: str,
        prospectus_year: int | None,
        report_period_start_year: int | None,
        report_period_end_year: int | None,
        document_type: str | None = None,
    ) -> Dict[str, object]:
        if not self.enabled:
            return {}
        cache_key = ("time", raw_value, prospectus_year, report_period_start_year, report_period_end_year, document_type)
        with self._lock:
            cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        system_prompt = (
            "你是招股书时间标准化裁决器。"
            "请把关系中的时间短语映射到年份区间。"
            "只输出 JSON："
            "{\"category\":\"A|B|C|D\","
            "\"time_start_year\":年份或null,"
            "\"time_end_year\":年份或null}"
        )
        user_prompt = (
            f"document_type: {document_type or 'unknown'}\n"
            f"prospectus_year: {prospectus_year if prospectus_year is not None else 'null'}\n"
            f"report_period_start_year: {report_period_start_year if report_period_start_year is not None else 'null'}\n"
            f"report_period_end_year: {report_period_end_year if report_period_end_year is not None else 'null'}\n"
            f"time_raw: {raw_value}\n\n"
            "分类规则：\n"
            "A. 原文可直接解析成年份或年份区间，例如 2017年度、2015年1月-2016年9月。\n"
            "B. 原文表示报告期，例如 报告期内、报告期各期、最近三年，且可用报告期区间映射。\n"
            "C. 原文表示相对当前招股书年份，例如 2015年至今、自2017年开始、近年来、过去几年、长期以来。\n"
            "D. 无法稳定映射。\n\n"
            "补充规则：\n"
            "1. category=A 时，直接从原文给出 start/end 年。\n"
            "2. category=B 时，优先使用 report_period_start_year 和 report_period_end_year。\n"
            "3. category=C 时：\n"
            "   - 如果原文有明确起始年，例如 2015年至今，则 start=该年，end=prospectus_year。\n"
            "   - 如果原文没有明确起始年，但属于 近年来、过去几年、近几年、最近几年、长期以来，则 start=prospectus_year-3，end=prospectus_year。\n"
            "4. 没有 prospectus_year 时，不要强行推断，输出 D。\n"
            "5. 只输出 JSON，不要解释。"
        )
        result = self._resolve_one(system_prompt, user_prompt, max_tokens=220)
        with self._lock:
            self._cache[cache_key] = result
        return result

    def resolve_company_clusters(self, cluster_rows: List[Dict[str, object]]) -> Dict[str, object]:
        if not self.enabled or not cluster_rows:
            return {}
        cache_key = ("company_cluster", tuple(str(row.get("entity_id")) for row in cluster_rows))
        with self._lock:
            cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        row_lines = []
        for row in cluster_rows:
            alias_text = ", ".join(list(row.get("aliases") or [])[:6]) or "(none)"
            product_text = ", ".join(list(row.get("top_products") or [])[:4]) or "(none)"
            counterparty_text = ", ".join(list(row.get("top_counterparties") or [])[:4]) or "(none)"
            row_lines.append(
                f"- entity_id={row['entity_id']} canonical_name={row['canonical_name']} "
                f"normalized={row.get('normalized_name')} aliases={alias_text} "
                f"mention_count={row.get('mention_count')} doc_count={row.get('doc_count')} "
                f"products={product_text} counterparties={counterparty_text}"
            )

        system_prompt = (
            "你是公司临时实体融合裁决器。"
            "请只根据给定实体列表输出建议聚合簇。"
            "同一法律实体和同集团不同实体必须严格区分。"
            "只输出 JSON："
            "{\"clusters\":["
            "{\"decision\":\"merge_same_entity|same_group_only\","
            "\"entity_ids\":[\"...\"],"
            "\"representative_entity_id\":\"...\","
            "\"representative_name\":\"...\","
            "\"reason\":\"...\"}"
            "]}"
        )
        user_prompt = (
            "下面是一批可能相近的公司实体，请找出应当聚合的簇。"
            "只输出需要聚合的簇，单独保留的不必输出。\n\n"
            f"entities:\n{chr(10).join(row_lines)}\n\n"
            "规则：\n"
            "1. merge_same_entity 只用于明显同一法律实体，例如空格差异、全称简称、常见别名。\n"
            "2. same_group_only 用于明显同集团但不同法律实体，例如母公司与子公司、地区公司。\n"
            "3. 没把握时不要聚合。\n"
            "4. 每个 entity_id 最多只能出现在一个簇里。"
        )
        result = self._resolve_one(system_prompt, user_prompt, max_tokens=900)
        with self._lock:
            self._cache[cache_key] = result
        return result

    def resolve_many(self, requests: List[Dict[str, object]], entity_type: str) -> Dict[str, Dict[str, object]]:
        if not self.enabled or not requests:
            return {}
        results: Dict[str, Dict[str, object]] = {}
        total = len(requests)
        started_at = time.time()

        def _one(req: Dict[str, object]) -> Tuple[str, Dict[str, object]]:
            if entity_type == "company":
                out = self.resolve_company_candidate(
                    raw_value=str(req["raw_value"]),
                    mention_type=str(req["mention_type"]),
                    examples=list(req.get("examples") or []),
                    relation_examples=list(req.get("relation_examples") or []),
                    candidates=list(req.get("candidates") or []),
                )
            elif entity_type == "product":
                out = self.resolve_product_candidate(
                    raw_value=str(req["raw_value"]),
                    mention_type=str(req["mention_type"]),
                    relation_examples=list(req.get("relation_examples") or []),
                    level1_candidates=list(req.get("level1_candidates") or []),
                    level2_candidates=list(req.get("level2_candidates") or []),
                )
            else:
                out = self.resolve_time_candidate(
                    raw_value=str(req["raw_value"]),
                    prospectus_year=req.get("prospectus_year"),
                    report_period_start_year=req.get("report_period_start_year"),
                    report_period_end_year=req.get("report_period_end_year"),
                    document_type=req.get("document_type"),
                )
            return str(req["request_id"]), out

        with ThreadPoolExecutor(max_workers=max(1, self.concurrency)) as ex:
            futures = [ex.submit(_one, req) for req in requests]
            completed = 0
            next_report = 1
            report_every = max(1, total // 20)
            print(f"[llm:{entity_type}] start total={total} concurrency={max(1, self.concurrency)}", flush=True)
            for fut in as_completed(futures):
                request_id, out = fut.result()
                results[request_id] = out
                completed += 1
                if completed == total or completed >= next_report:
                    elapsed = time.time() - started_at
                    pct = completed * 100.0 / total
                    rate = completed / elapsed if elapsed > 0 else 0.0
                    remaining = (total - completed) / rate if rate > 0 else -1.0
                    remaining_text = f"{remaining:.1f}s" if remaining >= 0 else "unknown"
                    print(
                        f"[llm:{entity_type}] {completed}/{total} ({pct:.1f}%) elapsed={elapsed:.1f}s eta={remaining_text}",
                        flush=True,
                    )
                    next_report = completed + report_every
        return results

    def resolve_cluster_batches(self, requests: List[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
        if not self.enabled or not requests:
            return {}
        results: Dict[str, Dict[str, object]] = {}
        total = len(requests)
        started_at = time.time()

        def _one(req: Dict[str, object]) -> Tuple[str, Dict[str, object]]:
            out = self.resolve_company_clusters(list(req.get("cluster_rows") or []))
            return str(req["request_id"]), out

        with ThreadPoolExecutor(max_workers=max(1, min(self.concurrency, 20))) as ex:
            futures = [ex.submit(_one, req) for req in requests]
            completed = 0
            next_report = 1
            report_every = max(1, total // 10)
            print(f"[llm:company_fusion] start total={total}", flush=True)
            for fut in as_completed(futures):
                request_id, out = fut.result()
                results[request_id] = out
                completed += 1
                if completed == total or completed >= next_report:
                    elapsed = time.time() - started_at
                    pct = completed * 100.0 / total
                    print(f"[llm:company_fusion] {completed}/{total} ({pct:.1f}%) elapsed={elapsed:.1f}s", flush=True)
                    next_report = completed + report_every
        return results
