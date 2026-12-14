from __future__ import annotations

import hashlib
import re
from typing import List


COMPANY_SUFFIXES = [
    "集团股份有限公司",
    "集团有限责任公司",
    "集团有限公司",
    "股份有限公司",
    "有限责任公司",
    "有限公司",
    "集团",
    "公司",
]

COMPANY_GENERIC_PATTERNS = [
    "头部客户",
    "核心客户",
    "龙头客户",
    "客户群体",
    "客户",
    "供应商群体",
    "供应商",
    "企业",
    "厂商",
    "供应体系",
]

COMPANY_REGION_PREFIXES = [
    "中国",
    "韩国",
    "日本",
    "美国",
    "澳大利亚",
    "荷兰",
    "香港",
    "台湾",
    "上海",
    "北京",
    "天津",
    "重庆",
    "江苏",
    "浙江",
    "广东",
    "深圳",
    "湖南",
    "湖北",
    "四川",
    "江西",
    "福建",
    "青海",
    "宁波",
    "苏州",
    "常州",
    "东莞",
    "惠州",
    "荆门",
    "赣州",
]

PRODUCT_PREFIX_PATTERNS = [
    r"^供应产品[:：]\s*",
    r"^主要产品[:：]\s*",
    r"^产品[:：]\s*",
]

PRODUCT_GENERIC_PATTERNS = [
    "原材料",
    "材料",
    "产品",
    "货物",
]

PRODUCT_NON_PRODUCT_PATTERNS = [
    "设备",
    "系统",
    "技术",
    "专利",
    "服务",
    "咨询",
    "加工",
    "施工",
    "软件",
    "窑",
    "辊道",
    "物流",
]

PRODUCT_OUT_OF_SCOPE_PATTERNS = [
    "偏光片",
    "沥青",
    "工业盐",
    "食盐",
    "烟标",
    "烟膜",
    "手机部件",
]

MULTI_SEPARATORS = r"[、,，/；;]"


def stable_hash(prefix: str, *parts: object, length: int = 12) -> str:
    raw = "|".join("" if part is None else str(part) for part in parts)
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_punctuation(text: str) -> str:
    return (
        text.replace("（", "(")
        .replace("）", ")")
        .replace("【", "[")
        .replace("】", "]")
        .replace("：", ":")
        .replace("，", ",")
        .replace("；", ";")
    )


def clean_company_display_name(name: str | None) -> str:
    return normalize_whitespace(normalize_punctuation(str(name or "")))


def normalize_company_name(name: str | None) -> str:
    text = clean_company_display_name(name).lower()
    text = re.sub(r"\([^)]*\)", "", text)
    for suffix in COMPANY_SUFFIXES:
        text = text.replace(suffix.lower(), "")
    text = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", text)
    return text


def normalize_company_name_loose(name: str | None) -> str:
    text = normalize_company_name(name)
    for prefix in COMPANY_REGION_PREFIXES:
        prefix_norm = normalize_company_name(prefix)
        if prefix_norm and text.startswith(prefix_norm) and len(text) > len(prefix_norm) + 1:
            text = text[len(prefix_norm) :]
            break
    return text


def looks_like_full_company_name(name: str | None) -> bool:
    text = clean_company_display_name(name)
    if not text:
        return False
    if any(p in text for p in COMPANY_GENERIC_PATTERNS):
        return False
    return any(s in text for s in COMPANY_SUFFIXES)


def company_block_key(name: str | None) -> str:
    loose = normalize_company_name_loose(name)
    strict = normalize_company_name(name)
    base = loose or strict
    if not base:
        return ""
    return base[:6]


def clean_product_display_name(name: str | None) -> str:
    text = normalize_whitespace(normalize_punctuation(str(name or "")))
    for pattern in PRODUCT_PREFIX_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    return text


def normalize_product_name(name: str | None) -> str:
    text = clean_product_display_name(name).lower()
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", text)
    return text


def classify_company_mention(raw_value: str | None) -> str:
    text = clean_company_display_name(raw_value)
    if not text:
        return "unknown"
    if any(p in text for p in ["及其下属", "下属子公司", "及其子公司", "及关联方", "体系"]):
        return "group_reference"
    if re.search(MULTI_SEPARATORS, text):
        return "multi_entity"
    if any(p in text for p in COMPANY_GENERIC_PATTERNS) and not any(s in text for s in COMPANY_SUFFIXES):
        return "generic"
    if any(s in text for s in COMPANY_SUFFIXES):
        if len(text) >= 6 and re.match(r"^[\u4e00-\u9fff]{2,4}", text):
            return "subsidiary_like"
        return "exact_entity"
    if 2 <= len(text) <= 20:
        return "short_entity"
    return "unknown"


def split_multi_company_mention(raw_value: str | None) -> List[str]:
    text = clean_company_display_name(raw_value)
    if not text or classify_company_mention(text) != "multi_entity":
        return [text] if text else []
    parts = [normalize_whitespace(part) for part in re.split(MULTI_SEPARATORS, text)]
    return [part for part in parts if part]


def classify_product_mention(raw_value: str | None) -> str:
    text = clean_product_display_name(raw_value)
    if not text:
        return "unknown"
    if re.search(MULTI_SEPARATORS, text):
        return "multi_product"
    if any(p in text for p in PRODUCT_NON_PRODUCT_PATTERNS):
        return "non_product"
    if any(p in text for p in PRODUCT_OUT_OF_SCOPE_PATTERNS):
        return "out_of_scope"
    if text in PRODUCT_GENERIC_PATTERNS:
        return "generic_product"
    return "atomic_product"


def split_multi_product_mention(raw_value: str | None) -> List[str]:
    text = clean_product_display_name(raw_value)
    if not text or classify_product_mention(text) != "multi_product":
        return [text] if text else []
    parts = [normalize_whitespace(part) for part in re.split(MULTI_SEPARATORS, text)]
    return [part for part in parts if part]
