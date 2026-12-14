from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import networkx as nx
from networkx.algorithms.link_analysis.pagerank_alg import _pagerank_python

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_scm.common.normalize_text import (
    clean_company_display_name,
    normalize_company_name_loose,
)


DEFAULT_INPUT = Path("output/resolution/full/full_1")
DEFAULT_OUTPUT_ROOT = Path("network_anlalysis/output")

STAGE_LABELS = {
    "upstream_resource": "上游资源",
    "metal_raw_material": "镍钴锰原料",
    "lithium_salt": "基础锂盐",
    "precursor_inputs": "磷源/铁源材料",
    "cathode_precursor": "正极上游/前驱体",
    "cathode_material": "正极材料",
    "anode_material": "负极材料",
    "components": "负极辅材/关键辅材",
    "separator": "隔膜",
    "electrolyte": "电解液体系",
    "recycling": "回收/再生材料",
    "cell_system": "电芯/电池系统",
    "downstream_application": "下游应用",
    "unassigned": "未分层",
}

LEVEL1_TO_STAGE = {
    "锂矿资源": "upstream_resource",
    "镍钴锰原料": "metal_raw_material",
    "基础锂盐": "lithium_salt",
    "磷源/铁源材料": "precursor_inputs",
    "正极上游/前驱体": "cathode_precursor",
    "正极材料": "cathode_material",
    "负极材料": "anode_material",
    "负极辅材/关键辅材": "components",
    "隔膜": "separator",
    "电解液体系": "electrolyte",
    "回收/再生材料": "recycling",
    "电芯及电池系统": "cell_system",
}

ROBUSTNESS_FRACTIONS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
GENERIC_FOCAL_ALIASES = {"发行人", "公司", "本公司", "股份公司", "集团", "母公司"}
MATERIAL_COMPANY_STATUSES = {"matched_entity", "matched_group_only", "candidate_new_entity"}
MATERIAL_PRODUCT_SCOPE = "lithium_core"
LTM_THRESHOLD = 0.5
PATH_CUTOFF = 6
HIGH_CROSS_DOC_THRESHOLD = 3
HIGH_SUPPLIER_HHI_THRESHOLD = 0.5
MANUAL_FOCAL_ALIASES = {
    "宁德时代新能源科技股份有限公司": ["宁德时代新能源科技股份有限公司", "宁德时代新能源科技", "宁德时代公司", "宁德时代", "CATL"],
    "比亚迪股份有限公司": ["比亚迪股份有限公司", "比亚迪股份", "比亚迪", "BYD"],
    "湖南裕能新能源电池材料股份有限公司": ["湖南裕能新能源电池材料股份有限公司", "湖南裕能"],
    "中伟新材料股份有限公司": ["中伟新材料股份有限公司", "中伟新材料", "中伟股份"],
    "江西赣锋锂业股份有限公司": ["江西赣锋锂业股份有限公司", "江西赣锋锂业", "赣锋锂业"],
    "四川天齐锂业股份有限公司": ["四川天齐锂业股份有限公司", "天齐锂业股份有限公司", "天齐锂业"],
    "深圳市星源材质科技股份有限公司": ["深圳市星源材质科技股份有限公司", "星源材质"],
    "浙江华友钴业股份有限公司": ["浙江华友钴业股份有限公司", "华友钴业"],
    "深圳市德方纳米科技股份有限公司": ["深圳市德方纳米科技股份有限公司", "德方纳米"],
    "北京当升材料科技股份有限公司": ["北京当升材料科技股份有限公司", "当升科技"],
    "湖北万润新能源科技股份有限公司": ["湖北万润新能源科技股份有限公司", "万润新能源"],
    "宁波容百新能源科技股份有限公司": ["宁波容百新能源科技股份有限公司", "容百科技"],
    "上海璞泰来新能源科技股份有限公司": ["上海璞泰来新能源科技股份有限公司", "璞泰来"],
    "惠州亿纬锂能股份有限公司": ["惠州亿纬锂能股份有限公司", "亿纬锂能"],
    "深圳市科达利实业股份有限公司": ["深圳市科达利实业股份有限公司", "科达利"],
    "广州天赐高新材料股份有限公司": ["广州天赐高新材料股份有限公司", "天赐材料"],
    "深圳新宙邦科技股份有限公司": ["深圳新宙邦科技股份有限公司", "新宙邦"],
    "贝特瑞新材料集团股份有限公司": ["贝特瑞新材料集团股份有限公司", "贝特瑞"],
    "格林美股份有限公司": ["深圳市格林美高新技术股份有限公司", "格林美股份有限公司", "格林美"],
    "云南恩捷新材料股份有限公司": ["云南创新新材料股份有限公司", "云南恩捷新材料股份有限公司", "恩捷股份"],
}
SCENARIO_LABELS = [
    "天齐锂业股份有限公司",
    "中伟新材料股份有限公司",
    "湖南裕能新能源电池材料股份有限公司",
    "深圳市星源材质科技股份有限公司",
    "宁德时代新能源科技股份有限公司",
]


@dataclass
class NodeRef:
    node_id: str
    label: str
    status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Network analysis over current LLM-SCM resolution outputs")
    parser.add_argument("--input-run", default=str(DEFAULT_INPUT), help="Resolution run directory")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="output root")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--random-trials", type=int, default=30)
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_relationship_rows(input_run: Path) -> List[Dict[str, Any]]:
    current_path = input_run / "resolved" / "normalized_relationships.jsonl"
    legacy_path = input_run / "resolved" / "normalized_relationships_expanded.jsonl"
    if current_path.exists():
        return load_jsonl(current_path)
    if legacy_path.exists():
        return load_jsonl(legacy_path)
    raise FileNotFoundError(f"missing normalized relationships under {input_run / 'resolved'}")


def norm_company_key(value: Any) -> str:
    text = clean_company_display_name(str(value or ""))
    return normalize_company_name_loose(text)


def load_focal_index(input_run: Path) -> Tuple[Dict[str, str], Dict[str, set[str]]]:
    docs_path = input_run / "evidence" / "documents.jsonl"
    if not docs_path.exists():
        return {}, {}
    alias_to_doc: Dict[str, str] = {}
    doc_subjects: Dict[str, set[str]] = {}
    for doc in load_jsonl(docs_path):
        doc_key = str(doc.get("doc_key") or doc.get("document_id") or "")
        aliases = set()
        for value in [
            doc.get("subject_company_name"),
            doc.get("subject_company_short_name"),
            *(doc.get("subject_aliases") or []),
        ]:
            text = clean_company_display_name(str(value or ""))
            if not text or text in GENERIC_FOCAL_ALIASES:
                continue
            key = norm_company_key(text)
            if key:
                aliases.add(key)
                alias_to_doc.setdefault(key, doc_key)
        subject_name = str(doc.get("subject_company_name") or "")
        manual_aliases = []
        for canonical_name, aliases_for_company in MANUAL_FOCAL_ALIASES.items():
            if norm_company_key(subject_name) in {norm_company_key(canonical_name), *(norm_company_key(alias) for alias in aliases_for_company)}:
                manual_aliases = aliases_for_company
                break
        for alias in manual_aliases:
            key = norm_company_key(alias)
            if key:
                aliases.add(key)
                alias_to_doc.setdefault(key, doc_key)
        if doc_key:
            doc_subjects[doc_key] = aliases
    return alias_to_doc, doc_subjects


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def node_ref_from_relation(row: Dict[str, Any], side: str) -> NodeRef | None:
    analysis_id = row.get(f"{side}_analysis_node_id")
    entity_id = row.get(f"{side}_entity_id")
    node_id = analysis_id or entity_id
    label = row.get(f"{side}_analysis_node_name") or row.get(f"{side}_entity_name") or row.get(side)
    status = str(row.get(f"{side}_resolution_status") or "unknown")
    if not node_id or not label:
        return None
    return NodeRef(node_id=str(node_id), label=str(label), status=status)


def aggregate_edges(
    rows: List[Dict[str, Any]],
    focal_alias_to_doc: Dict[str, str],
) -> Tuple[nx.DiGraph, Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    graph = nx.DiGraph()
    node_meta: Dict[str, Dict[str, Any]] = {}
    edge_rows: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for row in rows:
        supplier = node_ref_from_relation(row, "supplier")
        buyer = node_ref_from_relation(row, "buyer")
        if supplier is None or buyer is None:
            continue

        for ref, side in [(supplier, "supplier"), (buyer, "buyer")]:
            doc_key = str(row.get("doc_key") or "")
            label_key = norm_company_key(ref.label)
            focal_doc = focal_alias_to_doc.get(label_key)
            existing = node_meta.setdefault(
                ref.node_id,
                {
                    "node_id": ref.node_id,
                    "label": ref.label,
                    "status": ref.status,
                    "entity_type": row.get(f"{side}_entity_type") or None,
                    "industry_scope": row.get(f"{side}_industry_scope") or None,
                    "document_ids": set(),
                    "focal_doc_ids": set(),
                },
            )
            if not existing.get("label"):
                existing["label"] = ref.label
            if doc_key:
                existing["document_ids"].add(doc_key)
            if focal_doc:
                existing["focal_doc_ids"].add(focal_doc)

        key = (supplier.node_id, buyer.node_id)
        agg = edge_rows.setdefault(
            key,
            {
                "source": supplier.node_id,
                "target": buyer.node_id,
                "supplier_label": supplier.label,
                "buyer_label": buyer.label,
                "weight": 0,
                "products": Counter(),
                "level1s": Counter(),
                "statuses": Counter(),
                "support_run_sum": 0,
                "documents": set(),
            },
        )
        agg["weight"] += 1
        product = row.get("product_level2") or row.get("product_level1") or row.get("product") or "未识别"
        agg["products"][str(product)] += 1
        if row.get("product_level1"):
            agg["level1s"][str(row["product_level1"])] += 1
        agg["statuses"][str(row.get("product_resolution_status") or "unknown")] += 1
        agg["support_run_sum"] += len(row.get("support_runs") or [])
        agg["documents"].add(str(row.get("doc_key") or ""))

    for node_id, meta in node_meta.items():
        document_ids = set(meta.pop("document_ids", set()))
        focal_doc_ids = set(meta.pop("focal_doc_ids", set()))
        graph.add_node(
            node_id,
            **meta,
            document_count=len(document_ids),
            focal_doc_count=len(focal_doc_ids),
            cross_doc_count=len(document_ids - focal_doc_ids),
            is_focal=bool(focal_doc_ids),
            document_ids=sorted(document_ids),
            focal_doc_ids=sorted(focal_doc_ids),
        )

    edge_export_rows: List[Dict[str, Any]] = []
    for agg in edge_rows.values():
        products = [name for name, _ in agg["products"].most_common()]
        level1s = [name for name, _ in agg["level1s"].most_common()]
        statuses = [name for name, _ in agg["statuses"].most_common()]
        graph.add_edge(
            agg["source"],
            agg["target"],
            weight=agg["weight"],
            distance=1.0 / agg["weight"] if agg["weight"] else 1.0,
            products=products,
            product_level1s=level1s,
            product_statuses=statuses,
            document_count=len(agg["documents"]),
            support_run_avg=round(agg["support_run_sum"] / agg["weight"], 4) if agg["weight"] else 0.0,
        )
        edge_export_rows.append(
            {
                "source": agg["source"],
                "target": agg["target"],
                "supplier_label": agg["supplier_label"],
                "buyer_label": agg["buyer_label"],
                "weight": agg["weight"],
                "document_count": len(agg["documents"]),
                "support_run_avg": round(agg["support_run_sum"] / agg["weight"], 4) if agg["weight"] else 0.0,
                "top_products": " | ".join(products[:5]),
                "top_level1s": " | ".join(level1s[:5]),
                "product_statuses": " | ".join(statuses[:5]),
            }
        )

    return graph, node_meta, sorted(edge_export_rows, key=lambda x: (-int(x["weight"]), x["supplier_label"], x["buyer_label"]))


def build_product_split_edge_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    acc: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for row in rows:
        supplier = node_ref_from_relation(row, "supplier")
        buyer = node_ref_from_relation(row, "buyer")
        if supplier is None or buyer is None:
            continue
        product_key = str(row.get("product_leaf_id") or row.get("product_level1_id") or row.get("product_level2") or row.get("product_level1") or row.get("product") or "unknown")
        key = (supplier.node_id, buyer.node_id, product_key)
        edge = acc.setdefault(
            key,
            {
                "source": supplier.node_id,
                "target": buyer.node_id,
                "product_key": product_key,
                "supplier_label": supplier.label,
                "buyer_label": buyer.label,
                "weight": 0,
                "documents": set(),
                "products": Counter(),
                "level1s": Counter(),
                "level2s": Counter(),
                "product_scopes": Counter(),
            },
        )
        edge["weight"] += 1
        edge["documents"].add(str(row.get("doc_key") or ""))
        edge["products"][str(row.get("product") or "")] += 1
        if row.get("product_level1"):
            edge["level1s"][str(row["product_level1"])] += 1
        if row.get("product_level2"):
            edge["level2s"][str(row["product_level2"])] += 1
        if row.get("product_scope"):
            edge["product_scopes"][str(row["product_scope"])] += 1
    out = []
    for edge in acc.values():
        out.append(
            {
                "source": edge["source"],
                "target": edge["target"],
                "product_key": edge["product_key"],
                "supplier_label": edge["supplier_label"],
                "buyer_label": edge["buyer_label"],
                "weight": edge["weight"],
                "document_count": len(edge["documents"]),
                "top_products": " | ".join(name for name, _ in edge["products"].most_common(5) if name),
                "top_level1s": " | ".join(name for name, _ in edge["level1s"].most_common(5)),
                "top_level2s": " | ".join(name for name, _ in edge["level2s"].most_common(5)),
                "product_scopes": " | ".join(name for name, _ in edge["product_scopes"].most_common(5)),
            }
        )
    return sorted(out, key=lambda x: (-int(x["weight"]), x["supplier_label"], x["buyer_label"], x["product_key"]))


def filter_rows_for_layered(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("product_scope") == MATERIAL_PRODUCT_SCOPE
        and row.get("product_level1") in LEVEL1_TO_STAGE
        and str(row.get("supplier_resolution_status") or "") in MATERIAL_COMPANY_STATUSES
        and str(row.get("buyer_resolution_status") or "") in MATERIAL_COMPANY_STATUSES
    ]


def filter_rows_for_company_graph(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        row
        for row in rows
        if str(row.get("supplier_resolution_status") or "") in MATERIAL_COMPANY_STATUSES
        and str(row.get("buyer_resolution_status") or "") in MATERIAL_COMPANY_STATUSES
    ]


def infer_node_stages(layered_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    supplied_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    bought_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    label_map: Dict[str, str] = {}

    for row in layered_rows:
        stage = LEVEL1_TO_STAGE.get(str(row.get("product_level1")))
        if not stage:
            continue
        supplier = node_ref_from_relation(row, "supplier")
        buyer = node_ref_from_relation(row, "buyer")
        if supplier:
            supplied_counts[supplier.node_id][stage] += 1
            label_map[supplier.node_id] = supplier.label
        if buyer:
            bought_counts[buyer.node_id][stage] += 1
            label_map[buyer.node_id] = buyer.label

    node_stage_map: Dict[str, Dict[str, Any]] = {}
    all_nodes = set(supplied_counts) | set(bought_counts)
    for node_id in all_nodes:
        supplied = supplied_counts.get(node_id, Counter())
        bought = bought_counts.get(node_id, Counter())
        if supplied:
            primary_stage = max(supplied.items(), key=lambda item: (item[1], item[0]))[0]
            reason = "dominant_supplier_stage"
        elif bought.get("cell_system", 0) > 0:
            primary_stage = "downstream_application"
            reason = "buyer_of_cell_system_without_core_supply"
        elif bought:
            primary_stage = max(bought.items(), key=lambda item: (item[1], item[0]))[0]
            reason = "dominant_buyer_stage"
        else:
            primary_stage = "unassigned"
            reason = "no_core_stage_signal"
        node_stage_map[node_id] = {
            "node_id": node_id,
            "label": label_map.get(node_id, node_id),
            "primary_stage": primary_stage,
            "primary_stage_label": STAGE_LABELS.get(primary_stage, primary_stage),
            "reason": reason,
            "supplied_stage_counts": dict(supplied),
            "bought_stage_counts": dict(bought),
        }
    return node_stage_map


def summarize_graph(graph: nx.DiGraph) -> Dict[str, Any]:
    weak_components = list(nx.weakly_connected_components(graph))
    strong_components = list(nx.strongly_connected_components(graph))
    largest_weak = max((len(c) for c in weak_components), default=0)
    largest_strong = max((len(c) for c in strong_components), default=0)
    density = nx.density(graph) if graph.number_of_nodes() > 1 else 0.0
    reciprocity = nx.reciprocity(graph)
    return {
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "density": round(float(density), 8),
        "weak_component_count": len(weak_components),
        "strong_component_count": len(strong_components),
        "largest_weak_component_size": largest_weak,
        "largest_strong_component_size": largest_strong,
        "reciprocity": None if reciprocity is None else round(float(reciprocity), 6),
    }


def compute_node_metrics(graph: nx.DiGraph) -> List[Dict[str, Any]]:
    if graph.number_of_nodes() == 0:
        return []

    weighted_in = dict(graph.in_degree(weight="weight"))
    weighted_out = dict(graph.out_degree(weight="weight"))
    indeg = dict(graph.in_degree())
    outdeg = dict(graph.out_degree())
    try:
        pagerank = nx.pagerank(graph, weight="weight")
    except ModuleNotFoundError:
        pagerank = _pagerank_python(graph, weight="weight")
    betweenness = nx.betweenness_centrality(graph, weight="distance", normalized=True)
    closeness_downstream = nx.closeness_centrality(graph.reverse(copy=True), distance="distance")
    closeness_upstream = nx.closeness_centrality(graph, distance="distance")
    hub_score, authority_score = weighted_hits(graph)
    laplacian = compute_laplacian_centrality(graph)
    supplier_hhi, customer_hhi = compute_hhi(graph)

    rows: List[Dict[str, Any]] = []
    for node_id, attrs in graph.nodes(data=True):
        rows.append(
            {
                "node_id": node_id,
                "label": attrs.get("label"),
                "status": attrs.get("status"),
                "entity_type": attrs.get("entity_type"),
                "industry_scope": attrs.get("industry_scope"),
                "is_focal": attrs.get("is_focal", False),
                "focal_doc_count": attrs.get("focal_doc_count", 0),
                "document_count": attrs.get("document_count", 0),
                "cross_doc_count": attrs.get("cross_doc_count", 0),
                "in_degree": indeg.get(node_id, 0),
                "out_degree": outdeg.get(node_id, 0),
                "weighted_in_degree": round(float(weighted_in.get(node_id, 0.0)), 6),
                "weighted_out_degree": round(float(weighted_out.get(node_id, 0.0)), 6),
                "pagerank": round(float(pagerank.get(node_id, 0.0)), 10),
                "betweenness": round(float(betweenness.get(node_id, 0.0)), 10),
                "closeness_downstream": round(float(closeness_downstream.get(node_id, 0.0)), 10),
                "closeness_upstream": round(float(closeness_upstream.get(node_id, 0.0)), 10),
                "hub_score": round(float(hub_score.get(node_id, 0.0)), 10),
                "authority_score": round(float(authority_score.get(node_id, 0.0)), 10),
                "laplacian": round(float(laplacian.get(node_id, 0.0)), 10),
                "supplier_hhi": round(float(supplier_hhi.get(node_id, 0.0)), 10),
                "customer_hhi": round(float(customer_hhi.get(node_id, 0.0)), 10),
            }
        )
    rows.sort(
        key=lambda row: (
            -float(row["weighted_out_degree"]),
            -float(row["weighted_in_degree"]),
            str(row["label"] or ""),
        )
    )
    return rows


def weighted_hits(graph: nx.DiGraph, max_iter: int = 1000, tol: float = 1.0e-10) -> Tuple[Dict[str, float], Dict[str, float]]:
    nodes = list(graph.nodes())
    if not nodes:
        return {}, {}
    hub = {node: 1.0 / len(nodes) for node in nodes}
    auth = {node: 1.0 / len(nodes) for node in nodes}
    for _ in range(max_iter):
        new_auth = {node: 0.0 for node in nodes}
        for src, dst, data in graph.edges(data=True):
            new_auth[dst] += hub[src] * float(data.get("weight", 1.0))
        auth_norm = sum(new_auth.values()) or 1.0
        new_auth = {node: value / auth_norm for node, value in new_auth.items()}

        new_hub = {node: 0.0 for node in nodes}
        for src, dst, data in graph.edges(data=True):
            new_hub[src] += new_auth[dst] * float(data.get("weight", 1.0))
        hub_norm = sum(new_hub.values()) or 1.0
        new_hub = {node: value / hub_norm for node, value in new_hub.items()}

        delta = sum(abs(new_hub[node] - hub[node]) + abs(new_auth[node] - auth[node]) for node in nodes)
        hub, auth = new_hub, new_auth
        if delta < tol:
            break
    return hub, auth


def compute_laplacian_centrality(graph: nx.DiGraph) -> Dict[str, float]:
    undirected = graph.to_undirected()
    baseline = laplacian_energy(undirected)
    if baseline <= 0:
        return {node: 0.0 for node in graph.nodes()}
    out: Dict[str, float] = {}
    for node in undirected.nodes():
        reduced = undirected.copy()
        reduced.remove_node(node)
        out[node] = max(0.0, (baseline - laplacian_energy(reduced)) / baseline)
    return out


def laplacian_energy(graph: nx.Graph) -> float:
    degree_by_node = dict(graph.degree(weight="weight"))
    degree_term = sum(float(value) ** 2 for value in degree_by_node.values())
    edge_term = 2.0 * sum(float(data.get("weight", 1.0)) ** 2 for _u, _v, data in graph.edges(data=True))
    return degree_term + edge_term


def compute_hhi(graph: nx.DiGraph) -> Tuple[Dict[str, float], Dict[str, float]]:
    supplier_hhi: Dict[str, float] = {}
    customer_hhi: Dict[str, float] = {}
    for node in graph.nodes():
        incoming = [float(data.get("weight", 1.0)) for _src, _dst, data in graph.in_edges(node, data=True)]
        outgoing = [float(data.get("weight", 1.0)) for _src, _dst, data in graph.out_edges(node, data=True)]
        supplier_hhi[node] = hhi(incoming)
        customer_hhi[node] = hhi(outgoing)
    return supplier_hhi, customer_hhi


def hhi(weights: List[float]) -> float:
    total = sum(weights)
    if total <= 0:
        return 0.0
    return sum((value / total) ** 2 for value in weights)


def build_stage_edge_matrix(layered_rows: List[Dict[str, Any]], node_stage_map: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    matrix: Counter[Tuple[str, str]] = Counter()
    for row in layered_rows:
        supplier = node_ref_from_relation(row, "supplier")
        buyer = node_ref_from_relation(row, "buyer")
        if supplier is None or buyer is None:
            continue
        src_stage = node_stage_map.get(supplier.node_id, {}).get("primary_stage", "unassigned")
        dst_stage = node_stage_map.get(buyer.node_id, {}).get("primary_stage", "unassigned")
        matrix[(src_stage, dst_stage)] += 1
    export_rows = []
    for (src, dst), value in sorted(matrix.items(), key=lambda item: (-item[1], item[0][0], item[0][1])):
        export_rows.append(
            {
                "source_stage": src,
                "source_stage_label": STAGE_LABELS.get(src, src),
                "target_stage": dst,
                "target_stage_label": STAGE_LABELS.get(dst, dst),
                "edge_weight_sum": value,
            }
        )
    return export_rows


def node_stage_summary(node_stage_map: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    counts = Counter(item["primary_stage"] for item in node_stage_map.values())
    return [
        {
            "stage": stage,
            "stage_label": STAGE_LABELS.get(stage, stage),
            "node_count": counts[stage],
        }
        for stage, _ in counts.most_common()
    ]


def removal_order(graph: nx.DiGraph, strategy: str, seed: int) -> List[str]:
    nodes = list(graph.nodes())
    if strategy == "random":
        rng = random.Random(seed)
        rng.shuffle(nodes)
        return nodes
    if strategy == "weighted_degree":
        return sorted(nodes, key=lambda node: (graph.in_degree(node, weight="weight") + graph.out_degree(node, weight="weight")), reverse=True)
    if strategy == "pagerank":
        try:
            pr = nx.pagerank(graph, weight="weight")
        except ModuleNotFoundError:
            pr = _pagerank_python(graph, weight="weight")
        return sorted(nodes, key=lambda node: pr.get(node, 0.0), reverse=True)
    if strategy == "betweenness":
        bc = nx.betweenness_centrality(graph, weight="distance", normalized=True)
        return sorted(nodes, key=lambda node: bc.get(node, 0.0), reverse=True)
    if strategy in {"hits_hub", "hits_authority"}:
        hub_score, authority_score = weighted_hits(graph)
        scores = hub_score if strategy == "hits_hub" else authority_score
        return sorted(nodes, key=lambda node: scores.get(node, 0.0), reverse=True)
    raise ValueError(strategy)


def component_fraction(graph: nx.DiGraph) -> float:
    if graph.number_of_nodes() == 0:
        return 0.0
    largest = max((len(c) for c in nx.weakly_connected_components(graph)), default=0)
    return largest / graph.number_of_nodes()


def run_robustness(graph: nx.DiGraph, random_seed: int, random_trials: int) -> Dict[str, Any]:
    baseline_nodes = graph.number_of_nodes()
    baseline_edges = graph.number_of_edges()
    strategies = [
        "random",
        "weighted_degree",
        "pagerank",
        "betweenness",
        "hits_hub",
        "hits_authority",
        "adaptive_weighted_degree",
        "adaptive_pagerank",
    ]
    results: Dict[str, List[Dict[str, Any]]] = {}

    for strategy in strategies:
        if strategy == "random":
            all_trials: List[List[Dict[str, Any]]] = []
            for trial in range(random_trials):
                order = removal_order(graph, strategy, seed=random_seed + trial)
                all_trials.append(_run_single_removal_path(graph, order, baseline_nodes, baseline_edges))
            averaged: List[Dict[str, Any]] = []
            for idx, frac in enumerate(ROBUSTNESS_FRACTIONS):
                giant_vals = [trial[idx]["largest_weak_component_fraction"] for trial in all_trials]
                edge_vals = [trial[idx]["remaining_edge_fraction"] for trial in all_trials]
                averaged.append(
                    {
                        "removed_fraction": frac,
                        "largest_weak_component_fraction": round(sum(giant_vals) / len(giant_vals), 6),
                        "remaining_edge_fraction": round(sum(edge_vals) / len(edge_vals), 6),
                    }
                )
            results[strategy] = averaged
        elif strategy.startswith("adaptive_"):
            results[strategy] = _run_adaptive_removal_path(graph, strategy.replace("adaptive_", ""), baseline_nodes, baseline_edges)
        else:
            order = removal_order(graph, strategy, seed=random_seed)
            results[strategy] = _run_single_removal_path(graph, order, baseline_nodes, baseline_edges)
    return results


def _run_single_removal_path(graph: nx.DiGraph, order: List[str], baseline_nodes: int, baseline_edges: int) -> List[Dict[str, Any]]:
    out = []
    for removed_fraction in ROBUSTNESS_FRACTIONS:
        remove_n = min(len(order), math.floor(baseline_nodes * removed_fraction))
        remaining = graph.copy()
        remaining.remove_nodes_from(order[:remove_n])
        out.append(
            {
                "removed_fraction": removed_fraction,
                "largest_weak_component_fraction": round(component_fraction(remaining), 6),
                "remaining_edge_fraction": round((remaining.number_of_edges() / baseline_edges) if baseline_edges else 0.0, 6),
            }
        )
    return out


def _run_adaptive_removal_path(graph: nx.DiGraph, base_strategy: str, baseline_nodes: int, baseline_edges: int) -> List[Dict[str, Any]]:
    checkpoints = [(min(baseline_nodes, math.floor(baseline_nodes * frac)), frac) for frac in ROBUSTNESS_FRACTIONS]
    max_remove = max((count for count, _frac in checkpoints), default=0)
    remaining = graph.copy()
    removed = 0
    out_by_removed: Dict[int, Dict[str, Any]] = {}
    if any(count == 0 for count, _frac in checkpoints):
        out_by_removed[0] = {
            "removed_fraction": 0.0,
            "largest_weak_component_fraction": round(component_fraction(remaining), 6),
            "remaining_edge_fraction": 1.0,
        }
    while removed < max_remove and remaining.number_of_nodes() > 0:
        order = removal_order(remaining, base_strategy, seed=0)
        if not order:
            break
        remaining.remove_node(order[0])
        removed += 1
        matching_fracs = [frac for count, frac in checkpoints if count == removed]
        if matching_fracs:
            out_by_removed[removed] = {
                "removed_fraction": matching_fracs[-1],
                "largest_weak_component_fraction": round(component_fraction(remaining), 6),
                "remaining_edge_fraction": round((remaining.number_of_edges() / baseline_edges) if baseline_edges else 0.0, 6),
            }
    rows = []
    for count, frac in checkpoints:
        row = dict(out_by_removed.get(count) or {
            "largest_weak_component_fraction": round(component_fraction(remaining), 6),
            "remaining_edge_fraction": round((remaining.number_of_edges() / baseline_edges) if baseline_edges else 0.0, 6),
        })
        row["removed_fraction"] = frac
        rows.append(row)
    return rows


def build_core_graph(graph: nx.DiGraph, k: int = 2) -> nx.DiGraph:
    if graph.number_of_nodes() == 0:
        return graph.copy()
    undirected = graph.to_undirected()
    undirected.remove_edges_from(nx.selfloop_edges(undirected))
    core_nodes = nx.k_core(undirected, k=k).nodes()
    return graph.subgraph(core_nodes).copy()


def top_rows(rows: List[Dict[str, Any]], key: str, n: int = 10) -> List[Dict[str, Any]]:
    return sorted(rows, key=lambda row: (-float(row[key]), str(row.get("label") or "")))[:n]


def row_by_node_id(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row["node_id"]): row for row in rows}


def write_markdown_summary(
    output_path: Path,
    input_run: Path,
    full_summary: Dict[str, Any],
    layered_summary: Dict[str, Any],
    full_core_summary: Dict[str, Any],
    layered_core_summary: Dict[str, Any],
    full_metrics: List[Dict[str, Any]],
    layered_metrics: List[Dict[str, Any]],
    stage_rows: List[Dict[str, Any]],
    stage_matrix_rows: List[Dict[str, Any]],
    layered_robustness: Dict[str, Any],
    layered_core_robustness: Dict[str, Any],
    layered_community_summary: List[Dict[str, Any]],
    layered_core_community_summary: List[Dict[str, Any]],
    ltm_scenarios: List[Dict[str, Any]],
    layered_core_ltm_scenarios: List[Dict[str, Any]],
    dependency_paths: Dict[str, Any],
    cross_doc_bias: List[Dict[str, Any]],
    high_hhi_risk_buyers: List[Dict[str, Any]],
) -> None:
    lines = []
    lines.append("# 网络分析总结")
    lines.append("")
    lines.append(f"- 输入目录：`{input_run}`")
    lines.append("- 诊断图口径：公司两端可入图的全部标准化关系")
    lines.append("- 材料图口径：在分析层过滤 `product_scope == lithium_core`，不使用 `scope=other` 兜底产品")
    lines.append("")
    lines.append("## 1. 诊断图")
    lines.append("")
    for key, value in full_summary.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("### Top 节点（按 weighted_out_degree）")
    lines.append("")
    for row in top_rows(full_metrics, "weighted_out_degree"):
        lines.append(f"- {row['label']}: out={row['weighted_out_degree']}, in={row['weighted_in_degree']}, cross_doc={row['cross_doc_count']}, focal={row['is_focal']}")
    lines.append("")
    lines.append("## 2. 材料主图")
    lines.append("")
    for key, value in layered_summary.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("### 阶段节点数")
    lines.append("")
    for row in stage_rows:
        lines.append(f"- {row['stage_label']}: {row['node_count']}")
    lines.append("")
    lines.append("### Top 节点（按 weighted_out_degree）")
    lines.append("")
    for row in top_rows(layered_metrics, "weighted_out_degree"):
        lines.append(f"- {row['label']}: stage={row.get('primary_stage_label')}, out={row['weighted_out_degree']}, in={row['weighted_in_degree']}, cross_doc={row['cross_doc_count']}, focal={row['is_focal']}")
    lines.append("")
    lines.append("### HITS 角色")
    lines.append("")
    lines.append("Hub score 高的节点更像核心供应商，authority score 高的节点更像核心采购/承接方。")
    lines.append("")
    lines.append("Top hub:")
    for row in top_rows(layered_metrics, "hub_score", n=8):
        lines.append(f"- {row['label']}: hub={row['hub_score']}, stage={row.get('primary_stage_label')}, cross_doc={row['cross_doc_count']}")
    lines.append("")
    lines.append("Top authority:")
    for row in top_rows(layered_metrics, "authority_score", n=8):
        lines.append(f"- {row['label']}: authority={row['authority_score']}, stage={row.get('primary_stage_label')}, cross_doc={row['cross_doc_count']}")
    lines.append("")
    lines.append("### 阶段间边权 Top")
    lines.append("")
    for row in stage_matrix_rows[:12]:
        lines.append(f"- {row['source_stage_label']} -> {row['target_stage_label']}: {row['edge_weight_sum']}")
    lines.append("")
    lines.append("## 3. 核心子图")
    lines.append("")
    lines.append("核心子图使用 undirected 2-core 口径，用于降低大量度为 1 的 provisional 末梢节点对鲁棒性结论的夸大。")
    lines.append("")
    lines.append("全量核心子图：")
    for key, value in full_core_summary.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("材料 2-core 核心子图：")
    for key, value in layered_core_summary.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## 4. 鲁棒性观察")
    lines.append("")
    lines.append("以下数值是删除 10% / 20% 节点后的最大弱连通分量占比。")
    for name, result in [("材料主图", layered_robustness), ("材料 2-core 核心图", layered_core_robustness)]:
        lines.append("")
        lines.append(f"{name}:")
        for strategy in [
            "random",
            "weighted_degree",
            "adaptive_weighted_degree",
            "pagerank",
            "adaptive_pagerank",
            "betweenness",
            "hits_hub",
            "hits_authority",
        ]:
            rows = result.get(strategy) or []
            row10 = next((row for row in rows if row["removed_fraction"] == 0.1), None)
            row20 = next((row for row in rows if row["removed_fraction"] == 0.2), None)
            if row10 and row20:
                lines.append(f"- {strategy}: 10%={row10['largest_weak_component_fraction']}, 20%={row20['largest_weak_component_fraction']}")
    lines.append("")
    lines.append("## 5. 社区与 LTM 场景")
    lines.append("")
    lines.append("Top material communities:")
    for community in layered_community_summary[:8]:
        lines.append(f"- community {community['community_id']}: nodes={community['node_count']}, type={community['community_type']}, stages={community['stage_counts']}")
    lines.append("")
    lines.append("Top material-core communities:")
    for community in layered_core_community_summary[:8]:
        lines.append(f"- community {community['community_id']}: nodes={community['node_count']}, type={community['community_type']}, stages={community['stage_counts']}")
    lines.append("")
    lines.append("Material LTM 场景:")
    for scenario in ltm_scenarios:
        seed_label = scenario["seed_node"]["label"]
        lines.append(f"- {seed_label} / {scenario['direction']}: failed={scenario['final_failed_count']}, fraction={scenario['final_failed_fraction']}, rounds={scenario['round_count']}")
    lines.append("")
    lines.append("Material-core LTM 场景:")
    for scenario in layered_core_ltm_scenarios:
        seed_label = scenario["seed_node"]["label"]
        lines.append(f"- {seed_label} / {scenario['direction']}: failed={scenario['final_failed_count']}, fraction={scenario['final_failed_fraction']}, rounds={scenario['round_count']}")
    lines.append("")
    lines.append("## 6. 关键依赖与偏差诊断")
    lines.append("")
    path_summary = dependency_paths.get("upstream_to_cell_system_paths", {})
    lines.append(f"- material-core upstream_resource -> cell_system simple paths cutoff={path_summary.get('cutoff')}: {path_summary.get('path_count')}")
    lines.append("- 高频供应链中段节点:")
    for row in path_summary.get("top_supply_chain_intermediate_nodes", [])[:8]:
        lines.append(f"- {row['label']}: path_count={row['path_count']}, stage={row.get('primary_stage_label')}, cross_doc={row.get('cross_doc_count')}")
    common = dependency_paths.get("catl_byd_common_suppliers", {})
    lines.append(f"- 宁德时代与比亚迪共同直接供应商数: {common.get('shared_supplier_count')}")
    for row in common.get("top_shared_suppliers", [])[:8]:
        lines.append(f"- {row['label']}: combined_edge_weight={row['combined_edge_weight']}, stage={row.get('primary_stage_label')}, cross_doc={row.get('cross_doc_count')}")
    lines.append("")
    lines.append("cross_doc 分组均值:")
    for row in cross_doc_bias:
        lines.append(f"- {row['graph_scope']} / {row['group']}: n={row['node_count']}, betweenness_mean={row['betweenness_mean']}, authority_mean={row['authority_score_mean']}, supplier_hhi_mean={row['supplier_hhi_mean']}")
    lines.append("")
    lines.append("高 supplier HHI 风险买方:")
    for row in high_hhi_risk_buyers[:10]:
        lines.append(f"- {row['label']}: supplier_hhi_ex_self={row['supplier_hhi_ex_self']}, in_ex_self={row['weighted_in_degree_ex_self']}, cross_doc={row['cross_doc_count']}, top_suppliers={row['top_suppliers']}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def enrich_metrics_with_stage(metrics: List[Dict[str, Any]], node_stage_map: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for row in metrics:
        stage = node_stage_map.get(row["node_id"], {})
        out.append(
            {
                **row,
                "primary_stage": stage.get("primary_stage"),
                "primary_stage_label": stage.get("primary_stage_label"),
                "stage_reason": stage.get("reason"),
            }
        )
    return out


def detect_communities(graph: nx.DiGraph, node_stage_map: Dict[str, Dict[str, Any]] | None = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    undirected = graph.to_undirected()
    if undirected.number_of_nodes() == 0:
        return [], []
    communities = nx.algorithms.community.louvain_communities(undirected, weight="weight", seed=42)
    node_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    for community_id, nodes in enumerate(sorted(communities, key=lambda c: (-len(c), sorted(c)[0]))):
        stage_counter = Counter()
        status_counter = Counter()
        labels = []
        for node_id in nodes:
            attrs = graph.nodes[node_id]
            labels.append(str(attrs.get("label") or node_id))
            status_counter[str(attrs.get("status") or "unknown")] += 1
            if node_stage_map is not None:
                stage = node_stage_map.get(node_id, {}).get("primary_stage", "unassigned")
            else:
                stage = "unassigned"
            stage_counter[str(stage)] += 1
            node_rows.append(
                {
                    "node_id": node_id,
                    "label": attrs.get("label"),
                    "community_id": community_id,
                    "primary_stage": stage,
                    "primary_stage_label": STAGE_LABELS.get(stage, stage),
                }
            )
        stage_count = sum(1 for _stage, count in stage_counter.items() if count > 0 and _stage != "unassigned")
        community_type = "vertical_integrated" if stage_count >= 3 else "horizontal_or_single_stage"
        summary_rows.append(
            {
                "community_id": community_id,
                "node_count": len(nodes),
                "community_type": community_type,
                "stage_counts": dict(stage_counter),
                "status_counts": dict(status_counter),
                "top_labels": labels[:12],
            }
        )
    return node_rows, summary_rows


def find_node_by_label(graph: nx.DiGraph, label: str) -> str | None:
    target_key = norm_company_key(label)
    for node_id, attrs in graph.nodes(data=True):
        if norm_company_key(attrs.get("label")) == target_key:
            return str(node_id)
    return None


def run_ltm_scenarios(graph: nx.DiGraph, node_stage_map: Dict[str, Dict[str, Any]] | None = None, threshold: float = LTM_THRESHOLD) -> List[Dict[str, Any]]:
    scenarios = []
    for label in SCENARIO_LABELS:
        seed = find_node_by_label(graph, label)
        if not seed:
            continue
        stage = node_stage_map.get(seed, {}).get("primary_stage") if node_stage_map else None
        directions = ["downstream"]
        if stage in {"cell_system", "downstream_application"} or "宁德时代" in label:
            directions.append("upstream")
        for direction in directions:
            scenarios.append(simulate_ltm(graph, seed, direction=direction, threshold=threshold))
    return scenarios


def simulate_ltm(graph: nx.DiGraph, seed: str, direction: str, threshold: float) -> Dict[str, Any]:
    failed = {seed}
    rounds = [
        {
            "round": 0,
            "new_failed_count": 1,
            "new_failed_nodes": [node_payload(graph, seed)],
        }
    ]
    round_no = 0
    while True:
        round_no += 1
        newly_failed = []
        for node in graph.nodes():
            if node in failed:
                continue
            if direction == "downstream":
                neighbors = list(graph.predecessors(node))
            elif direction == "upstream":
                neighbors = list(graph.successors(node))
            else:
                raise ValueError(direction)
            if not neighbors:
                continue
            affected = sum(1 for neighbor in neighbors if neighbor in failed)
            if affected / len(neighbors) >= threshold:
                newly_failed.append(node)
        if not newly_failed:
            break
        failed.update(newly_failed)
        rounds.append(
            {
                "round": round_no,
                "new_failed_count": len(newly_failed),
                "new_failed_nodes": [node_payload(graph, node) for node in newly_failed[:80]],
            }
        )
        if round_no >= 20:
            break
    seed_label = str(graph.nodes[seed].get("label") or seed)
    return {
        "scenario_id": f"{direction}_{seed}",
        "seed_node": node_payload(graph, seed),
        "direction": direction,
        "threshold": threshold,
        "final_failed_count": len(failed),
        "final_failed_fraction": round(len(failed) / graph.number_of_nodes(), 6) if graph.number_of_nodes() else 0.0,
        "round_count": len(rounds) - 1,
        "rounds": rounds,
        "story": f"{seed_label} 作为初始失效节点，沿 {('供应链下游' if direction == 'downstream' else '需求链上游')} 传播，最终影响 {len(failed)} 个节点。",
    }


def node_payload(graph: nx.DiGraph, node_id: str) -> Dict[str, Any]:
    attrs = graph.nodes[node_id]
    return {
        "node_id": node_id,
        "label": attrs.get("label"),
        "status": attrs.get("status"),
        "is_focal": attrs.get("is_focal", False),
        "cross_doc_count": attrs.get("cross_doc_count", 0),
    }


def analyze_dependency_paths(
    graph: nx.DiGraph,
    node_stage_map: Dict[str, Dict[str, Any]],
    metrics_by_node: Dict[str, Dict[str, Any]],
    cutoff: int = PATH_CUTOFF,
) -> Dict[str, Any]:
    upstream_nodes = [
        node_id
        for node_id in graph.nodes()
        if node_stage_map.get(node_id, {}).get("primary_stage") == "upstream_resource"
    ]
    cell_nodes = [
        node_id
        for node_id in graph.nodes()
        if node_stage_map.get(node_id, {}).get("primary_stage") == "cell_system"
    ]
    intermediate_counts: Counter[str] = Counter()
    pair_rows = []
    sample_paths = []
    total_paths = 0
    for source in sorted(upstream_nodes, key=lambda node: str(graph.nodes[node].get("label") or node)):
        for target in sorted(cell_nodes, key=lambda node: str(graph.nodes[node].get("label") or node)):
            path_count = 0
            try:
                iterator = nx.all_simple_paths(graph, source=source, target=target, cutoff=cutoff)
                for path in iterator:
                    path_count += 1
                    total_paths += 1
                    for node_id in path[1:-1]:
                        intermediate_counts[node_id] += 1
                    if len(sample_paths) < 30:
                        sample_paths.append([node_label(graph, node_id) for node_id in path])
            except nx.NetworkXNoPath:
                continue
            if path_count:
                pair_rows.append(
                    {
                        "source": source,
                        "source_label": node_label(graph, source),
                        "target": target,
                        "target_label": node_label(graph, target),
                        "path_count": path_count,
                    }
                )

    top_intermediate_nodes = []
    top_supply_chain_intermediate_nodes = []
    for node_id, count in intermediate_counts.most_common(30):
        metric = metrics_by_node.get(node_id, {})
        stage = node_stage_map.get(node_id, {})
        payload = {
            "node_id": node_id,
            "label": node_label(graph, node_id),
            "path_count": count,
            "primary_stage": stage.get("primary_stage"),
            "primary_stage_label": stage.get("primary_stage_label"),
            "cross_doc_count": metric.get("cross_doc_count", graph.nodes[node_id].get("cross_doc_count", 0)),
            "betweenness": metric.get("betweenness", 0.0),
        }
        top_intermediate_nodes.append(payload)
        if stage.get("primary_stage") in {
            "metal_raw_material",
            "lithium_salt",
            "precursor_inputs",
            "cathode_precursor",
            "cathode_material",
            "anode_material",
            "components",
            "separator",
            "electrolyte",
            "recycling",
        }:
            top_supply_chain_intermediate_nodes.append(payload)

    return {
        "upstream_to_cell_system_paths": {
            "cutoff": cutoff,
            "source_count": len(upstream_nodes),
            "target_count": len(cell_nodes),
            "path_count": total_paths,
            "pair_path_counts": sorted(pair_rows, key=lambda row: (-row["path_count"], row["source_label"], row["target_label"])),
            "top_intermediate_nodes": top_intermediate_nodes,
            "top_supply_chain_intermediate_nodes": top_supply_chain_intermediate_nodes[:30],
            "sample_paths": sample_paths,
        },
        "catl_byd_common_suppliers": analyze_common_suppliers(
            graph,
            node_stage_map=node_stage_map,
            metrics_by_node=metrics_by_node,
            buyer_labels=["宁德时代新能源科技股份有限公司", "比亚迪股份有限公司"],
        ),
    }


def analyze_common_suppliers(
    graph: nx.DiGraph,
    node_stage_map: Dict[str, Dict[str, Any]],
    metrics_by_node: Dict[str, Dict[str, Any]],
    buyer_labels: List[str],
) -> Dict[str, Any]:
    buyer_ids = [find_node_by_label(graph, label) for label in buyer_labels]
    if any(node_id is None for node_id in buyer_ids):
        return {
            "buyer_labels": buyer_labels,
            "buyer_node_ids": buyer_ids,
            "shared_supplier_count": 0,
            "top_shared_suppliers": [],
        }
    supplier_sets = [set(graph.predecessors(str(node_id))) for node_id in buyer_ids]
    shared_suppliers = set.intersection(*supplier_sets) if supplier_sets else set()
    rows = []
    for supplier in shared_suppliers:
        edge_weights = []
        for buyer in buyer_ids:
            edge_weights.append(float(graph.edges[supplier, str(buyer)].get("weight", 1.0)))
        metric = metrics_by_node.get(supplier, {})
        stage = node_stage_map.get(supplier, {})
        rows.append(
            {
                "node_id": supplier,
                "label": node_label(graph, supplier),
                "primary_stage": stage.get("primary_stage"),
                "primary_stage_label": stage.get("primary_stage_label"),
                "cross_doc_count": metric.get("cross_doc_count", graph.nodes[supplier].get("cross_doc_count", 0)),
                "supplier_hhi": metric.get("supplier_hhi", 0.0),
                "customer_hhi": metric.get("customer_hhi", 0.0),
                "combined_edge_weight": round(sum(edge_weights), 6),
                "edge_weights_to_buyers": dict(zip(buyer_labels, edge_weights)),
            }
        )
    rows.sort(key=lambda row: (-float(row["combined_edge_weight"]), -int(row["cross_doc_count"]), str(row["label"])))
    return {
        "buyer_labels": buyer_labels,
        "buyer_node_ids": buyer_ids,
        "shared_supplier_count": len(rows),
        "top_shared_suppliers": rows,
    }


def analyze_cross_doc_bias(metrics_by_scope: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    rows = []
    metric_names = ["betweenness", "authority_score", "hub_score", "supplier_hhi", "customer_hhi", "laplacian"]
    for scope, metrics in metrics_by_scope.items():
        for group_name, group_rows in [
            ("cross_doc>=3", [row for row in metrics if int(row.get("cross_doc_count") or 0) >= HIGH_CROSS_DOC_THRESHOLD]),
            ("cross_doc<3", [row for row in metrics if int(row.get("cross_doc_count") or 0) < HIGH_CROSS_DOC_THRESHOLD]),
        ]:
            payload = {
                "graph_scope": scope,
                "group": group_name,
                "node_count": len(group_rows),
            }
            for metric_name in metric_names:
                values = [float(row.get(metric_name) or 0.0) for row in group_rows]
                payload[f"{metric_name}_mean"] = round(mean(values), 10)
                payload[f"{metric_name}_median"] = round(median(values), 10)
            rows.append(payload)
    rows.extend(cross_doc_metric_contrasts(rows))
    return rows


def cross_doc_metric_contrasts(group_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    metric_names = ["betweenness", "authority_score", "hub_score", "supplier_hhi", "customer_hhi", "laplacian"]
    by_scope = defaultdict(dict)
    for row in group_rows:
        by_scope[row["graph_scope"]][row["group"]] = row
    contrasts = []
    for scope, groups in by_scope.items():
        high = groups.get("cross_doc>=3")
        low = groups.get("cross_doc<3")
        if not high or not low:
            continue
        payload = {
            "graph_scope": scope,
            "group": "contrast_high_minus_low",
            "node_count": "",
        }
        for metric_name in metric_names:
            high_value = float(high.get(f"{metric_name}_mean") or 0.0)
            low_value = float(low.get(f"{metric_name}_mean") or 0.0)
            payload[f"{metric_name}_mean"] = round(high_value - low_value, 10)
            payload[f"{metric_name}_median"] = ""
        contrasts.append(payload)
    return contrasts


def identify_high_supplier_hhi_buyers(
    graph: nx.DiGraph,
    node_stage_map: Dict[str, Dict[str, Any]],
    metrics: List[Dict[str, Any]],
    hhi_threshold: float = HIGH_SUPPLIER_HHI_THRESHOLD,
    cross_doc_threshold: int = HIGH_CROSS_DOC_THRESHOLD,
) -> List[Dict[str, Any]]:
    rows = []
    for metric in metrics:
        node_id = str(metric["node_id"])
        if node_id not in graph:
            continue
        nonself_in_edges = [
            (supplier, data)
            for supplier, _buyer, data in graph.in_edges(node_id, data=True)
            if supplier != node_id
        ]
        nonself_weights = [float(data.get("weight", 1.0)) for _supplier, data in nonself_in_edges]
        nonself_in_weight = sum(nonself_weights)
        supplier_hhi_ex_self = hhi(nonself_weights)
        if nonself_in_weight <= 0:
            continue
        if supplier_hhi_ex_self < hhi_threshold:
            continue
        if int(metric.get("cross_doc_count") or 0) < cross_doc_threshold:
            continue
        suppliers = []
        for supplier, data in sorted(nonself_in_edges, key=lambda edge: -float(edge[1].get("weight", 1.0)))[:8]:
            suppliers.append(f"{node_label(graph, supplier)}({int(data.get('weight', 1))})")
        stage = node_stage_map.get(node_id, {})
        rows.append(
            {
                "node_id": node_id,
                "label": metric.get("label"),
                "primary_stage": stage.get("primary_stage"),
                "primary_stage_label": stage.get("primary_stage_label"),
                "supplier_hhi_ex_self": round(supplier_hhi_ex_self, 10),
                "weighted_in_degree_ex_self": round(nonself_in_weight, 6),
                "raw_supplier_hhi": metric.get("supplier_hhi"),
                "raw_weighted_in_degree": metric.get("weighted_in_degree"),
                "cross_doc_count": metric.get("cross_doc_count"),
                "is_focal": metric.get("is_focal"),
                "top_suppliers": " | ".join(suppliers),
            }
        )
    rows.sort(key=lambda row: (-float(row["supplier_hhi_ex_self"]), -float(row["weighted_in_degree_ex_self"]), str(row["label"])))
    return rows


def build_focal_company_audit(graphs: Dict[str, nx.DiGraph], doc_subjects: Dict[str, set[str]]) -> List[Dict[str, Any]]:
    rows = []
    for graph_scope, graph in graphs.items():
        node_keys = {
            node_id: norm_company_key(attrs.get("label"))
            for node_id, attrs in graph.nodes(data=True)
        }
        for doc_key, aliases in sorted(doc_subjects.items()):
            matches = [
                {
                    "node_id": node_id,
                    "label": node_label(graph, node_id),
                }
                for node_id, key in node_keys.items()
                if key in aliases
            ]
            rows.append(
                {
                    "graph_scope": graph_scope,
                    "doc_key": doc_key,
                    "alias_count": len(aliases),
                    "matched_node_count": len(matches),
                    "matched_node_ids": " | ".join(match["node_id"] for match in matches),
                    "matched_node_labels": " | ".join(match["label"] for match in matches),
                }
            )
    return rows


def node_label(graph: nx.DiGraph, node_id: str) -> str:
    return str(graph.nodes[node_id].get("label") or node_id)


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def median(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def node_metric_fields(include_stage: bool) -> List[str]:
    base = ["node_id", "label", "status", "entity_type", "industry_scope"]
    if include_stage:
        base.extend(["primary_stage", "primary_stage_label", "stage_reason"])
    base.extend(
        [
            "is_focal",
            "focal_doc_count",
            "document_count",
            "cross_doc_count",
            "in_degree",
            "out_degree",
            "weighted_in_degree",
            "weighted_out_degree",
            "pagerank",
            "betweenness",
            "closeness_downstream",
            "closeness_upstream",
            "hub_score",
            "authority_score",
            "laplacian",
            "supplier_hhi",
            "customer_hhi",
        ]
    )
    return base


def main() -> int:
    args = parse_args()
    input_run = Path(args.input_run).resolve()
    output_root = Path(args.output_root).resolve()
    run_id = input_run.name
    output_dir = output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = load_relationship_rows(input_run)
    focal_alias_to_doc, doc_subjects = load_focal_index(input_run)
    company_rows = filter_rows_for_company_graph(all_rows)
    layered_rows = filter_rows_for_layered(all_rows)

    full_graph, _full_node_meta, full_edge_rows = aggregate_edges(company_rows, focal_alias_to_doc)
    layered_graph, _layered_node_meta, layered_edge_rows = aggregate_edges(layered_rows, focal_alias_to_doc)
    product_split_edge_rows = build_product_split_edge_rows(layered_rows)
    full_core_graph = build_core_graph(full_graph, k=2)
    layered_core_graph = build_core_graph(layered_graph, k=2)

    full_summary = summarize_graph(full_graph)
    layered_summary = summarize_graph(layered_graph)
    full_core_summary = summarize_graph(full_core_graph)
    layered_core_summary = summarize_graph(layered_core_graph)
    full_metrics = compute_node_metrics(full_graph)
    node_stage_map = infer_node_stages(layered_rows)
    layered_metrics = enrich_metrics_with_stage(compute_node_metrics(layered_graph), node_stage_map)
    layered_core_metrics = enrich_metrics_with_stage(compute_node_metrics(layered_core_graph), node_stage_map)
    layered_core_metrics_by_node = row_by_node_id(layered_core_metrics)
    stage_rows = node_stage_summary(node_stage_map)
    stage_matrix_rows = build_stage_edge_matrix(layered_rows, node_stage_map)
    full_robustness = run_robustness(full_graph, random_seed=args.random_seed, random_trials=args.random_trials)
    layered_robustness = run_robustness(layered_graph, random_seed=args.random_seed, random_trials=args.random_trials)
    full_core_robustness = run_robustness(full_core_graph, random_seed=args.random_seed, random_trials=args.random_trials)
    layered_core_robustness = run_robustness(layered_core_graph, random_seed=args.random_seed, random_trials=args.random_trials)
    full_community_nodes, full_community_summary = detect_communities(full_graph)
    layered_community_nodes, layered_community_summary = detect_communities(layered_graph, node_stage_map=node_stage_map)
    layered_core_community_nodes, layered_core_community_summary = detect_communities(layered_core_graph, node_stage_map=node_stage_map)
    ltm_scenarios = run_ltm_scenarios(layered_graph, node_stage_map=node_stage_map, threshold=LTM_THRESHOLD)
    layered_core_ltm_scenarios = run_ltm_scenarios(layered_core_graph, node_stage_map=node_stage_map, threshold=LTM_THRESHOLD)
    dependency_paths = analyze_dependency_paths(layered_core_graph, node_stage_map=node_stage_map, metrics_by_node=layered_core_metrics_by_node)
    cross_doc_bias = analyze_cross_doc_bias(
        {
            "material_graph": layered_metrics,
            "material_core_2_graph": layered_core_metrics,
        }
    )
    high_hhi_risk_buyers = identify_high_supplier_hhi_buyers(
        layered_core_graph,
        node_stage_map=node_stage_map,
        metrics=layered_core_metrics,
    )
    focal_company_audit = build_focal_company_audit(
        {
            "all_company_graph": full_graph,
            "material_graph": layered_graph,
            "material_core_2_graph": layered_core_graph,
        },
        doc_subjects=doc_subjects,
    )

    run_meta = {
        "input_run": str(input_run),
        "output_dir": str(output_dir),
        "normalized_relationship_count": len(all_rows),
        "company_graph_relationship_count": len(company_rows),
        "material_scope": MATERIAL_PRODUCT_SCOPE,
        "material_relationship_count": len(layered_rows),
        "material_product_split_edge_count": len(product_split_edge_rows),
        "stage_mapping": LEVEL1_TO_STAGE,
        "focal_alias_count": len(focal_alias_to_doc),
        "ltm_threshold": LTM_THRESHOLD,
        "path_cutoff": PATH_CUTOFF,
        "high_cross_doc_threshold": HIGH_CROSS_DOC_THRESHOLD,
        "high_supplier_hhi_threshold": HIGH_SUPPLIER_HHI_THRESHOLD,
        "random_seed": args.random_seed,
        "random_trials": args.random_trials,
    }

    write_json(output_dir / "run_meta.json", run_meta)
    write_json(output_dir / "all_company_graph" / "summary.json", full_summary)
    write_json(output_dir / "material_graph" / "summary.json", layered_summary)
    write_json(output_dir / "all_company_core_graph" / "summary.json", full_core_summary)
    write_json(output_dir / "material_core_2_graph" / "summary.json", layered_core_summary)
    write_json(output_dir / "all_company_graph" / "robustness.json", full_robustness)
    write_json(output_dir / "material_graph" / "robustness.json", layered_robustness)
    write_json(output_dir / "all_company_core_graph" / "robustness.json", full_core_robustness)
    write_json(output_dir / "material_core_2_graph" / "robustness.json", layered_core_robustness)
    write_json(output_dir / "material_graph" / "node_stage_assignments.json", list(node_stage_map.values()))
    write_json(output_dir / "material_graph" / "stage_edge_matrix.json", stage_matrix_rows)
    write_json(output_dir / "material_graph" / "stage_node_counts.json", stage_rows)
    write_json(output_dir / "all_company_graph" / "community_summary.json", full_community_summary)
    write_json(output_dir / "material_graph" / "community_summary.json", layered_community_summary)
    write_json(output_dir / "material_core_2_graph" / "community_summary.json", layered_core_community_summary)
    write_json(output_dir / "material_graph" / "ltm_scenarios.json", ltm_scenarios)
    write_json(output_dir / "material_core_2_graph" / "ltm_scenarios.json", layered_core_ltm_scenarios)
    write_json(output_dir / "material_core_2_graph" / "dependency_paths.json", dependency_paths)
    write_json(output_dir / "diagnostics" / "cross_doc_bias.json", cross_doc_bias)
    write_json(output_dir / "diagnostics" / "focal_company_audit.json", focal_company_audit)
    write_json(output_dir / "material_core_2_graph" / "high_supplier_hhi_risk_buyers.json", high_hhi_risk_buyers)

    write_csv(
        output_dir / "all_company_graph" / "node_metrics.csv",
        full_metrics,
        node_metric_fields(include_stage=False),
    )
    write_csv(
        output_dir / "material_graph" / "node_metrics.csv",
        layered_metrics,
        node_metric_fields(include_stage=True),
    )
    write_csv(
        output_dir / "material_core_2_graph" / "node_metrics.csv",
        layered_core_metrics,
        node_metric_fields(include_stage=True),
    )
    write_csv(
        output_dir / "all_company_graph" / "community_nodes.csv",
        full_community_nodes,
        ["node_id", "label", "community_id", "primary_stage", "primary_stage_label"],
    )
    write_csv(
        output_dir / "material_graph" / "community_nodes.csv",
        layered_community_nodes,
        ["node_id", "label", "community_id", "primary_stage", "primary_stage_label"],
    )
    write_csv(
        output_dir / "material_core_2_graph" / "community_nodes.csv",
        layered_core_community_nodes,
        ["node_id", "label", "community_id", "primary_stage", "primary_stage_label"],
    )
    write_csv(
        output_dir / "all_company_graph" / "company_pair_edges.csv",
        full_edge_rows,
        ["source", "target", "supplier_label", "buyer_label", "weight", "document_count", "support_run_avg", "top_products", "top_level1s", "product_statuses"],
    )
    write_csv(
        output_dir / "material_graph" / "company_pair_edges.csv",
        layered_edge_rows,
        ["source", "target", "supplier_label", "buyer_label", "weight", "document_count", "support_run_avg", "top_products", "top_level1s", "product_statuses"],
    )
    write_csv(
        output_dir / "material_graph" / "product_split_edges.csv",
        product_split_edge_rows,
        ["source", "target", "product_key", "supplier_label", "buyer_label", "weight", "document_count", "top_products", "top_level1s", "top_level2s", "product_scopes"],
    )
    write_csv(
        output_dir / "material_graph" / "node_stage_assignments.csv",
        list(node_stage_map.values()),
        ["node_id", "label", "primary_stage", "primary_stage_label", "reason", "supplied_stage_counts", "bought_stage_counts"],
    )
    write_csv(
        output_dir / "material_graph" / "stage_edge_matrix.csv",
        stage_matrix_rows,
        ["source_stage", "source_stage_label", "target_stage", "target_stage_label", "edge_weight_sum"],
    )
    write_csv(
        output_dir / "material_graph" / "stage_node_counts.csv",
        stage_rows,
        ["stage", "stage_label", "node_count"],
    )
    write_csv(
        output_dir / "diagnostics" / "cross_doc_bias.csv",
        cross_doc_bias,
        [
            "graph_scope",
            "group",
            "node_count",
            "betweenness_mean",
            "betweenness_median",
            "authority_score_mean",
            "authority_score_median",
            "hub_score_mean",
            "hub_score_median",
            "supplier_hhi_mean",
            "supplier_hhi_median",
            "customer_hhi_mean",
            "customer_hhi_median",
            "laplacian_mean",
            "laplacian_median",
        ],
    )
    write_csv(
        output_dir / "diagnostics" / "focal_company_audit.csv",
        focal_company_audit,
        ["graph_scope", "doc_key", "alias_count", "matched_node_count", "matched_node_ids", "matched_node_labels"],
    )
    write_csv(
        output_dir / "material_core_2_graph" / "high_supplier_hhi_risk_buyers.csv",
        high_hhi_risk_buyers,
        ["node_id", "label", "primary_stage", "primary_stage_label", "supplier_hhi_ex_self", "weighted_in_degree_ex_self", "raw_supplier_hhi", "raw_weighted_in_degree", "cross_doc_count", "is_focal", "top_suppliers"],
    )

    write_markdown_summary(
        output_dir / "summary.md",
        input_run=input_run,
        full_summary=full_summary,
        layered_summary=layered_summary,
        full_core_summary=full_core_summary,
        layered_core_summary=layered_core_summary,
        full_metrics=full_metrics,
        layered_metrics=layered_metrics,
        stage_rows=stage_rows,
        stage_matrix_rows=stage_matrix_rows,
        layered_robustness=layered_robustness,
        layered_core_robustness=layered_core_robustness,
        layered_community_summary=layered_community_summary,
        layered_core_community_summary=layered_core_community_summary,
        ltm_scenarios=ltm_scenarios,
        layered_core_ltm_scenarios=layered_core_ltm_scenarios,
        dependency_paths=dependency_paths,
        cross_doc_bias=cross_doc_bias,
        high_hhi_risk_buyers=high_hhi_risk_buyers,
    )

    print(f"output={output_dir}")
    print(f"all_company_graph_nodes={full_graph.number_of_nodes()} all_company_graph_edges={full_graph.number_of_edges()}")
    print(f"material_graph_nodes={layered_graph.number_of_nodes()} material_graph_edges={layered_graph.number_of_edges()}")
    print(f"material_core_2_nodes={layered_core_graph.number_of_nodes()} material_core_2_edges={layered_core_graph.number_of_edges()}")
    print(f"ltm_scenarios={len(ltm_scenarios)}")
    print(f"material_core_ltm_scenarios={len(layered_core_ltm_scenarios)}")
    print(f"high_hhi_risk_buyers={len(high_hhi_risk_buyers)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
