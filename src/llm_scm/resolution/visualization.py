from __future__ import annotations

import html as html_lib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from llm_scm.common.normalize_text import stable_hash


MATERIAL_COMPANY_STATUSES = {"matched_entity", "matched_group_only", "candidate_new_entity"}
MATERIAL_PRODUCT_STATUSES = {"matched_level2", "matched_level1", "lithium_other"}


def _node_meta_from_relation(row: Dict[str, Any], side: str) -> Tuple[str | None, str | None, str]:
    analysis_id = row.get(f"{side}_analysis_node_id")
    entity_id = row.get(f"{side}_entity_id")
    node_id = analysis_id or entity_id
    label = (
        row.get(f"{side}_analysis_node_name")
        or row.get(f"{side}_entity_name")
        or row.get(side)
    )
    status = str(row.get(f"{side}_resolution_status") or "unknown")
    if not node_id or not label:
        return None, None, status
    return str(node_id), str(label), status


def build_graph_payload(
    normalized_relationships: List[Dict[str, Any]],
    company_registry: List[Dict[str, Any]],
    mode: str = "material",
) -> Dict[str, Any]:
    if mode not in {"material", "material_core_2"}:
        raise ValueError(f"unsupported graph mode: {mode}")
    registry_by_analysis = {
        str(row.get("analysis_node_id") or row["company_id"]): row
        for row in company_registry
    }
    registry_by_company = {
        str(row["company_id"]): row
        for row in company_registry
    }
    nodes: Dict[str, Dict[str, Any]] = {}
    edge_acc: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    node_relation_counts: Dict[str, int] = defaultdict(int)

    for row in normalized_relationships:
        supplier_status = str(row.get("supplier_resolution_status") or "unknown")
        buyer_status = str(row.get("buyer_resolution_status") or "unknown")
        product_status = str(row.get("product_resolution_status") or "unknown")
        if supplier_status not in MATERIAL_COMPANY_STATUSES or buyer_status not in MATERIAL_COMPANY_STATUSES:
            continue
        if product_status not in MATERIAL_PRODUCT_STATUSES:
            continue
        source_id, source_label, source_status = _node_meta_from_relation(row, "supplier")
        target_id, target_label, target_status = _node_meta_from_relation(row, "buyer")
        if not source_id or not target_id:
            continue
        for node_id, label, status in [(source_id, source_label, source_status), (target_id, target_label, target_status)]:
            reg = registry_by_analysis.get(node_id) or registry_by_company.get(node_id) or {}
            nodes.setdefault(
                node_id,
                {
                    "id": node_id,
                    "label": label,
                    "status": status,
                    "entity_type": reg.get("entity_type", "unknown"),
                    "industry_scope": reg.get("industry_scope", "unknown"),
                },
            )
        node_relation_counts[source_id] += 1
        node_relation_counts[target_id] += 1

        product_label = str(row.get("product_level2") or row.get("product_level1") or row.get("product") or "未识别产品")
        level1_label = str(row.get("product_level1") or "")
        level2_label = str(row.get("product_level2") or "")
        product_key = str(row.get("product_leaf_id") or row.get("product_level1_id") or product_label)
        edge_key = (source_id, target_id, product_key)
        edge_row = edge_acc.setdefault(
            edge_key,
            {
                "edge_id": stable_hash("gedge", source_id, target_id, product_key),
                "from": source_id,
                "to": target_id,
                "product_key": product_key,
                "supplier_label": source_label,
                "buyer_label": target_label,
                "products": set(),
                "product_level1s": set(),
                "product_level2s": set(),
                "raw_products": set(),
                "company_statuses": {source_status, target_status},
                "product_statuses": {product_status},
                "count": 0,
            },
        )
        edge_row["count"] += 1
        edge_row["products"].add(product_label)
        if level1_label:
            edge_row["product_level1s"].add(level1_label)
        if level2_label:
            edge_row["product_level2s"].add(level2_label)
        if row.get("product"):
            edge_row["raw_products"].add(str(row["product"]))
        edge_row["product_statuses"].add(str(row.get("product_resolution_status") or "unknown"))

    for node_id, node in nodes.items():
        relation_count = int(node_relation_counts.get(node_id) or 0)
        node["relation_count"] = relation_count

    edges: List[Dict[str, Any]] = []
    for edge in edge_acc.values():
        products = sorted(edge["products"])
        edges.append(
            {
                "edge_id": edge["edge_id"],
                "from": edge["from"],
                "to": edge["to"],
                "product_key": edge["product_key"],
                "supplier_label": edge["supplier_label"],
                "buyer_label": edge["buyer_label"],
                "label": ", ".join(products[:3]) if products else "关系",
                "count": edge["count"],
                "products": products,
                "product_level1s": sorted(edge["product_level1s"]),
                "product_level2s": sorted(edge["product_level2s"]),
                "raw_products": sorted(edge["raw_products"]),
                "product_statuses": sorted(edge["product_statuses"]),
                "company_statuses": sorted(edge["company_statuses"]),
                "high_quality": True,
            }
        )
    edges.sort(key=lambda row: (-int(row["count"]), str(row["from"]), str(row["to"]), str(row["product_key"])))
    if mode == "material_core_2":
        nodes, edges = _filter_to_core_2(nodes, edges)
    company_label_to_ids: Dict[str, List[str]] = defaultdict(list)
    product_level2_by_level1: Dict[str, set[str]] = defaultdict(set)
    for node in nodes.values():
        company_label_to_ids[str(node["label"])].append(str(node["id"]))
    for edge in edges:
        for level1 in edge.get("product_level1s") or []:
            for level2 in edge.get("product_level2s") or []:
                product_level2_by_level1[str(level1)].add(str(level2))
    return {
        "nodes": sorted(nodes.values(), key=lambda row: str(row["label"])),
        "edges": edges,
        "company_options": sorted({row["label"] for row in nodes.values()}),
        "company_label_to_ids": {key: sorted(value) for key, value in company_label_to_ids.items()},
        "product_level1_options": sorted({item for row in edges for item in row["product_level1s"]}),
        "product_level2_options": sorted({item for row in edges for item in row["product_level2s"]}),
        "product_level2_by_level1": {key: sorted(value) for key, value in product_level2_by_level1.items()},
    }


def _filter_to_core_2(
    nodes: Dict[str, Dict[str, Any]],
    edges: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    active = set(nodes.keys())
    while True:
        neighbors: Dict[str, set[str]] = {node_id: set() for node_id in active}
        for edge in edges:
            source = str(edge["from"])
            target = str(edge["to"])
            if source not in active or target not in active or source == target:
                continue
            neighbors[source].add(target)
            neighbors[target].add(source)
        remove = {node_id for node_id, refs in neighbors.items() if len(refs) < 2}
        if not remove:
            break
        active -= remove
    core_edges = [edge for edge in edges if str(edge["from"]) in active and str(edge["to"]) in active]
    relation_counts: Dict[str, int] = defaultdict(int)
    for edge in core_edges:
        relation_counts[str(edge["from"])] += 1
        relation_counts[str(edge["to"])] += 1
    core_nodes = {node_id: {**nodes[node_id], "relation_count": relation_counts.get(node_id, 0)} for node_id in active}
    return core_nodes, core_edges


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"></script>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; background:#f5f7fa; color:#1a1a2e; overflow:hidden; height:100vh; }

/* ── 整体布局 ── */
#app { display:flex; height:100vh; }
#sidebar { width:340px; min-width:340px; background:#fff; border-right:1px solid #e0e4e8; display:flex; flex-direction:column; overflow:hidden; z-index:10; }
#sidebar.collapsed { width:0; min-width:0; overflow:hidden; }
#main { flex:1; display:flex; flex-direction:column; position:relative; }

/* ── 顶栏 ── */
#topbar { background:#fff; padding:10px 20px; border-bottom:1px solid #e0e4e8; display:flex; align-items:center; gap:14px; flex-shrink:0; }
#topbar h1 { font-size:16px; font-weight:600; white-space:nowrap; }
#topbar .desc { font-size:13px; color:#666; flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
#statsBar { font-size:13px; color:#444; white-space:nowrap; background:#eef1f5; padding:4px 12px; border-radius:4px; }
#toggleSidebar { background:none; border:1px solid #ccc; border-radius:4px; padding:4px 10px; cursor:pointer; font-size:14px; color:#555; }
#toggleSidebar:hover { background:#f0f0f0; }

/* ── 图表区域 ── */
#chartWrap { flex:1; position:relative; }
#chart { width:100%; height:100%; }

/* ── 侧边栏 ── */
.sidebar-header { padding:14px 16px 10px; border-bottom:1px solid #eee; display:flex; justify-content:space-between; align-items:center; flex-shrink:0; }
.sidebar-header h2 { font-size:15px; font-weight:600; }
.sidebar-body { flex:1; overflow-y:auto; padding:0; }
.filter-section { border-bottom:1px solid #f0f0f0; }
.filter-section-header { padding:10px 16px; cursor:pointer; display:flex; align-items:center; justify-content:space-between; user-select:none; }
.filter-section-header:hover { background:#f8f9fa; }
.filter-section-header .title { font-size:13px; font-weight:600; color:#333; }
.filter-section-header .badge { font-size:11px; background:#e8ecf0; color:#555; padding:1px 7px; border-radius:10px; }
.filter-section-header .arrow { font-size:11px; color:#999; transition:transform .2s; }
.filter-section-header .arrow.open { transform:rotate(90deg); }
.filter-section-body { padding:0 16px 12px; display:none; }
.filter-section-body.open { display:block; }

.search-input { width:100%; padding:6px 10px; border:1px solid #ddd; border-radius:4px; font-size:13px; margin-bottom:8px; outline:none; }
.search-input:focus { border-color:#5b8def; }
.checkbox-list { max-height:220px; overflow-y:auto; }
.checkbox-item { display:flex; align-items:center; padding:3px 0; cursor:pointer; font-size:13px; }
.checkbox-item:hover { color:#2563eb; }
.checkbox-item input { margin-right:6px; cursor:pointer; }
.checkbox-item label { cursor:pointer; flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }

.selected-tags { display:flex; flex-wrap:wrap; gap:4px; margin-bottom:6px; }
.tag { font-size:11px; background:#e8f0fe; color:#1a56db; padding:2px 8px; border-radius:3px; display:flex; align-items:center; gap:3px; max-width:200px; }
.tag span { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.tag .remove { cursor:pointer; font-weight:bold; color:#6b7280; }
.tag .remove:hover { color:#dc2626; }

/* ── 底部按钮 ── */
.sidebar-footer { padding:10px 16px; border-top:1px solid #eee; display:flex; gap:8px; flex-shrink:0; }
.btn { padding:6px 16px; border-radius:4px; font-size:13px; cursor:pointer; border:1px solid #ccc; background:#fff; }
.btn:hover { background:#f5f5f5; }
.btn-primary { background:#2563eb; color:#fff; border-color:#2563eb; }
.btn-primary:hover { background:#1d4ed8; }

/* ── 节点详情面板 ── */
#nodeDetail { position:absolute; right:16px; top:16px; width:320px; background:#fff; border-radius:8px; box-shadow:0 4px 20px rgba(0,0,0,.12); display:none; z-index:20; max-height:calc(100vh - 120px); overflow-y:auto; }
#nodeDetail .detail-header { padding:12px 16px; border-bottom:1px solid #eee; display:flex; justify-content:space-between; align-items:center; }
#nodeDetail .detail-header h3 { font-size:14px; font-weight:600; }
#nodeDetail .detail-close { cursor:pointer; font-size:18px; color:#999; background:none; border:none; }
#nodeDetail .detail-close:hover { color:#333; }
#nodeDetail .detail-body { padding:12px 16px; font-size:13px; }
#nodeDetail .detail-row { margin-bottom:8px; }
#nodeDetail .detail-label { color:#888; font-size:12px; }
#nodeDetail .detail-value { color:#333; }
#nodeDetail .relation-list { margin-top:6px; }
#nodeDetail .relation-item { padding:4px 0; border-bottom:1px solid #f5f5f5; display:flex; gap:6px; align-items:baseline; }
#nodeDetail .relation-item .dir { color:#999; font-size:12px; width:40px; flex-shrink:0; }
#nodeDetail .relation-item .company { color:#2563eb; cursor:pointer; }
#nodeDetail .relation-item .company:hover { text-decoration:underline; }
#nodeDetail .relation-item .prod { color:#666; font-size:12px; }

/* ── 图例 ── */
#legend { position:absolute; left:16px; bottom:16px; background:rgba(255,255,255,.95); border-radius:6px; padding:10px 14px; font-size:12px; box-shadow:0 2px 8px rgba(0,0,0,.08); z-index:5; }
#legend .legend-item { display:flex; align-items:center; gap:6px; margin-bottom:4px; }
#legend .legend-dot { width:12px; height:12px; border-radius:50%; }

/* ── 滚动条 ── */
::-webkit-scrollbar { width:6px; }
::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:#ccc; border-radius:3px; }
::-webkit-scrollbar-thumb:hover { background:#999; }

/* ── 全局搜索 ── */
#globalSearch { padding:6px 10px; border:1px solid #ddd; border-radius:4px; font-size:13px; width:240px; outline:none; }
#globalSearch:focus { border-color:#5b8def; }
#searchResults { position:absolute; top:100%; left:0; width:300px; background:#fff; border:1px solid #ddd; border-radius:4px; box-shadow:0 4px 12px rgba(0,0,0,.1); max-height:300px; overflow-y:auto; display:none; z-index:30; }
#searchResults .search-item { padding:8px 12px; cursor:pointer; font-size:13px; border-bottom:1px solid #f5f5f5; }
#searchResults .search-item:hover { background:#f0f4ff; }
#searchResults .search-item .match-type { font-size:11px; color:#888; margin-left:4px; }
.search-wrap { position:relative; }
</style>
</head>
<body>
<div id="app">
  <div id="sidebar">
    <div class="sidebar-header">
      <h2>筛选面板</h2>
    </div>
    <div class="sidebar-body">

      <!-- 公司筛选 -->
      <div class="filter-section" id="companySection">
        <div class="filter-section-header" onclick="toggleSection('companySection')">
          <span class="title">公司筛选</span>
          <span><span class="badge" id="companyBadge">0</span> <span class="arrow open">▶</span></span>
        </div>
        <div class="filter-section-body open">
          <div class="selected-tags" id="companyTags"></div>
          <input class="search-input" id="companySearch" placeholder="输入公司名称检索..." />
          <div class="checkbox-list" id="companyList"></div>
        </div>
      </div>

      <!-- 产品一级类 -->
      <div class="filter-section" id="level1Section">
        <div class="filter-section-header" onclick="toggleSection('level1Section')">
          <span class="title">产品一级类</span>
          <span><span class="badge" id="level1Badge">0</span> <span class="arrow open">▶</span></span>
        </div>
        <div class="filter-section-body open">
          <div class="selected-tags" id="level1Tags"></div>
          <input class="search-input" id="level1Search" placeholder="输入产品大类检索..." />
          <div class="checkbox-list" id="level1List"></div>
        </div>
      </div>

      <!-- 产品二级类 -->
      <div class="filter-section" id="level2Section">
        <div class="filter-section-header" onclick="toggleSection('level2Section')">
          <span class="title">产品二级类</span>
          <span><span class="badge" id="level2Badge">0</span> <span class="arrow">▶</span></span>
        </div>
        <div class="filter-section-body">
          <div class="selected-tags" id="level2Tags"></div>
          <input class="search-input" id="level2Search" placeholder="输入产品细分类检索..." />
          <div class="checkbox-list" id="level2List"></div>
        </div>
      </div>

      <!-- 显示选项 -->
      <div class="filter-section" id="optionsSection">
        <div class="filter-section-header" onclick="toggleSection('optionsSection')">
          <span class="title">显示选项</span>
          <span><span class="arrow open">▶</span></span>
        </div>
        <div class="filter-section-body open">
          <div class="checkbox-item">
            <input type="checkbox" id="onlyHighQuality" checked />
            <label for="onlyHighQuality">仅显示高质量关系</label>
          </div>
          <div class="checkbox-item">
            <input type="checkbox" id="showEdgeLabel" checked />
            <label for="showEdgeLabel">显示边上产品标签</label>
          </div>
        </div>
      </div>

    </div>
    <div class="sidebar-footer">
      <button class="btn btn-primary" onclick="applyFilters()">应用筛选</button>
      <button class="btn" onclick="resetFilters()">重置</button>
    </div>
  </div>

  <div id="main">
    <div id="topbar">
      <button id="toggleSidebar" onclick="toggleSidebarPanel()" title="切换筛选面板">☰</button>
      <h1>__TITLE__</h1>
      <div class="desc">__DESCRIPTION__</div>
      <div class="search-wrap">
        <input id="globalSearch" placeholder="全局搜索公司/产品..." oninput="onGlobalSearch()" onfocus="onGlobalSearch()" />
        <div id="searchResults"></div>
      </div>
      <div id="statsBar">加载中...</div>
    </div>
    <div id="chartWrap">
      <div id="chart"></div>
      <div id="legend">
        <div class="legend-item"><div class="legend-dot" style="background:#5b8def"></div>已匹配实体</div>
        <div class="legend-item"><div class="legend-dot" style="background:#67c23a"></div>匹配集团</div>
        <div class="legend-item"><div class="legend-dot" style="background:#e6a23c"></div>候选新实体</div>
      </div>
      <div id="nodeDetail">
        <div class="detail-header">
          <h3 id="detailTitle">节点详情</h3>
          <button class="detail-close" onclick="closeDetail()">&times;</button>
        </div>
        <div class="detail-body" id="detailBody"></div>
      </div>
    </div>
  </div>
</div>

<script>
// ═════════════════════════════════════════════
// 数据注入（Python 端替换）
// ═════════════════════════════════════════════
const DATA_NODES = __DATA_NODES__;
const DATA_EDGES = __DATA_EDGES__;
const COMPANY_OPTIONS = __COMPANY_OPTIONS__;
const COMPANY_LABEL_TO_IDS = __COMPANY_LABEL_TO_IDS__;
const LEVEL1_OPTIONS = __LEVEL1_OPTIONS__;
const LEVEL2_BY_LEVEL1 = __LEVEL2_BY_LEVEL1__;

// ═════════════════════════════════════════════
// 状态
// ═════════════════════════════════════════════
const state = {
  selectedCompanies: new Set(),
  selectedLevel1: new Set(),
  selectedLevel2: new Set(),
  highlightNodeId: null,
};

// 索引
const nodeById = {};
DATA_NODES.forEach(n => { nodeById[n.id] = n; });
const edgesByNode = {};
DATA_EDGES.forEach(e => {
  (edgesByNode[e.from] = edgesByNode[e.from] || []).push(e);
  (edgesByNode[e.to] = edgesByNode[e.to] || []).push(e);
});

// ═════════════════════════════════════════════
// 颜色
// ═════════════════════════════════════════════
function nodeColor(status) {
  switch(status) {
    case 'matched_entity': return '#5b8def';
    case 'matched_group_only': return '#67c23a';
    case 'candidate_new_entity': return '#e6a23c';
    case 'need_review': return '#f56c6c';
    default: return '#909399';
  }
}
function nodeBorderColor(status) {
  switch(status) {
    case 'matched_entity': return '#3a6fd8';
    case 'matched_group_only': return '#4ea82a';
    case 'candidate_new_entity': return '#c88a1e';
    case 'need_review': return '#d94e4e';
    default: return '#6b6b6b';
  }
}

// ═════════════════════════════════════════════
// 侧边栏交互
// ═════════════════════════════════════════════
function toggleSection(sectionId) {
  const body = document.querySelector('#' + sectionId + ' .filter-section-body');
  const arrow = document.querySelector('#' + sectionId + ' .arrow');
  body.classList.toggle('open');
  arrow.classList.toggle('open');
}
function toggleSidebarPanel() {
  document.getElementById('sidebar').classList.toggle('collapsed');
  setTimeout(() => { if (chart) chart.resize(); }, 320);
}

// ═════════════════════════════════════════════
// Checkbox 列表渲染
// ═════════════════════════════════════════════
function renderCheckboxList(containerId, items, selectedSet, searchInputId, onChange) {
  const container = document.getElementById(containerId);
  const needle = document.getElementById(searchInputId) ? document.getElementById(searchInputId).value.trim().toLowerCase() : '';
  const filtered = needle ? items.filter(item => item.toLowerCase().includes(needle)) : items;
  const html = filtered.map(item => {
    const checked = selectedSet.has(item) ? 'checked' : '';
    const escaped = item.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
    return `<div class="checkbox-item"><input type="checkbox" ${checked} data-value="${escaped}" onchange="onCheckboxChange('${containerId}',this)" /><label onclick="this.previousElementSibling.click()">${escaped}</label></div>`;
  }).join('');
  container.innerHTML = html || '<div style="color:#999;font-size:12px;padding:4px;">无匹配项</div>';
}

function onCheckboxChange(containerId, el) {
  const value = el.dataset.value;
  let targetSet, badgeId, tagsId;
  if (containerId === 'companyList') { targetSet = state.selectedCompanies; badgeId = 'companyBadge'; tagsId = 'companyTags'; }
  else if (containerId === 'level1List') { targetSet = state.selectedLevel1; badgeId = 'level1Badge'; tagsId = 'level1Tags'; }
  else if (containerId === 'level2List') { targetSet = state.selectedLevel2; badgeId = 'level2Badge'; tagsId = 'level2Tags'; }
  if (el.checked) targetSet.add(value); else targetSet.delete(value);
  updateBadge(badgeId, targetSet.size);
  renderTags(tagsId, targetSet, containerId);
  if (containerId === 'level1List') renderLevel2List();
}

function removeTag(containerId, value) {
  let targetSet, badgeId, tagsId;
  if (containerId === 'companyList') { targetSet = state.selectedCompanies; badgeId = 'companyBadge'; tagsId = 'companyTags'; }
  else if (containerId === 'level1List') { targetSet = state.selectedLevel1; badgeId = 'level1Badge'; tagsId = 'level1Tags'; }
  else if (containerId === 'level2List') { targetSet = state.selectedLevel2; badgeId = 'level2Badge'; tagsId = 'level2Tags'; }
  targetSet.delete(value);
  updateBadge(badgeId, targetSet.size);
  renderTags(tagsId, targetSet, containerId);
  // 重新渲染 checkbox 列表以取消勾选
  if (containerId === 'companyList') renderCompanyList();
  else if (containerId === 'level1List') { renderLevel1List(); renderLevel2List(); }
  else if (containerId === 'level2List') renderLevel2List();
}

function updateBadge(badgeId, count) {
  const el = document.getElementById(badgeId);
  if (el) el.textContent = count;
}
function renderTags(tagsId, selectedSet, containerId) {
  const el = document.getElementById(tagsId);
  if (!el) return;
  if (selectedSet.size === 0) { el.innerHTML = ''; return; }
  el.innerHTML = Array.from(selectedSet).map(v => {
    const escaped = v.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
    return `<div class="tag"><span title="${escaped}">${escaped}</span><span class="remove" onclick="removeTag('${containerId}','${escaped.replace(/'/g,"\\'")}')">&times;</span></div>`;
  }).join('');
}

function renderCompanyList() {
  renderCheckboxList('companyList', COMPANY_OPTIONS, state.selectedCompanies, 'companySearch');
}
function renderLevel1List() {
  renderCheckboxList('level1List', LEVEL1_OPTIONS, state.selectedLevel1, 'level1Search');
}
function renderLevel2List() {
  let options;
  if (state.selectedLevel1.size > 0) {
    const s = new Set();
    state.selectedLevel1.forEach(l1 => { (LEVEL2_BY_LEVEL1[l1]||[]).forEach(l2 => s.add(l2)); });
    options = Array.from(s).sort();
  } else {
    const s = new Set();
    Object.values(LEVEL2_BY_LEVEL1).forEach(arr => arr.forEach(l2 => s.add(l2)));
    options = Array.from(s).sort();
  }
  renderCheckboxList('level2List', options, state.selectedLevel2, 'level2Search');
}

// 搜索绑定
document.getElementById('companySearch').addEventListener('input', renderCompanyList);
document.getElementById('level1Search').addEventListener('input', renderLevel1List);
document.getElementById('level2Search').addEventListener('input', renderLevel2List);

// ═════════════════════════════════════════════
// 筛选与图渲染
// ═════════════════════════════════════════════
let chart = null;

function getVisibleData() {
  const onlyHQ = document.getElementById('onlyHighQuality').checked;
  const showLabel = document.getElementById('showEdgeLabel').checked;
  const selCompanyIds = new Set();
  state.selectedCompanies.forEach(label => {
    (COMPANY_LABEL_TO_IDS[label]||[]).forEach(id => selCompanyIds.add(id));
  });

  const visEdges = DATA_EDGES.filter(e => {
    if (onlyHQ && !e.high_quality) return false;
    if (state.selectedCompanies.size > 0) {
      if (!selCompanyIds.has(e.from) && !selCompanyIds.has(e.to)) return false;
    }
    if (state.selectedLevel1.size > 0) {
      if (!(e.product_level1s||[]).some(v => state.selectedLevel1.has(v))) return false;
    }
    if (state.selectedLevel2.size > 0) {
      if (!(e.product_level2s||[]).some(v => state.selectedLevel2.has(v))) return false;
    }
    return true;
  });

  const visNodeIds = new Set();
  visEdges.forEach(e => { visNodeIds.add(e.from); visNodeIds.add(e.to); });
  const visNodes = DATA_NODES.filter(n => visNodeIds.has(n.id));

  // 计算当前可见的关系数
  const nodeRelCounts = {};
  visEdges.forEach(e => {
    nodeRelCounts[e.from] = (nodeRelCounts[e.from]||0) + 1;
    nodeRelCounts[e.to] = (nodeRelCounts[e.to]||0) + 1;
  });

  const echartNodes = visNodes.map(n => {
    const rc = nodeRelCounts[n.id] || 0;
    const size = Math.min(60, 14 + rc * 2.5);
    return {
      id: n.id,
      name: n.id,
      symbolSize: size,
      value: rc,
      category: n.status,
      itemStyle: {
        color: nodeColor(n.status),
        borderColor: nodeBorderColor(n.status),
        borderWidth: 2,
      },
      label: {
        show: rc >= 3 || visNodes.length <= 40,
        fontSize: Math.min(14, 10 + rc * 0.5),
        formatter: () => n.label,
      },
      _raw: n,
    };
  });

  const echartEdges = visEdges.map(e => ({
    source: e.from,
    target: e.to,
    label: {
      show: showLabel && visEdges.length <= 80,
      formatter: e.products.slice(0,2).join(', '),
      fontSize: 10,
      color: '#888',
    },
    lineStyle: {
      width: Math.min(6, 1 + e.count * 0.8),
      color: '#b0b8c4',
      curveness: 0.15,
    },
    emphasis: {
      lineStyle: { width: 3, color: '#2563eb' },
      label: { show: true, fontSize: 12, color: '#333' },
    },
    _raw: e,
  }));

  return { nodes: echartNodes, edges: echartEdges };
}

function renderChart(fitView) {
  if (!chart) {
    chart = echarts.init(document.getElementById('chart'), null, { renderer: 'canvas' });
    window.addEventListener('resize', () => chart.resize());
    chart.on('click', function(params) {
      if (params.dataType === 'node') showNodeDetail(params.data.id);
    });
    // 点击空白关闭详情
    chart.getZr().on('click', function(e) {
      if (!e.target) closeDetail();
    });
  }

  const { nodes, edges } = getVisibleData();

  // 判断节点数决定布局策略
  const useForce = nodes.length > 200;
  const layoutConfig = useForce ? {
    type: 'force',
    force: {
      repulsion: [120, 400],
      gravity: 0.05,
      edgeLength: [80, 250],
      friction: 0.35,
      layoutAnimation: false,
    },
  } : {
    type: 'force',
    force: {
      repulsion: [200, 600],
      gravity: 0.04,
      edgeLength: [120, 350],
      friction: 0.3,
      layoutAnimation: nodes.length > 60 ? false : true,
    },
  };

  const option = {
    tooltip: {
      trigger: 'item',
      confine: true,
      formatter: function(params) {
        if (params.dataType === 'node') {
          const n = params.data._raw;
          if (!n) return params.name;
          return `<b>${n.label}</b><br/>状态: ${n.status}<br/>类型: ${n.entity_type}<br/>关系数: ${params.data.value}`;
        } else if (params.dataType === 'edge') {
          const e = params.data._raw;
          if (!e) return '';
          return `<b>${e.supplier_label} → ${e.buyer_label}</b><br/>关系条数: ${e.count}<br/>产品: ${e.products.slice(0,8).join(', ')}`;
        }
      },
    },
    animationDuration: 800,
    animationEasingUpdate: 'quinticInOut',
    series: [{
      type: 'graph',
      layout: layoutConfig.type,
      force: layoutConfig.force,
      roam: true,
      draggable: true,
      zoom: 0.8,
      scaleLimit: { min: 0.1, max: 4 },
      nodeScaleRatio: 0.6,
      data: nodes,
      edges: edges,
      edgeSymbol: ['none', 'arrow'],
      edgeSymbolSize: [4, 10],
      label: {
        position: 'right',
        color: '#333',
      },
      emphasis: {
        focus: 'adjacency',
        blurScope: 'global',
        itemStyle: { borderWidth: 3 },
        label: { show: true, fontSize: 14, formatter: function(params) { return params.data && params.data._raw ? params.data._raw.label : params.name; } },
      },
      lineStyle: {
        opacity: 0.6,
      },
      selectedMode: 'multiple',
      select: {
        itemStyle: { borderColor: '#ff6700', borderWidth: 4 },
        label: { show: true, fontWeight: 'bold' },
      },
    }],
  };

  chart.setOption(option, true);
  if (fitView) {
    // 对于大图，等力导向布局完成后自动 fit
    if (!layoutConfig.force.layoutAnimation) {
      setTimeout(() => {
        chart.dispatchAction({ type: 'graphRoam', zoom: 0.9 });
      }, 300);
    }
  }
  document.getElementById('statsBar').textContent = `节点 ${nodes.length} 个，边 ${edges.length} 条`;
}

function applyFilters() {
  renderChart(true);
}

function resetFilters() {
  state.selectedCompanies.clear();
  state.selectedLevel1.clear();
  state.selectedLevel2.clear();
  document.getElementById('onlyHighQuality').checked = true;
  document.getElementById('showEdgeLabel').checked = true;
  ['companySearch','level1Search','level2Search'].forEach(id => { document.getElementById(id).value = ''; });
  renderCompanyList(); renderLevel1List(); renderLevel2List();
  updateBadge('companyBadge', 0); updateBadge('level1Badge', 0); updateBadge('level2Badge', 0);
  renderTags('companyTags', state.selectedCompanies, 'companyList');
  renderTags('level1Tags', state.selectedLevel1, 'level1List');
  renderTags('level2Tags', state.selectedLevel2, 'level2List');
  renderChart(true);
}

// ═════════════════════════════════════════════
// 节点详情面板
// ═════════════════════════════════════════════
function showNodeDetail(nodeId) {
  const node = nodeById[nodeId];
  if (!node) return;
  const el = document.getElementById('nodeDetail');
  document.getElementById('detailTitle').textContent = node.label;
  const edges = edgesByNode[nodeId] || [];
  const suppliers = [], buyers = [];
  edges.forEach(e => {
    if (e.to === nodeId) {
      suppliers.push({ company: e.supplier_label, companyId: e.from, products: e.products });
    }
    if (e.from === nodeId) {
      buyers.push({ company: e.buyer_label, companyId: e.to, products: e.products });
    }
  });
  let html = '';
  html += `<div class="detail-row"><div class="detail-label">状态</div><div class="detail-value">${node.status}</div></div>`;
  html += `<div class="detail-row"><div class="detail-label">实体类型</div><div class="detail-value">${node.entity_type}</div></div>`;
  html += `<div class="detail-row"><div class="detail-label">行业范围</div><div class="detail-value">${node.industry_scope}</div></div>`;
  html += `<div class="detail-row"><div class="detail-label">总关系数</div><div class="detail-value">${edges.length}</div></div>`;
  if (suppliers.length > 0) {
    html += `<div class="detail-row"><div class="detail-label">供应商 (${suppliers.length})</div><div class="relation-list">`;
    suppliers.forEach(s => {
      html += `<div class="relation-item"><span class="dir">← 供</span><span class="company" onclick="focusNode('${s.companyId}')">${s.company}</span><span class="prod">${s.products.slice(0,3).join(', ')}</span></div>`;
    });
    html += `</div></div>`;
  }
  if (buyers.length > 0) {
    html += `<div class="detail-row"><div class="detail-label">客户 (${buyers.length})</div><div class="relation-list">`;
    buyers.forEach(b => {
      html += `<div class="relation-item"><span class="dir">→ 客</span><span class="company" onclick="focusNode('${b.companyId}')">${b.company}</span><span class="prod">${b.products.slice(0,3).join(', ')}</span></div>`;
    });
    html += `</div></div>`;
  }
  document.getElementById('detailBody').innerHTML = html;
  el.style.display = 'block';
}

function closeDetail() {
  document.getElementById('nodeDetail').style.display = 'none';
}

function focusNode(nodeId) {
  showNodeDetail(nodeId);
  if (chart) {
    chart.dispatchAction({ type: 'highlight', seriesIndex: 0, dataIndex: DATA_NODES.findIndex(n => n.id === nodeId) });
  }
}

// ═════════════════════════════════════════════
// 全局搜索
// ═════════════════════════════════════════════
function onGlobalSearch() {
  const input = document.getElementById('globalSearch');
  const box = document.getElementById('searchResults');
  const q = input.value.trim().toLowerCase();
  if (!q) { box.style.display = 'none'; return; }

  const results = [];
  // 搜索公司
  COMPANY_OPTIONS.forEach(name => {
    if (name.toLowerCase().includes(q)) {
      results.push({ label: name, type: '公司', kind: 'company' });
    }
  });
  // 搜索产品
  const allL2 = new Set();
  Object.values(LEVEL2_BY_LEVEL1).forEach(arr => arr.forEach(v => allL2.add(v)));
  LEVEL1_OPTIONS.forEach(name => {
    if (name.toLowerCase().includes(q)) results.push({ label: name, type: '一级类', kind: 'level1' });
  });
  allL2.forEach(name => {
    if (name.toLowerCase().includes(q)) results.push({ label: name, type: '二级类', kind: 'level2' });
  });

  if (results.length === 0) { box.style.display = 'none'; return; }
  box.innerHTML = results.slice(0, 20).map(r => {
    const escaped = r.label.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
    return `<div class="search-item" onclick="onSearchSelect('${r.kind}','${escaped.replace(/'/g,"\\'")}')">${escaped}<span class="match-type">${r.type}</span></div>`;
  }).join('');
  box.style.display = 'block';
}

function onSearchSelect(kind, value) {
  document.getElementById('searchResults').style.display = 'none';
  document.getElementById('globalSearch').value = '';
  if (kind === 'company') {
    state.selectedCompanies.add(value);
    updateBadge('companyBadge', state.selectedCompanies.size);
    renderTags('companyTags', state.selectedCompanies, 'companyList');
    renderCompanyList();
  } else if (kind === 'level1') {
    state.selectedLevel1.add(value);
    updateBadge('level1Badge', state.selectedLevel1.size);
    renderTags('level1Tags', state.selectedLevel1, 'level1List');
    renderLevel1List();
    renderLevel2List();
  } else if (kind === 'level2') {
    state.selectedLevel2.add(value);
    updateBadge('level2Badge', state.selectedLevel2.size);
    renderTags('level2Tags', state.selectedLevel2, 'level2List');
    renderLevel2List();
  }
  applyFilters();
}

// 点击外部关闭搜索
document.addEventListener('click', function(e) {
  if (!e.target.closest('.search-wrap')) {
    document.getElementById('searchResults').style.display = 'none';
  }
});

// ═════════════════════════════════════════════
// 初始化
// ═════════════════════════════════════════════
renderCompanyList();
renderLevel1List();
renderLevel2List();
renderChart(true);
</script>
</body>
</html>"""


def write_interactive_html(output_path: str | Path, payload: Dict[str, Any], title: str, description: str | None = None) -> None:
    """生成基于 ECharts 的交互式供应链网络图 HTML 文件。"""
    html = _HTML_TEMPLATE
    html = html.replace("__TITLE__", html_lib.escape(title))
    html = html.replace("__DESCRIPTION__", html_lib.escape(description or ""))
    html = html.replace("__DATA_NODES__", json.dumps(payload["nodes"], ensure_ascii=False))
    html = html.replace("__DATA_EDGES__", json.dumps(payload["edges"], ensure_ascii=False))
    html = html.replace("__COMPANY_OPTIONS__", json.dumps(payload["company_options"], ensure_ascii=False))
    html = html.replace("__COMPANY_LABEL_TO_IDS__", json.dumps(payload["company_label_to_ids"], ensure_ascii=False))
    html = html.replace("__LEVEL1_OPTIONS__", json.dumps(payload["product_level1_options"], ensure_ascii=False))
    html = html.replace("__LEVEL2_BY_LEVEL1__", json.dumps(payload["product_level2_by_level1"], ensure_ascii=False))
    Path(output_path).write_text(html, encoding="utf-8")
