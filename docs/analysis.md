# 字段与分析方法

[返回首页](../README.md) · [处理真实文档](workflow.md)

## 回到原文核查一条边

在图数据中选定一条边，记录 `from`、`to` 和 `product_key`。在 `resolved/normalized_relationships.jsonl` 中按供应商、采购商的分析节点和产品标识查找相关行。用每行的 `doc_key` 定位文档，结合 `evidence` 和可用的 `chunk_id` 回查原文。

| 字段 | 含义 |
| --- | --- |
| `supplier`、`buyer`、`product` | 文档中提取的交易两端与材料名称 |
| `price`、`volume`、`time`、`evidence` | 原文给出的价格、数量、时间及证据，缺失字段可能留空 |
| `*_entity_id`、`*_analysis_node_id` | 法人和分析节点，集团与子公司可能在不同层级汇总 |
| `product_level1`、`product_level2` | 材料类别及细分类别 |
| `time_raw`、`time_start_year`、`time_end_year`、`time_status` | 原文时间、起止年份与识别状态 |

同一条披露涉及多个主体或产品时，标准化可以展开多行。建图按供货方、采购方和产品分组，跨年份累计 `count`。做年度分析时，应先在关系表中按时间口径筛选。未注明年份的记录应单独处理。

[公司与产品字典](../src/llm_scm/resolution/data/)包含企业名称、别名、集团关系、禁止合并的组合及产品分类。它们是辅助匹配的研究资料。材料图会保留候选新企业，正式分析前应检查 `review/`、`candidate_new_entity` 与原文依据。构造 2-core 时，按无向相邻企业去重，忽略自环，迭代移除邻居少于两家的企业。保留下来的边仍有方向。

## 复算示例

先执行[首页的示例](../README.md)。网络分析读取标准化关系表，会将同一企业对之间的关系汇总，企业对数量和按产品拆分的边数可能不同。

```bash
python network_anlalysis/scripts/run_analysis.py --input-run output/demo --output-root output/analysis
```

打开 `output/analysis/demo/summary.md` 查看网络规模、中心性、社区和节点移除实验。程序还会在 `material_graph/` 下写入指标表。默认冲击情景指定了现实企业，虚构样本中没有对应主体，因此情景数为零。按披露次数加权的集中度仅描述样本中的关系分布。

## 招股书中的时间覆盖

```bash
python -m pip install -r requirements-extra.txt
python experiments/analyze_time_distributions.py \
  --pipeline-batch examples/synthetic --postprocess-run output/demo --out-dir output/time
```

示例在 `output/time/summary.json` 中得到 5 条时间明确的记录和 1 条时间缺失的记录。脚本要求输入中有招股书及其对应的关系，用关系终止年统计分布。程序默认将招股书签署年前三年作为报告期估计，实证使用前请对照原文件。
