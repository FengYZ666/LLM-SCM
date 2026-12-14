# LLM-SCM · 锂电材料供应链映射

LLM-SCM 从招股书、年报和行业报告中提取 **谁向谁供应了什么材料**，保留对应的证据原文、交易时间、价格和数量。程序将企业别名与产品名称对齐，再按供应商、采购商和产品构建有向网络。

[运行示例](#运行示例) · [处理真实文档](docs/workflow.md) · [字段与分析方法](docs/analysis.md)

## 一条供应关系如何进入网络

> 2024 年，示例丙电芯有限公司向示例乙正极有限公司采购磷酸铁锂。

程序把这句采购描述转换为一条从供应商 **乙** 指向采购商 **丙** 的边。图中展示了[虚构样本](examples/synthetic/aggregate/all_supply_relationships.jsonl)的全部六条记录，箭头沿材料供应方向指向下游。

```mermaid
flowchart LR
    A["甲 · 锂盐"] -->|"碳酸锂 · 2 条记录"| B["乙 · 正极"]
    A -->|"氟化锂"| D["丁 · 电解液"]
    B -->|"磷酸铁锂"| C["丙 · 电芯"]
    D -->|"电解液"| C
    C -->|"电芯"| E["戊 · 模组"]
    classDef core fill:#E5F5F0,stroke:#14806C,color:#104438
    classDef terminal fill:#F4F5F7,stroke:#8994A6,color:#344054
    class A,B,C,D core
    class E terminal
```

甲在 2022 年和 2023 年两次向乙供应碳酸锂。关系表保留两个年份，汇总图把它们合为一条边，记录数为 2。灰色的戊只连接一家企业，在提取 2-core 时被移除。

## 运行示例

使用 Python 3.11，在仓库根目录执行以下命令。示例从已整理的虚构抽取结果开始，无需准备原始文档或 API 密钥。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/resolution.py --input-batch examples/synthetic --out-root output --run-id demo --no-enable-llm
python scripts/network_build.py --input-run output/demo
```

运行完成后，打开 `output/demo/visualization/relationships_network_material.html`，按企业或产品筛选网络。图表页面从 jsDelivr 加载 ECharts，生成数据和检查 JSON 可以离线完成。

| 查看内容 | `output/demo/` 下的文件 | 示例结果 |
| --- | --- | --- |
| 证据与时间 | `resolved/normalized_relationships.jsonl` | 6 条记录，5 条有明确年份 |
| 材料供应网络 | `graph/network_data_material.json` | 5 家企业，5 条边 |
| 核心子图 | `graph/network_data_material_core_2.json` | 4 家企业，4 条边 |

执行 `python -m unittest discover -s tests -v` 可复核抽取、标准化和建图。抽取测试用固定回复模拟模型，检验文档发现、分块、筛选、抽取、共识和批次汇总。

## 处理自己的数据

| 阶段 | 程序入口 | 主要工作 |
| --- | --- | --- |
| 抽取 | [extraction.py](scripts/extraction.py) | 读取 MinerU 的 `full.md`，按文档与文本片段提取交易信息 |
| 标准化 | [resolution.py](scripts/resolution.py) | 对齐公司、产品和时间，保留待复核项 |
| 建图 | [network_build.py](scripts/network_build.py) | 聚合供货关系，生成材料网络、核心子图和交互页面 |

[文档处理指南](docs/workflow.md)介绍输入目录、模型配置和单份文档试跑方法。[分析指南](docs/analysis.md)介绍时间分布、中心性与网络稳健性分析。

**解释范围。** 图中可见的关系取决于文档覆盖和披露方式。边上的记录数用于衡量一条关系被记录的次数。估算实际供货量、采购份额或交易持续时间时，需要逐条核实原始证据、统计口径和对应年份。

## License

MIT
