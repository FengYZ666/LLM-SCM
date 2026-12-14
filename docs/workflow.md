# 从企业披露到材料网络

[返回首页](../README.md) · [字段与分析方法](analysis.md)

## 准备材料

每份文档单独放入一个子目录，包含 MinerU 导出的 `full.md` 和对应 PDF。程序优先匹配唯一的 `*_origin.pdf`，也接受目录中唯一的其他 PDF。正文读取自 Markdown，PDF 文件名用于识别文档。多份文档可以并列放在 `data/mineru/` 下。

```text
data/mineru/
├── company_a/
│   ├── full.md
│   └── prospectus_origin.pdf
└── company_b/
    ├── full.md
    └── annual_report.pdf
```

原始文档需自行准备。已有 MinerU 输出时可以直接进入抽取。若从公告开始收集，可先安装 `python -m pip install -r requirements-extra.txt`。

- [年报下载](../data_collection/download_annual_reports.py)读取 Excel 表的“股票代码”列，例如 `000001.SZ`。运行 `python data_collection/download_annual_reports.py --input data/companies.xlsx --year 2024 --output-dir data/annual_reports/2024 --limit 1` 可试取一份年报。
- [招股书下载](../data_collection/download_prospectuses.py)读取 `data/lithium_stock_list.json`。文件内容是由 `code` 与 `name` 组成的对象数组。若已有逐行 JSON 格式的企业基本信息，可按[筛选脚本](../data_collection/filter_lithium_companies.py)中的字段和路径生成该清单。

招股书脚本默认只查询 2000 至 2025 年间第一页的至多 100 条融资公告，可能漏掉更早的记录。下载脚本依赖外部公告接口，需遵守数据来源的使用条件。下载后需另行使用 MinerU 解析文档。

## 用一个文档试跑

1. 按[首页](../README.md)创建并激活虚拟环境，安装依赖。
2. 复制 `.env.example` 为本机的 `.env`，填写所选服务的密钥。下例读取 `DEEPSEEK_API_KEY`。如需切换服务，请核对[客户端注册表](../src/llm_scm/common/llm_clients.py)里的模型别名、端点与环境变量。
3. 确认文档允许发送到所选服务。抽取会发送文档片段并可能产生调用费用。示例仅处理首份有效文档，将并发降为 2，并把备用模型指定为主模型，避免跨服务回退。

```bash
python scripts/extraction.py \
  --config configs/default.toml \
  --input-root data/mineru --out-root output/batches --batch-run-id trial \
  --limit 1 --doc-concurrency 1 --concurrency 2 \
  --model official-deepseek-v4-flash --fallback-model official-deepseek-v4-flash
```

查看 `output/batches/trial/batch_summary.json` 里的有效文档数、失败数和关系条数，再检查 `batch_errors.jsonl`。缺少文档、密钥错误、模型返回格式异常都可能导致结果为空。抽取的每条关系保存在 `aggregate/all_supply_relationships.jsonl` 中。

```bash
python scripts/resolution.py \
  --input-batch output/batches/trial --out-root output/runs --run-id trial --no-enable-llm
python scripts/network_build.py --input-run output/runs/trial
```

此处用本地规则和[标准化字典](../src/llm_scm/resolution/data/)处理实体及年份。如果需要让模型参与标准化，可将 `--no-enable-llm` 替换为 `--enable-llm --model official-deepseek-v4-flash --fallback-model official-deepseek-v4-flash --llm-concurrency 2`。留意日志中的 `llm=on` 或 `llm=off`。

## 管理批次

- 只有显式指定 `--config` 时才会读取[配置文件](../configs/default.toml)。命令行参数优先级最高。项目的批量配置使用较高并发，并配置了其他服务作为备用模型，使用前按服务限额和数据授权调整。
- 每批文档使用独立的 `--batch-run-id` 和 `--run-id`。同一批次补跑可以指定 `--resume`，变更模型或输入时请另选标识。
- `data/`、`output/` 和本机 `.env` 由 Git 忽略。模型回复、原文片段、来源路径和运行日志留在本地。需要复核结果时，保留原始文件、配置、模型名及对应 Git 提交号。
