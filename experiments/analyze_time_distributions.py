from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mplcfg_"))

import matplotlib.pyplot as plt
import pandas as pd


PROSPECTUS_TYPES = {"招股书", "招股書"}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_bar(
    series: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: Path,
    color: str = "#2A6F97",
    rotation: int = 0,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(series.index.astype(str), series.values, color=color, edgecolor="white", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=rotation, ha="right" if rotation else "center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_stacked_bar(
    df: pd.DataFrame,
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: Path,
    colors: Iterable[str],
    rotation: int = 0,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    df.plot(kind="bar", stacked=True, ax=ax, color=list(colors), edgecolor="white", linewidth=0.5)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(title="time_status")
    plt.setp(ax.get_xticklabels(), rotation=rotation, ha="right" if rotation else "center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def build_relative_bucket(row: Dict[str, Any], doc: Dict[str, Any]) -> str | None:
    prospectus_year = doc.get("prospectus_year")
    start_year = row.get("time_start_year")
    end_year = row.get("time_end_year")
    report_start = doc.get("report_period_start_year")
    report_end = doc.get("report_period_end_year")
    if prospectus_year is None or start_year is None or end_year is None:
        return None
    if report_start is not None and start_year >= report_start and end_year <= report_end:
        return "within_report_period"
    if end_year == prospectus_year:
        return "prospectus_year_itself"
    if report_start is not None and end_year < report_start:
        return "before_report_period"
    if end_year > prospectus_year:
        return "after_prospectus_year"
    return "crosses_report_period_boundary"


def format_top_counter(counter: Counter, limit: int = 8) -> str:
    rows = counter.most_common(limit)
    if not rows:
        return "无"
    return "；".join(f"{k} ({v})" for k, v in rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate time distribution charts for pipeline_v8 and postprocess_v6 outputs.")
    parser.add_argument("--pipeline-batch", required=True, help="Path to output/pipeline_v8/<batch_id>")
    parser.add_argument("--postprocess-run", required=True, help="Path to output/postprocess/postprocess_v6_codex/<run_id>")
    parser.add_argument("--out-dir", required=True, help="Output directory for charts and summary")
    args = parser.parse_args()

    pipeline_batch = Path(args.pipeline_batch)
    postprocess_run = Path(args.postprocess_run)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    docs = read_jsonl(postprocess_run / "evidence" / "documents.jsonl")
    rels = read_jsonl(postprocess_run / "resolved" / "normalized_relationships.jsonl")
    pipeline_rels = read_jsonl(pipeline_batch / "aggregate" / "all_supply_relationships.jsonl")

    docs_by_key = {row["doc_key"]: row for row in docs}
    prospectus_docs = [row for row in docs if row.get("document_type") in PROSPECTUS_TYPES]
    prospectus_doc_keys = {row["doc_key"] for row in prospectus_docs}
    prospectus_rels = [row for row in rels if row.get("doc_key") in prospectus_doc_keys]
    prospectus_pipeline_rels = [row for row in pipeline_rels if row.get("doc_key") in prospectus_doc_keys]

    doc_year_counts = (
        pd.Series([row.get("prospectus_year") for row in prospectus_docs], dtype="Int64")
        .dropna()
        .astype(int)
        .value_counts()
        .sort_index()
    )
    save_bar(
        doc_year_counts,
        title="Prospectus Year Distribution",
        xlabel="prospectus_year",
        ylabel="document_count",
        out_path=out_dir / "prospectus_year_distribution.png",
        color="#457B9D",
    )

    doc_relationship_counts = (
        pd.DataFrame(prospectus_docs)[["doc_key", "prospectus_year"]]
        .merge(
            pd.DataFrame(
                [{"doc_key": row["doc_key"], "relationship_count": 1} for row in prospectus_rels]
            ).groupby("doc_key", as_index=False)["relationship_count"].sum(),
            on="doc_key",
            how="left",
        )
        .fillna({"relationship_count": 0})
        .groupby("prospectus_year", as_index=True)["relationship_count"]
        .sum()
        .sort_index()
    )
    save_bar(
        doc_relationship_counts,
        title="Extracted Relationships by Prospectus Year",
        xlabel="prospectus_year",
        ylabel="relationship_count",
        out_path=out_dir / "prospectus_year_relationship_count.png",
        color="#1D3557",
    )

    rel_time_df = pd.DataFrame(
        [
            {
                "time_end_year": row.get("time_end_year"),
                "time_status": row.get("time_status"),
            }
            for row in prospectus_rels
            if row.get("time_end_year") is not None and row.get("time_status") in {"explicit", "inferred"}
        ]
    )
    rel_time_pivot = (
        rel_time_df.groupby(["time_end_year", "time_status"]).size().unstack(fill_value=0).sort_index()
        if not rel_time_df.empty
        else pd.DataFrame(columns=["explicit", "inferred"])
    )
    for col in ["explicit", "inferred"]:
        if col not in rel_time_pivot.columns:
            rel_time_pivot[col] = 0
    rel_time_pivot = rel_time_pivot[["explicit", "inferred"]]
    save_stacked_bar(
        rel_time_pivot,
        title="Relationship Time Distribution by End Year",
        xlabel="time_end_year",
        ylabel="relationship_count",
        out_path=out_dir / "relationship_time_end_year_distribution.png",
        colors=["#2A9D8F", "#E9C46A"],
    )

    relative_bucket_counts = Counter()
    for row in prospectus_rels:
        bucket = build_relative_bucket(row, docs_by_key[row["doc_key"]])
        if bucket:
            relative_bucket_counts[bucket] += 1
    relative_bucket_series = pd.Series(
        {
            "within_report_period": relative_bucket_counts.get("within_report_period", 0),
            "prospectus_year_itself": relative_bucket_counts.get("prospectus_year_itself", 0),
            "before_report_period": relative_bucket_counts.get("before_report_period", 0),
            "after_prospectus_year": relative_bucket_counts.get("after_prospectus_year", 0),
            "crosses_report_period_boundary": relative_bucket_counts.get("crosses_report_period_boundary", 0),
        }
    )
    save_bar(
        relative_bucket_series,
        title="Relationship Time Position Relative to Prospectus Window",
        xlabel="bucket",
        ylabel="relationship_count",
        out_path=out_dir / "relationship_time_relative_to_prospectus.png",
        color="#E76F51",
        rotation=20,
    )

    pipeline_raw_time_present = sum(1 for row in prospectus_pipeline_rels if str(row.get("time") or "").strip())
    status_counter = Counter(row.get("time_status") for row in prospectus_rels)
    inferred_raw_counter = Counter(
        row.get("time_raw") for row in prospectus_rels if row.get("time_status") == "inferred" and row.get("time_raw")
    )
    unknown_raw_counter = Counter(
        row.get("time_raw") for row in prospectus_rels if row.get("time_status") == "unknown" and row.get("time_raw")
    )
    end_year_counter = Counter(
        row.get("time_end_year") for row in prospectus_rels if row.get("time_end_year") is not None
    )

    summary = {
        "prospectus_document_count": len(prospectus_docs),
        "prospectus_document_year_distribution": {str(k): int(v) for k, v in doc_year_counts.items()},
        "prospectus_relationship_count": len(prospectus_rels),
        "pipeline_raw_time_present_count": pipeline_raw_time_present,
        "pipeline_raw_time_present_rate": round(
            pipeline_raw_time_present / len(prospectus_pipeline_rels), 4
        ) if prospectus_pipeline_rels else None,
        "normalized_time_status_distribution": {str(k): int(v) for k, v in status_counter.items()},
        "normalized_time_status_rate": {
            str(k): round(v / len(prospectus_rels), 4) for k, v in status_counter.items()
        } if prospectus_rels else {},
        "top_relationship_time_end_years": {str(k): int(v) for k, v in end_year_counter.most_common(12)},
        "relative_bucket_distribution": dict(relative_bucket_counts),
        "top_inferred_time_raw": dict(inferred_raw_counter.most_common(12)),
        "top_unknown_time_raw": dict(unknown_raw_counter.most_common(12)),
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    summary_md = f"""# Chain 01 时间分布摘要

数据来源：

- pipeline: `{pipeline_batch}`
- postprocess: `{postprocess_run}`

输出图：

- `prospectus_year_distribution.png`
- `prospectus_year_relationship_count.png`
- `relationship_time_end_year_distribution.png`
- `relationship_time_relative_to_prospectus.png`

## 核心统计

- 招股书文档数：{len(prospectus_docs)}
- 招股书关系数：{len(prospectus_rels)}
- pipeline 原始关系时间覆盖率：{pipeline_raw_time_present} / {len(prospectus_pipeline_rels)} = {round(pipeline_raw_time_present / len(prospectus_pipeline_rels), 4) if prospectus_pipeline_rels else "null"}
- postprocess 时间状态分布：{json.dumps(summary["normalized_time_status_distribution"], ensure_ascii=False)}
- postprocess 时间相对招股书窗口分布：{json.dumps(summary["relative_bucket_distribution"], ensure_ascii=False)}

## 简短观察

- 招股书年份分布：{format_top_counter(Counter(summary["prospectus_document_year_distribution"]), limit=10)}
- 关系时间终点年份最集中在：{format_top_counter(end_year_counter, limit=10)}
- inferred 高频原始时间：{format_top_counter(inferred_raw_counter, limit=8)}
- unknown 高频原始时间：{format_top_counter(unknown_raw_counter, limit=8)}

## 口径说明

- 这里只保留 `document_type in {{\"招股书\", \"招股書\"}}` 的文档，不把年报和公告混进“招股书时间分布”。
- 关系时间分布图使用 `time_end_year`，并区分 `explicit` 与 `inferred`。
- “relative to prospectus” 图把关系分成报告期内、招股书当年、报告期前、招股书后延续、跨越报告期边界五类。
"""
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write(summary_md)

    print(f"wrote={out_dir}")
    for name in [
        "prospectus_year_distribution.png",
        "prospectus_year_relationship_count.png",
        "relationship_time_end_year_distribution.png",
        "relationship_time_relative_to_prospectus.png",
        "summary.json",
        "summary.md",
    ]:
        print(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
