from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

from llm_scm.common.io_utils import ensure_dir, now_run_id, write_json, write_jsonl
from llm_scm.common.run_config import load_config_section, preparse_config
from llm_scm.extraction.aggregate import build_batch_aggregates
from llm_scm.extraction.discovery import discover_documents
from llm_scm.extraction.runner import run_document_pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    config_args = preparse_config(argv)
    config_defaults = load_config_section(config_args.config, "extraction")
    parser = argparse.ArgumentParser(description="Pipeline v8 batch runner")
    parser.add_argument("--config", default=config_args.config, help="Path to .toml or .json run config")
    parser.add_argument("--input-root", required="input_root" not in config_defaults, help="Root directory containing MinerU per-document directories")
    parser.add_argument("--out-root", default="output/pipeline_v8", help="Batch output root")
    parser.add_argument("--batch-run-id", default=None, help="Reuse a fixed batch directory name instead of creating a timestamped one")
    parser.add_argument("--include", nargs="*", default=None, help="Optional substring filters for source directory names")
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N matched documents")
    parser.add_argument("--resume", dest="resume", action="store_true", help="Skip documents with complete existing outputs in the batch dir")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Do not skip existing document outputs")
    parser.add_argument("--doc-concurrency", type=int, default=1, help="Number of documents to process in parallel")
    parser.add_argument("--chunk-target-chars", type=int, default=8000)
    parser.add_argument("--chunk-overlap-chars", type=int, default=800)
    parser.add_argument("--filter-runs", type=int, default=2)
    parser.add_argument("--extract-runs", type=int, default=2)
    parser.add_argument(
        "--model",
        default="google/gemini-3-flash-preview",
        help=(
            "LLM alias: google/gemini-3-flash-preview | deepseek/deepseek-v4-pro | "
            "minimax/minimax-m2.7 | deepseek-v4-pro | deepseek-v4-flash | "
            "thu_deepseek | thu_minimax | thu_glm5 | kimi2.5 | qwen3.5-plus"
        ),
    )
    parser.add_argument("--fallback-model", default="thu_minimax", help="Fallback model alias used when v8 extract/consensus parse fails on the primary model")
    parser.add_argument("--model-name", default=None, help="Override actual API model id")
    parser.add_argument("--concurrency", type=int, default=50, help="Parallel LLM requests inside each document")
    parser.add_argument("--disable-document-profile", dest="disable_document_profile", action="store_true", help="Experimental ablation flag: skip document profile stage and use an empty profile")
    parser.add_argument("--enable-document-profile", dest="disable_document_profile", action="store_false", help="Run document profile stage")
    parser.add_argument("--disable-consensus", dest="disable_consensus", action="store_true", help="Experimental ablation flag: skip LLM consensus stage and build final relations with a naive deterministic union")
    parser.add_argument("--enable-consensus", dest="disable_consensus", action="store_false", help="Run LLM consensus stage")
    parser.add_argument("--verbose", dest="verbose", action="store_true")
    parser.add_argument("--no-verbose", dest="verbose", action="store_false")
    parser.add_argument("--timezone", default="Asia/Shanghai")
    parser.set_defaults(**config_defaults)
    return parser.parse_args(argv)


def _unique_batch_dir(out_root: str, batch_run_id: str) -> str:
    candidate = os.path.join(out_root, batch_run_id)
    if not os.path.exists(candidate):
        return candidate

    suffix = 1
    while True:
        test = os.path.join(out_root, f"{batch_run_id}_{suffix:02d}")
        if not os.path.exists(test):
            return test
        suffix += 1


def main() -> int:
    args = parse_args()
    started_at = time.time()

    input_root = os.path.abspath(args.input_root)
    out_root = os.path.abspath(args.out_root)
    ensure_dir(out_root)

    batch_run_id = args.batch_run_id or now_run_id(args.timezone)
    if args.batch_run_id:
        batch_run_dir = os.path.join(out_root, args.batch_run_id)
    else:
        batch_run_dir = _unique_batch_dir(out_root, batch_run_id)
    ensure_dir(batch_run_dir)
    ensure_dir(os.path.join(batch_run_dir, "docs"))
    ensure_dir(os.path.join(batch_run_dir, "aggregate"))

    docs, invalid_rows = discover_documents(
        input_root=input_root,
        include_keywords=args.include,
        limit=args.limit,
    )

    print(f"batch_run_id={os.path.basename(batch_run_dir)}")
    print(f"input_root={input_root}")
    print(f"output={batch_run_dir}")
    print(f"matched_documents={len(docs)}")
    print(f"invalid_inputs={len(invalid_rows)}")

    batch_meta = {
        "batch_run_id": os.path.basename(batch_run_dir),
        "input_root": input_root,
        "out_dir": batch_run_dir,
        "started_at_epoch_ms": int(started_at * 1000),
        "config": vars(args),
        "doc_count_planned": len(docs),
        "doc_count_invalid_input": len(invalid_rows),
    }
    write_json(os.path.join(batch_run_dir, "batch_meta.json"), batch_meta)

    manifest_rows: List[Dict[str, Any]] = []
    batch_errors: List[Dict[str, Any]] = []

    for row in invalid_rows:
        manifest_rows.append(dict(row))
        batch_errors.append(
            {
                "doc_key": row.get("source_dir_name"),
                "stage": "discovery",
                "error_type": "invalid_input",
                "error_message": row.get("error", "unknown"),
            }
        )

    if args.doc_concurrency <= 1:
        for doc in docs:
            result = run_document_pipeline(doc=doc, batch_run_id=os.path.basename(batch_run_dir), batch_run_dir=batch_run_dir, args=args)
            manifest_rows.append(result)
            for err in result.get("errors", []) or []:
                batch_errors.append(
                    {
                        "doc_key": result.get("doc_key"),
                        "stage": "document",
                        "error_type": "pipeline_error",
                        "error_message": err,
                    }
                )
    else:
        with ThreadPoolExecutor(max_workers=max(1, args.doc_concurrency)) as ex:
            future_map = {
                ex.submit(
                    run_document_pipeline,
                    doc,
                    os.path.basename(batch_run_dir),
                    batch_run_dir,
                    args,
                ): doc
                for doc in docs
            }
            for fut in as_completed(future_map):
                result = fut.result()
                manifest_rows.append(result)
                for err in result.get("errors", []) or []:
                    batch_errors.append(
                        {
                            "doc_key": result.get("doc_key"),
                            "stage": "document",
                            "error_type": "pipeline_error",
                            "error_message": err,
                        }
                    )

    manifest_rows.sort(key=lambda row: (str(row.get("status", "")), str(row.get("doc_key", row.get("source_dir_name", "")))))
    write_jsonl(os.path.join(batch_run_dir, "batch_manifest.jsonl"), manifest_rows)

    summary = build_batch_aggregates(
        batch_run_dir=batch_run_dir,
        manifest_rows=manifest_rows,
        batch_errors=batch_errors,
    )

    finished_at = time.time()
    batch_meta["finished_at_epoch_ms"] = int(finished_at * 1000)
    batch_meta["elapsed_ms"] = int((finished_at - started_at) * 1000)
    batch_meta["summary"] = {
        "doc_count_total": summary["doc_count_total"],
        "doc_count_success": summary["doc_count_success"],
        "doc_count_skipped_existing": summary["doc_count_skipped_existing"],
        "doc_count_failed": summary["doc_count_failed"],
        "relationship_count_total": summary["relationship_count_total"],
        "extract_fallback_count_total": summary["extract_fallback_count_total"],
        "consensus_fallback_count_total": summary["consensus_fallback_count_total"],
        "token_usage_total": summary["token_usage_total"],
    }
    write_json(os.path.join(batch_run_dir, "batch_meta.json"), batch_meta)

    print("done")
    print(f"elapsed={batch_meta['elapsed_ms']}ms")
    print(f"success={summary['doc_count_success']}")
    print(f"failed={summary['doc_count_failed']}")
    print(f"skipped_existing={summary['doc_count_skipped_existing']}")
    print(f"relationships={summary['relationship_count_total']}")
    print(f"extract_fallbacks={summary['extract_fallback_count_total']}")
    print(f"consensus_fallbacks={summary['consensus_fallback_count_total']}")
    print(f"output={batch_run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
