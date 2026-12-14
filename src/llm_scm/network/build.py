from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict

from llm_scm.common.run_config import load_config_section, preparse_config
from llm_scm.resolution.io_utils import ensure_dir, load_json, load_jsonl, write_json
from llm_scm.resolution.visualization import build_graph_payload, write_interactive_html


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    config_args = preparse_config(argv)
    config_defaults = load_config_section(config_args.config, "network_build")
    parser = argparse.ArgumentParser(description="Build material supply network graphs from normalized postprocess output")
    parser.add_argument("--config", default=config_args.config, help="Path to .toml or .json run config")
    parser.add_argument("--input-run", required="input_run" not in config_defaults, help="Resolution run directory produced by scripts/resolution")
    parser.add_argument("--material-visualization-file", default="relationships_network_material.html", help="Material supply graph html filename")
    parser.add_argument("--core-visualization-file", default="relationships_network_material_core_2.html", help="2-core material supply graph html filename")
    parser.set_defaults(**config_defaults)
    return parser.parse_args(argv)


def _unwrap_company_registry(payload: Any) -> list[Dict[str, Any]]:
    if isinstance(payload, dict):
        return list(payload.get("companies") or [])
    if isinstance(payload, list):
        return payload
    raise ValueError("invalid company registry payload")


def main() -> int:
    args = parse_args()
    started_at = time.time()

    run_dir = Path(args.input_run).resolve()
    relationships_path = run_dir / "resolved" / "normalized_relationships.jsonl"
    company_registry_path = run_dir / "canonical" / "company_registry_effective.json"
    graph_dir = run_dir / "graph"
    visualization_dir = run_dir / "visualization"
    meta_dir = run_dir / "meta"

    if not relationships_path.exists():
        raise FileNotFoundError(f"missing normalized relationships: {relationships_path}")
    if not company_registry_path.exists():
        raise FileNotFoundError(f"missing effective company registry: {company_registry_path}")

    ensure_dir(str(graph_dir))
    ensure_dir(str(visualization_dir))
    ensure_dir(str(meta_dir))

    normalized_relationships = load_jsonl(relationships_path)
    effective_company_registry = _unwrap_company_registry(load_json(company_registry_path))

    material_graph_payload = build_graph_payload(normalized_relationships, effective_company_registry, mode="material")
    core_graph_payload = build_graph_payload(normalized_relationships, effective_company_registry, mode="material_core_2")

    write_json(graph_dir / "network_data_material.json", material_graph_payload)
    write_json(graph_dir / "network_data_material_core_2.json", core_graph_payload)
    write_interactive_html(
        visualization_dir / args.material_visualization_file,
        material_graph_payload,
        title=f"Material Supply Network: {run_dir.name}",
        description="企业侧保留已匹配和候选新实体，产品侧仅保留锂电材料供应链范围内关系，并按产品拆边。",
    )
    write_interactive_html(
        visualization_dir / args.core_visualization_file,
        core_graph_payload,
        title=f"Material Supply Network: {run_dir.name} / 2-core",
        description="在材料供应链图基础上迭代保留至少连接 2 个不同企业的核心节点。",
    )

    summary = {
        "input_run": str(run_dir),
        "relationship_count": len(normalized_relationships),
        "material_graph_node_count": len(material_graph_payload["nodes"]),
        "material_graph_edge_count": len(material_graph_payload["edges"]),
        "material_core_2_graph_node_count": len(core_graph_payload["nodes"]),
        "material_core_2_graph_edge_count": len(core_graph_payload["edges"]),
        "elapsed_ms": int((time.time() - started_at) * 1000),
        "outputs": {
            "material_graph_json": os.path.abspath(graph_dir / "network_data_material.json"),
            "material_core_2_graph_json": os.path.abspath(graph_dir / "network_data_material_core_2.json"),
            "material_html": os.path.abspath(visualization_dir / args.material_visualization_file),
            "material_core_2_html": os.path.abspath(visualization_dir / args.core_visualization_file),
        },
    }
    write_json(meta_dir / "network_build_summary.json", summary)

    print("[done]", flush=True)
    print(f"output={run_dir}")
    print(
        f"material_graph_edges={summary['material_graph_edge_count']} "
        f"material_core_2_graph_edges={summary['material_core_2_graph_edge_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
