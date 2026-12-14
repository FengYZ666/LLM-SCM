"""Run the public example and a simulated extraction without model credentials."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "synthetic"
sys.path.insert(0, str(ROOT / "src"))
from llm_scm.extraction import run_batch


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def cli(*args):
    run = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    if run.returncode:
        raise AssertionError(run.stdout + run.stderr)


class OfflinePipeline(unittest.TestCase):
    def test_extract_with_stub(self):
        """Check discovery, input, prompts, parsing and aggregation with fixed replies."""
        doc = read_jsonl(SAMPLE / "aggregate/all_document_index.jsonl")[0]
        example = read_jsonl(SAMPLE / "aggregate/all_supply_relationships.jsonl")[3]
        relation = {k: v for k, v in example.items() if k != "doc_key"}
        replies = {
            "document_profile_extract": doc["document_profile"],
            "filter_supply_yesno": {"decision": "yes", "confidence": 1},
            "extract_supply_text": {"supply_relationships": [relation]},
            "consensus_chunk_extract": {"supply_relationships": [relation]},
        }
        prompt_dir = ROOT / "src/llm_scm/extraction/prompts"
        prompts = {(prompt_dir / (k + ".txt")).read_text(encoding="utf-8").strip(): k for k in replies}
        calls = []

        class Stub:
            model = model_alias = provider = "fixture"

            def chat_json(self, system_prompt, user_prompt, **kwargs):
                stage = prompts[system_prompt]
                calls.append(stage)
                usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                return json.dumps(replies[stage], ensure_ascii=False), usage

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            sample = path / "in" / "one"
            sample.mkdir(parents=True)
            (sample / "full.md").write_text(relation["evidence"], encoding="utf-8")
            # The loader reads full.md and uses the PDF filename to identify the document.
            (sample / "sample-01_origin.pdf").touch()
            args = ["extraction", "--config", str(ROOT / "configs/default.toml"),
                    "--input-root", str(path / "in"), "--out-root", tmp, "--batch-run-id", "run",
                    "--concurrency", "1", "--doc-concurrency", "1"]
            with patch("llm_scm.extraction.runner.create_json_chat_client", return_value=Stub()), \
                    patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_batch.main(), 0)
            self.assertEqual(set(calls), set(replies))
            self.assertEqual(read_jsonl(path / "run/batch_errors.jsonl"), [])
            rows = read_jsonl(path / "run/aggregate/all_supply_relationships.jsonl")
            self.assertEqual(len(rows), 1)
            self.assertEqual({k: rows[0].get(k) for k in relation}, relation)

    def test_graph_from_disclosures(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli("scripts/resolution.py", "--input-batch", SAMPLE, "--out-root", tmp,
                "--run-id", "demo", "--no-enable-llm")
            dest = Path(tmp) / "demo"
            cli("scripts/network_build.py", "--input-run", dest)
            rows = read_jsonl(dest / "resolved/normalized_relationships.jsonl")
            self.assertEqual(len(rows), 6)
            interval = next(r for r in rows if r["product"] == "氟化锂")
            self.assertEqual((interval["time_start_year"], interval["time_end_year"]), (2023, 2024))
            undated = next(r for r in rows if r["product"] == "电芯")
            self.assertEqual(undated["time_status"], "missing")
            self.assertIsNone(undated["time_start_year"])
            self.assertIsNone(undated["time_end_year"])
            graph = json.loads((dest / "graph/network_data_material.json").read_text(encoding="utf-8"))
            core = json.loads((dest / "graph/network_data_material_core_2.json").read_text(encoding="utf-8"))
            self.assertEqual((len(graph["nodes"]), len(graph["edges"])), (5, 5))
            self.assertEqual((len(core["nodes"]), len(core["edges"])), (4, 4))
            carbonate = next(e for e in graph["edges"] if e["label"] == "碳酸锂")
            self.assertEqual((carbonate["supplier_label"], carbonate["buyer_label"], carbonate["count"]),
                             ("示例甲锂盐有限公司", "示例乙正极有限公司", 2))
            self.assertNotIn("示例戊模组有限公司", {n["label"] for n in core["nodes"]})
            self.assertEqual(len(list((dest / "visualization").glob("*.html"))), 2)


if __name__ == "__main__":
    unittest.main()
