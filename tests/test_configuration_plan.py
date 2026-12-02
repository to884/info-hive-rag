"""設定のプレビューが書き込みなしに影響を計算することを確かめる。"""

import asyncio
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rag_config import Config, configure_plan


class CommandReportTests(unittest.TestCase):
    def test_citations_select_only_returned_chunks_and_preserve_pdf_pages(self):
        import rag_server

        wiki = str(Path.cwd())
        one = {"chunk_id": "doc:1", "page": 3, "title": "資料", "raw": "C:/raw/資料.pdf",
               "source_pages": ["sources/資料.md"]}
        two = {"chunk_id": "doc:2", "page": 6, "title": "資料", "raw": None, "source_pages": []}
        ledger = Mock()
        ledger.search_status.return_value = {"status": "completed", "result": json.dumps({"results": [one, two]})}
        with patch.object(rag_server, "configuration"), patch.object(rag_server, "jobs", return_value=ledger):
            returned = asyncio.run(rag_server.search(wiki, "資料"))["results"]

        format_citations = rag_server.format_search_citations
        result = format_citations(wiki, returned, ["doc:2"])["citations"]
        self.assertEqual(len(result), 1)
        self.assertIn("PDF 6 ページ", result[0]["citation"])
        self.assertNotIn("原本", result[0]["citation"])
        with self.assertRaisesRegex(ValueError, "検索結果にない"):
            format_citations(wiki, [returned[0]], ["doc:2"])
        with self.assertRaisesRegex(ValueError, "検索応答"):
            format_citations(wiki, [{**returned[0], "page": 4}], ["doc:1"])
        with self.assertRaisesRegex(ValueError, "検索応答"):
            format_citations(wiki, [one], ["doc:1"])
        with self.assertRaisesRegex(ValueError, "検索応答"):
            format_citations(str(Path(wiki) / "another"), returned, ["doc:1"])

    def test_report_shows_stale_index_jobs_and_retry_targets(self):
        from rag_server import status_report

        result = {"documents": 3, "chunks": 6, "search_blocked": True, "reingest_required": True,
                  "jobs": [{"job_id": "a", "status": "paused", "phase": "抽出", "completed": 1, "total": 2},
                           {"job_id": "b", "status": "failed", "error": "原本を読めない"},
                           {"job_id": "completed-job", "status": "completed"}],
                  "reingest": [{"title": "資料", "paths": ["C:/raw/資料.pdf"], "source_pages": ["sources/資料.md"]}]}
        report = status_report(result)
        for expected in ("PDF 3 件", "完了したジョブは 1 件", "再開待ち", "1/2", "原本を読めない", "/wiki:ingest",
                         "sources/資料.md", "検索できません"):
            self.assertIn(expected, report)
        self.assertNotIn("completed-job", report)
        result["search_blocked"] = False
        self.assertIn("完了したものから検索できます", status_report(result))


class ConfigurationPlanTests(unittest.TestCase):
    def test_preview_fingerprints_effective_configuration_and_classifies_impact(self):
        with TemporaryDirectory() as folder:
            config = Path(folder) / "config.json"
            with patch.dict(os.environ, {"INFO_HIVE_RAG_CONFIG": str(config)}):
                base = Config({"data_dir": folder})
                _, search_only = configure_plan(base, retrieval={"search_nprobes": 15})
                self.assertFalse(search_only["reingest_required"])
                _, model = configure_plan(base, embedding_model="cl-nagoya/ruri-v3-30m")
                self.assertTrue(model["reingest_required"])
                self.assertFalse(model["extraction_changed"])
                _, ocr = configure_plan(base, ocr_mode="always")
                self.assertTrue(ocr["extraction_changed"])
                _, later = configure_plan(Config({"data_dir": folder, "search_nprobes": 10}),
                                           retrieval={"search_nprobes": 15})
                self.assertNotEqual(search_only["plan_sha256"], later["plan_sha256"])
                self.assertFalse(config.exists())
                with self.assertRaises(ValueError):
                    configure_plan(base, ocr_dpi=301)


if __name__ == "__main__":
    unittest.main()
