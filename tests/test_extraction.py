"""抽出と OCR の結果を、埋め込みと分割の方針から切り離して保存する（ADR-0014）回帰試験。"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import rag_pdf
import rag_pdf_layer
from rag_config import MODELS, Config, write_json
from rag_index import Engine


# rag 0.6.0 の索引の方針の指紋（試験の設定ではなく、既定の設定の値）
PINNED_FINGERPRINT = "48605951088f2fc5c45ad3b14dc2a4ebd35142874e58106adfeca22215e48f94"


class FakeEmbedder:
    def __init__(self, dimension):
        self.dimension = dimension

    def encode(self, texts, **_):
        import numpy as np
        return np.tile(np.asarray([1.] + [0.] * (self.dimension - 1), dtype=np.float32), (len(texts), 1))


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("RAG_TEST_RUN_ROOT"),
                                                ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "refs" / "資料.pdf"
        self.source.parent.mkdir()
        self.make_pdf(self.source, "Extraction cache checkpoint")
        self.wiki = self.make_wiki("wiki")
        self.values = {"data_dir": str(self.root / "data"), "embedding_model": "cl-nagoya/ruri-v3-30m",
                       "ocr_mode": "off", "batch_size": 4}
        # 抽出（ページの判定）が呼ばれた回数を数える。キャッシュを使えば呼ばれない。判定は wiki と同じ中身の
        # rag_pdf_layer の中で呼ばれる（ADR-0025）。
        self.inspected = 0
        original = rag_pdf_layer.inspect_page

        def counting(page):
            self.inspected += 1
            return original(page)
        patcher = patch.object(rag_pdf_layer, "inspect_page", counting)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_wiki(self, name):
        wiki = self.root / name
        (wiki / "sources").mkdir(parents=True)
        (wiki / "SCHEMA.md").write_text("# 検証\n", encoding="utf-8")
        return wiki

    @staticmethod
    def make_pdf(path, text, pages=3):
        from reportlab.pdfgen import canvas
        pdf = canvas.Canvas(str(path))
        for number in range(pages):
            pdf.drawString(40, 700, text + " " + str(number))
            pdf.showPage()
        pdf.save()

    def engine(self, **changes):
        config = Config({**self.values, **changes})
        return Engine(config, embedder=FakeEmbedder(MODELS[config.model]))

    def ingest(self, engine, wiki=None, source=None):
        return engine.ingest_pdf(str(wiki or self.wiki), str(source or self.source), "sources/資料.md")

    def pages(self, engine, doc_id):
        return sorted(engine.config.extraction_dir(doc_id).glob("page-*.json"))

    def test_fingerprint_is_pinned(self):
        # 指紋の中身を変えると、すべての利用者の索引が方針の変わった索引になる（ADR-0014）。変えるときはこの値も直す。
        # rag 0.6.0 で、抽出の版 extract-v2 と文字の層の識別を入れて変えた（ADR-0025）。0.4.0〜0.5.3 の値は
        # 1c61f7d933f39d12ba198703de5b65c8a88110116a91f9b619395ce5cbdfc909 だった。
        self.assertEqual(Config({"data_dir": str(self.root / "data")}).fingerprint, PINNED_FINGERPRINT)

    def test_legacy_fingerprint_reproduces_the_0_4_0_value(self):
        # 0.4.0 が wiki ごとに置いた抽出の結果は、0.4.0〜0.5.3 の式の指紋で場所が決まる。後始末で探すために、
        # その式を legacy_fingerprint として残す。既定の設定で、0.4.0〜0.5.3 の指紋と同じ値になる。
        self.assertEqual(Config({"data_dir": str(self.root / "data")}).legacy_fingerprint,
                         "1c61f7d933f39d12ba198703de5b65c8a88110116a91f9b619395ce5cbdfc909")

    def test_cache_lives_in_data_dir_and_is_keyed_by_extraction_settings(self):
        engine = self.engine()
        result = self.ingest(engine)
        cache = engine.config.extraction_dir(result["sha256"])
        self.assertEqual(cache.parent.parent, engine.config.data_dir / "extracted")
        self.assertEqual(cache.parent.name, result["sha256"])
        self.assertEqual(len(self.pages(engine, result["sha256"])), 3)
        self.assertEqual(Path(result["extracted_markdown"]), cache / "document.md")
        # 埋め込みのモデルと分割は鍵に入らない。抽出の設定は入る。
        self.assertEqual(Config({**self.values, "embedding_model": "cl-nagoya/ruri-v3-70m", "chunk_chars": 500}).extraction_key,
                         engine.config.extraction_key)
        self.assertNotEqual(Config({**self.values, "ocr_dpi": 200}).extraction_key, engine.config.extraction_key)
        self.assertNotEqual(Config({**self.values, "ocr_mode": "auto"}).extraction_key, engine.config.extraction_key)

    def test_model_change_reuses_extraction_and_resets_the_index(self):
        first = self.engine()
        result = self.ingest(first)
        stamps = {page.name: page.stat().st_mtime_ns for page in self.pages(first, result["sha256"])}
        self.assertEqual(self.inspected, 3)
        second = self.engine(embedding_model="cl-nagoya/ruri-v3-70m")
        # 取り込み直す前は、方針が変わった索引で検索しない。status は取り込み直す PDF を返す。
        with self.assertRaisesRegex(ValueError, "取り込み直"):
            second.search(str(self.wiki), "Extraction cache", limit=3)
        state = second.status(str(self.wiki))
        self.assertTrue(state["reingest_required"])
        self.assertTrue(state["search_blocked"])
        self.assertEqual([item["sha256"] for item in state["reingest"]], [result["sha256"]])
        self.assertEqual(state["reingest"][0]["paths"], [self.source.as_posix()])
        again = self.ingest(second)
        self.assertEqual(again["status"], "indexed")
        self.assertTrue(again["index_reset"])
        self.assertEqual(self.inspected, 3)  # 抽出し直していない
        self.assertEqual({page.name: page.stat().st_mtime_ns for page in self.pages(second, result["sha256"])}, stamps)
        found = second.search(str(self.wiki), "Extraction cache checkpoint", limit=3)["results"]
        self.assertTrue(found and all(row["sha256"] == result["sha256"] for row in found))
        state = second.status(str(self.wiki))
        self.assertFalse(state["reingest_required"])
        self.assertEqual(state["reingest"], [])
        self.assertEqual(state["documents"], 1)

    def test_reset_keeps_the_list_of_documents_to_reingest(self):
        other = self.root / "refs" / "別の資料.pdf"
        self.make_pdf(other, "Another document entirely")
        first = self.engine()
        kept = self.ingest(first)
        waiting = first.ingest_pdf(str(self.wiki), str(other), "sources/別の資料.md")
        second = self.engine(embedding_model="cl-nagoya/ruri-v3-70m")
        self.ingest(second)  # 索引を空にしてから、1 件目だけ取り込み直す
        state = second.status(str(self.wiki))
        self.assertTrue(state["reingest_required"])
        self.assertFalse(state["search_blocked"])
        self.assertEqual([item["sha256"] for item in state["reingest"]], [waiting["sha256"]])
        self.assertEqual(state["reingest"][0]["source_pages"], ["sources/別の資料.md"])
        # 取り込み直しを待つ文書の抽出の結果は、残っている。
        self.assertTrue(self.pages(second, waiting["sha256"]))
        results = second.search(str(self.wiki), "Another document entirely", limit=5)["results"]
        self.assertTrue(all(row["sha256"] == kept["sha256"] for row in results))
        second.ingest_pdf(str(self.wiki), str(other), "sources/別の資料.md")
        self.assertEqual(second.status(str(self.wiki))["reingest"], [])
        self.assertFalse((second.config.workspace(str(self.wiki)) / "previous-index.json").exists())

    def test_ocr_setting_change_extracts_again_and_keeps_the_previous_result(self):
        first = self.engine()
        result = self.ingest(first)
        previous = first.config.extraction_dir(result["sha256"])
        second = self.engine(ocr_dpi=200)
        self.ingest(second)
        self.assertEqual(self.inspected, 6)
        current = second.config.extraction_dir(result["sha256"])
        self.assertNotEqual(previous, current)
        self.assertEqual(len(list(previous.glob("page-*.json"))), 3)
        self.assertEqual(len(list(current.glob("page-*.json"))), 3)

    def test_same_pdf_in_two_wikis_is_extracted_once(self):
        engine = self.engine()
        other = self.make_wiki("other")
        first = self.ingest(engine)
        second = self.ingest(engine, wiki=other)
        self.assertEqual(first["sha256"], second["sha256"])
        self.assertEqual(second["status"], "indexed")
        self.assertEqual(self.inspected, 3)
        self.assertEqual(first["extracted_markdown"], second["extracted_markdown"])

    def test_old_version_cache_is_removed_only_when_no_wiki_uses_it(self):
        engine = self.engine()
        other = self.make_wiki("other")
        copy = self.root / "refs" / "写し.pdf"
        copy.write_bytes(self.source.read_bytes())
        old = self.ingest(engine)
        engine.ingest_pdf(str(other), str(copy), "sources/資料.md")
        self.make_pdf(self.source, "Second edition")
        self.ingest(engine)  # wiki から古い版が消える。other はまだ使っている
        self.assertTrue(self.pages(engine, old["sha256"]))
        self.make_pdf(copy, "Third edition")
        engine.ingest_pdf(str(other), str(copy), "sources/資料.md")
        self.assertFalse(engine.config.extraction_dir(old["sha256"]).exists())
        self.assertFalse((engine.config.data_dir / "extracted" / old["sha256"]).exists())

    def test_cleanup_removes_caches_of_every_extraction_setting(self):
        first = self.engine()
        old = self.ingest(first)
        self.ingest(self.engine(ocr_dpi=200), wiki=self.make_wiki("other"))
        self.make_pdf(self.source, "Second edition")
        self.ingest(first)
        # other は ocr_dpi=200 の指紋で同じ版を使っているので、まだ残る。
        self.assertTrue((first.config.data_dir / "extracted" / old["sha256"]).exists())

    def test_failed_embedding_after_model_change_keeps_the_old_index(self):
        first = self.engine()
        result = self.ingest(first)
        second = self.engine(embedding_model="cl-nagoya/ruri-v3-70m")

        class Broken:
            def encode(self, texts, **_):
                raise RuntimeError("モデルを取得できない")
        second._embedder = Broken()
        with self.assertRaisesRegex(RuntimeError, "モデルを取得できない"):
            self.ingest(second)
        # 設定を戻せば、前の索引をそのまま使える。
        again = self.engine()
        self.assertEqual(again.status(str(self.wiki))["documents"], 1)
        self.assertFalse(again.status(str(self.wiki))["reingest_required"])
        found = again.search(str(self.wiki), "Extraction cache checkpoint", limit=3)["results"]
        self.assertTrue(found and all(row["sha256"] == result["sha256"] for row in found))

    def test_reingested_then_replaced_version_cache_is_removed(self):
        other = self.root / "refs" / "別の資料.pdf"
        self.make_pdf(other, "Another document entirely")
        first = self.engine()
        old = self.ingest(first)
        first.ingest_pdf(str(self.wiki), str(other), "sources/別の資料.md")
        second = self.engine(embedding_model="cl-nagoya/ruri-v3-70m")
        self.ingest(second)  # 空にして、1 件目を取り込み直す。別の資料は取り込み直しを待つ
        self.make_pdf(self.source, "Second edition")
        self.ingest(second)  # 取り込み直した版を置き換える
        self.assertFalse((second.config.extraction_root / old["sha256"]).exists())

    def test_version_replaced_after_reset_is_dropped_and_its_cache_removed(self):
        first = self.engine()
        old = self.ingest(first)
        self.make_pdf(self.source, "Edited while the model changed")
        second = self.engine(embedding_model="cl-nagoya/ruri-v3-70m")
        new = self.ingest(second)
        self.assertNotEqual(old["sha256"], new["sha256"])
        state = second.status(str(self.wiki))
        self.assertEqual(state["reingest"], [])
        self.assertFalse((second.config.workspace(str(self.wiki)) / "previous-index.json").exists())
        self.assertFalse((second.config.extraction_root / old["sha256"]).exists())

    def test_two_changes_in_a_row_keep_every_source_page(self):
        first = self.engine()
        first.ingest_pdf(str(self.wiki), str(self.source), "sources/資料.md")
        first.ingest_pdf(str(self.wiki), str(self.source), "sources/別のページ.md")
        other = self.root / "refs" / "別の資料.pdf"
        self.make_pdf(other, "Another document entirely")
        first.ingest_pdf(str(self.wiki), str(other), "sources/別の資料.md")
        second = self.engine(embedding_model="cl-nagoya/ruri-v3-70m")
        second.ingest_pdf(str(self.wiki), str(self.source), "sources/資料.md")  # 空にして 1 件だけ取り込み直す
        third = self.engine(embedding_model="cl-nagoya/ruri-v3-130m")
        state = third.status(str(self.wiki))
        pages = {item["sha256"]: item["source_pages"] for item in state["reingest"]}
        self.assertEqual(len(pages), 2)
        third.ingest_pdf(str(self.wiki), str(other), "sources/別の資料.md")  # もう一度空にする
        item = [item for item in third.status(str(self.wiki))["reingest"]][0]
        self.assertEqual(item["source_pages"], ["sources/別のページ.md", "sources/資料.md"])

    def legacy_layout(self, engine, *sources):
        """取り込んだ文書の抽出の結果を、0.4.0 の置き場所に戻す（0.4.0 で取り込んだ状態を作る）。"""
        for source in sources:
            doc_id = hashlib.sha256(source.read_bytes()).hexdigest()
            generation = hashlib.sha256((doc_id + engine.config.legacy_fingerprint).encode("ascii")).hexdigest()
            legacy = engine.config.workspace(str(self.wiki)) / "extracted" / generation
            legacy.parent.mkdir(parents=True, exist_ok=True)
            os.replace(engine.config.extraction_dir(doc_id), legacy)

    def test_raising_the_extraction_revision_reindexes_with_the_new_extraction(self):
        engine = self.engine()
        self.ingest(engine)
        with patch("rag_config.EXTRACT_REVISION", "extract-v3"):
            # 抽出の版を上げると、方針が変わった索引になる。取り込み直すまで前の抽出で検索しない。
            self.assertTrue(engine.status(str(self.wiki))["reingest_required"])
            with self.assertRaisesRegex(ValueError, "取り込み直"):
                engine.search(str(self.wiki), "Extraction cache checkpoint", limit=3)
            again = self.ingest(engine)
            self.assertEqual(again["status"], "indexed")
            self.assertTrue(again["index_reset"])
            self.assertIn("extract-v3", again["extracted_markdown"])
            self.assertTrue(Path(again["extracted_markdown"]).is_file())
            self.assertEqual(self.inspected, 6)
            found = engine.search(str(self.wiki), "Extraction cache checkpoint", limit=3)["results"]
            self.assertTrue(found)

    def test_same_content_at_two_paths_stays_in_the_list_until_both_are_reingested(self):
        copy = self.root / "refs" / "写し.pdf"
        copy.write_bytes(self.source.read_bytes())
        first = self.engine()
        self.ingest(first)
        first.ingest_pdf(str(self.wiki), str(copy), "sources/写し.md")
        second = self.engine(embedding_model="cl-nagoya/ruri-v3-70m")
        self.ingest(second)
        state = second.status(str(self.wiki))
        self.assertTrue(state["reingest_required"])
        self.assertEqual([item["paths"] for item in state["reingest"]], [[copy.as_posix()]])
        second.ingest_pdf(str(self.wiki), str(copy), "sources/写し.md")
        self.assertEqual(second.status(str(self.wiki))["reingest"], [])

    def test_unreachable_folder_keeps_its_pdf_in_the_list(self):
        far = self.root / "network" / "資料.pdf"
        far.parent.mkdir()
        far.write_bytes(self.source.read_bytes())
        other = self.root / "refs" / "別の資料.pdf"
        self.make_pdf(other, "Another document entirely")
        first = self.engine()
        first.ingest_pdf(str(self.wiki), str(far), "sources/資料.md")
        first.ingest_pdf(str(self.wiki), str(other), "sources/別の資料.md")
        second = self.engine(embedding_model="cl-nagoya/ruri-v3-70m")
        second.ingest_pdf(str(self.wiki), str(other), "sources/別の資料.md")
        hidden = self.root / "network-offline"
        os.replace(far.parent, hidden)  # ネットワークドライブが一時的に切れた（フォルダーごと見えない）
        try:
            self.make_pdf(other, "Edited while offline")
            second.ingest_pdf(str(self.wiki), str(other), "sources/別の資料.md")
            state = second.status(str(self.wiki))
            self.assertEqual([item["paths"] for item in state["reingest"]], [[far.as_posix()]])
            self.assertTrue((second.config.extraction_root / hashlib.sha256(self.source.read_bytes()).hexdigest()).exists())
        finally:
            os.replace(hidden, far.parent)
        # ファイルだけが消えた（フォルダーはある）ときは、一覧から外す。
        far.unlink()
        self.make_pdf(other, "Edited again")
        second.ingest_pdf(str(self.wiki), str(other), "sources/別の資料.md")
        self.assertEqual(second.status(str(self.wiki))["reingest"], [])

    def test_gone_is_true_only_when_the_file_is_surely_missing(self):
        import rag_index
        place = self.source.as_posix()
        self.assertFalse(Engine._gone(place))
        original = os.stat

        def denied(path, *args, **kwargs):
            if os.fspath(path) == place:
                raise PermissionError(13, "アクセスが拒否されました", place)
            return original(path, *args, **kwargs)
        with patch.object(rag_index.os, "stat", denied):
            self.assertFalse(Engine._gone(place))  # 権限が足りず確かめられないときは、消えたとみなさない
        missing = (self.root / "refs" / "ない.pdf").as_posix()
        self.assertTrue(Engine._gone(missing))
        self.assertFalse(Engine._gone((self.root / "ないフォルダー" / "資料.pdf").as_posix()))

    def test_second_change_before_reingest_keeps_every_path(self):
        copy = self.root / "refs" / "写し.pdf"
        copy.write_bytes(self.source.read_bytes())
        first = self.engine()
        self.ingest(first)
        first.ingest_pdf(str(self.wiki), str(copy), "sources/写し.md")
        self.ingest(self.engine(embedding_model="cl-nagoya/ruri-v3-70m"))  # 資料.pdf だけ取り込み直す
        third = self.engine(embedding_model="cl-nagoya/ruri-v3-130m")
        paths = [set(item["paths"]) for item in third.status(str(self.wiki))["reingest"]]
        self.assertEqual(paths, [{self.source.as_posix(), copy.as_posix()}])

    def test_0_4_0_extraction_is_not_adopted_after_raising_the_extraction_revision(self):
        engine = self.engine()
        self.ingest(engine)
        self.legacy_layout(engine, self.source)
        workspace = engine.config.workspace(str(self.wiki))
        (workspace / "catalog.sqlite").unlink()  # 0.4.0 の結果だけが残った状態で取り込み直させる
        for name in ("lance", "index-state.json"):
            path = workspace / name
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        result = self.ingest(engine)
        self.assertEqual(self.inspected, 6)  # 0.4.0 の結果を新しい版として使わず、抽出し直した
        self.assertEqual(len(self.pages(engine, result["sha256"])), 3)
        self.assertIn("extract-v2", result["extracted_markdown"])

    def test_embedding_checkpoint_is_not_reused_after_raising_the_extraction_revision(self):
        import numpy as np

        class Counting(FakeEmbedder):
            def __init__(self):
                super().__init__(256)
                self.texts = 0

            def encode(self, texts, **_):
                self.texts += len(texts)
                return super().encode(texts)
        engine = Engine(Config({**self.values, "batch_size": 1}), embedder=Counting())

        def stop(phase, completed, total):
            if phase == "埋め込み" and completed == 1:
                raise RuntimeError("最初のバッチのあとで止まった")
        with self.assertRaisesRegex(RuntimeError, "止まった"):
            engine.ingest_pdf(str(self.wiki), str(self.source), "sources/資料.md", progress=stop)
        engine._embedder.texts = 0
        with patch("rag_config.EXTRACT_REVISION", "extract-v3"):
            result = self.ingest(engine)
            self.assertEqual(engine._embedder.texts, result["chunks"])  # 前の版の途中経過を飛ばさない
            generation = engine.config.generation(result["sha256"])
        rows = engine._table(engine.config.workspace(str(self.wiki))).search().where(
            f"generation = '{generation}'").limit(100).to_list()
        self.assertEqual(len(rows), result["chunks"])

    def test_0_4_0_extraction_of_a_version_replaced_after_reset_is_removed(self):
        first = self.engine()
        self.ingest(first)
        self.legacy_layout(first, self.source)
        legacy = first.config.workspace(str(self.wiki)) / "extracted"
        self.make_pdf(self.source, "Edited while the model changed")
        self.ingest(self.engine(embedding_model="cl-nagoya/ruri-v3-70m"))
        self.assertFalse(legacy.exists())

    def test_restoring_old_content_after_cleanup_extracts_again(self):
        engine = self.engine()
        original = self.source.read_bytes()
        first = self.ingest(engine)
        self.make_pdf(self.source, "Second edition")
        self.ingest(engine)
        self.source.write_bytes(original)
        again = self.ingest(engine)
        self.assertEqual(again["sha256"], first["sha256"])
        self.assertEqual(again["status"], "indexed")
        table = engine._table(engine.config.workspace(str(self.wiki)))
        rows = table.search().where(f"doc_id = '{first['sha256']}'").limit(100).to_list()
        self.assertEqual(len(rows), again["chunks"])


class ConfigureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("RAG_TEST_RUN_ROOT"),
                                                ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.config_file = self.root / "config.json"
        write_json(self.config_file, {"data_dir": str(self.root / "data"), "embedding_model": "cl-nagoya/ruri-v3-30m"})
        patcher = patch.dict(os.environ, {"INFO_HIVE_RAG_CONFIG": str(self.config_file)})
        patcher.start()
        self.addCleanup(patcher.stop)
        import rag_server
        self.server = rag_server
        # 試験ではワーカーを起動しない。
        host = patch.object(rag_server, "WorkerHost")
        host.start()
        self.addCleanup(host.stop)
        for name in ("_engine", "_config", "_jobs", "_host"):
            setattr(rag_server, name, None)

    def saved(self):
        return json.loads(self.config_file.read_text(encoding="utf-8"))

    def test_preview_and_apply_use_the_same_fingerprint(self):
        before = self.server.configuration().path.read_bytes()
        preview = self.server.preview_configure(ocr_mode="always")
        self.assertTrue(preview["extraction_changed"])
        self.assertEqual(self.server.configuration().path.read_bytes(), before)
        self.assertIsNone(self.server._host)
        self.server.configure(retrieval={"search_nprobes": 30})
        changed = self.server.configuration().path.read_bytes()
        with self.assertRaisesRegex(ValueError, "確認した設定案"):
            self.server.apply_configure(preview["plan_sha256"], ocr_mode="always")
        self.assertEqual(self.server.configuration().path.read_bytes(), changed)
        preview = self.server.preview_configure(ocr_mode="always")
        self.assertEqual(self.server.apply_configure(preview["plan_sha256"], ocr_mode="always"), preview)

    def test_configure_rejects_a_saved_config_changed_in_another_session(self):
        preview = self.server.preview_configure(ocr_mode="always")
        changed = {**self.saved(), "data_dir": str(self.root / "another-data")}
        write_json(self.config_file, changed)
        with self.assertRaisesRegex(ValueError, "接続を開き直して"):
            self.server.preview_configure(ocr_mode="always")
        with self.assertRaisesRegex(ValueError, "接続を開き直して"):
            self.server.apply_configure(preview["plan_sha256"], ocr_mode="always")
        self.assertEqual(self.saved(), changed)
        self.assertIsNone(self.server._host)

    def test_failed_config_write_keeps_the_running_worker(self):
        self.server.configure()
        current = self.server._host
        current.reset_mock()
        preview = self.server.preview_configure(ocr_mode="always")
        with patch.object(self.server, "write_json", side_effect=OSError("保存できない")):
            with self.assertRaises(OSError):
                self.server.apply_configure(preview["plan_sha256"], ocr_mode="always")
        self.assertIs(self.server._host, current)
        current.close.assert_not_called()
        self.assertNotIn("ocr_mode", self.saved())

    def test_ocr_settings_can_be_changed(self):
        result = self.server.configure(ocr_mode="always", ocr_dpi=200)
        self.assertEqual(self.saved()["ocr_mode"], "always")
        self.assertEqual(self.saved()["ocr_dpi"], 200)
        self.assertEqual((result["ocr_mode"], result["ocr_dpi"]), ("always", 200))
        self.assertTrue(result["reingest_required"])
        self.assertTrue(result["extraction_changed"])

    def test_model_change_needs_reingest_but_not_extraction(self):
        result = self.server.configure(embedding_model="cl-nagoya/ruri-v3-70m")
        self.assertTrue(result["reingest_required"])
        self.assertFalse(result["extraction_changed"])

    def test_data_dir_change_needs_reingest(self):
        result = self.server.configure(data_dir=str(self.root / "elsewhere"))
        self.assertTrue(result["reingest_required"])
        self.assertTrue(result["extraction_changed"])

    def test_retrieval_change_needs_nothing(self):
        result = self.server.configure(retrieval={"search_nprobes": 30})
        self.assertFalse(result["reingest_required"])
        self.assertFalse(result["extraction_changed"])
        self.assertNotIn("ocr_mode", self.saved())

    def test_invalid_ocr_settings_are_rejected_and_not_saved(self):
        for values in ({"ocr_mode": "sometimes"}, {"ocr_mode": ""}, {"ocr_dpi": 0}, {"ocr_dpi": 71}, {"ocr_dpi": 301}):
            with self.assertRaises(ValueError):
                self.server.configure(**values)
        self.assertNotIn("ocr_mode", self.saved())
        self.assertNotIn("ocr_dpi", self.saved())


if __name__ == "__main__":
    unittest.main()
