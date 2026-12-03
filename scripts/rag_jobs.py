"""PDF の登録と進捗を保存する共通コア。モデルはワーカーだけが読み込む。"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path

from filelock import FileLock

from rag_config import Config


class JobCancelled(Exception):
    """キャンセル済み、または別の実行者に移ったジョブ。"""


class Jobs:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        # 0.3.0 の jobs.sqlite は開かない（ADR-0013）。
        self.path = self.data_dir / "jobs-v2.sqlite"
        # 台帳の作成と前の版からの移行を、プロセスをまたいで 1 本ずつ通す。同じ台帳を 2 つ以上の接続が同時に開くと、
        # WAL への切り替え（busy_timeout が効かないことがある）と、列の一覧を読んでから列を足す段が競合する（PR #12）
        with FileLock(str(self.data_dir / "jobs-v2.init.lock"), timeout=60), self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS ingest_jobs (
                    id TEXT PRIMARY KEY, wiki TEXT NOT NULL, source TEXT NOT NULL,
                    source_page TEXT NOT NULL, title TEXT NOT NULL, size INTEGER, mtime_ns INTEGER,
                    config TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
                    phase TEXT NOT NULL DEFAULT '受付', completed INTEGER NOT NULL DEFAULT 0,
                    total INTEGER NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0,
                    owner TEXT, error TEXT, result TEXT, created_at REAL, updated_at REAL,
                    publication_started INTEGER NOT NULL DEFAULT 0, request_key TEXT NOT NULL,
                    dev TEXT, ino TEXT);
                CREATE INDEX IF NOT EXISTS ingest_jobs_request ON ingest_jobs(request_key, status);
                CREATE TABLE IF NOT EXISTS search_requests (
                    id TEXT PRIMARY KEY, config TEXT NOT NULL, wiki TEXT NOT NULL,
                    query TEXT NOT NULL, result_limit INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued', result TEXT, error TEXT,
                    updated_at REAL NOT NULL);
            """)
            # rag 0.6.0 で、確認を当てる作り直しのジョブ（kind='review'）を足した（ADR-0025）。前の版の台帳には列を足す。
            # 列の一覧を読んでから列を足すまでを、書き込みのトランザクションでも守る（上のロックを使わずに台帳を
            # 開く古い版のプロセスがあっても、"duplicate column name" で止まらないように）
            db.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in db.execute("PRAGMA table_info(ingest_jobs)")}
            for name, declaration in (("kind", "TEXT NOT NULL DEFAULT 'ingest'"), ("doc_id", "TEXT"),
                                      ("rerun", "INTEGER NOT NULL DEFAULT 0"), ("review_version", "INTEGER"),
                                      ("queued_at", "REAL"), ("ocr_mode", "TEXT")):
                if name not in columns:
                    db.execute(f"ALTER TABLE ingest_jobs ADD COLUMN {name} {declaration}")
            # 旧版から失敗したジョブを再試行しても、旧ワーカーの待ち行列に戻さない。
            db.execute("""
                CREATE TRIGGER IF NOT EXISTS ingest_jobs_keep_ocr_queue
                AFTER UPDATE OF status ON ingest_jobs
                WHEN NEW.ocr_mode IS NOT NULL AND NEW.status IN ('queued','paused')
                BEGIN
                    UPDATE ingest_jobs SET status='ocr_' || NEW.status WHERE id=NEW.id;
                END
            """)

    @contextmanager
    def connect(self):
        # sqlite3.Connection の with だけでは close されないため、明示的に閉じる。
        with closing(sqlite3.connect(self.path, timeout=15)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=15000")
            with db:
                yield db

    def register(self, config: Config, wiki_root: str, source: str, source_page: str, title: str = "",
                 ocr_mode: str | None = None) -> dict:
        config.validate_pdf_ocr_mode(ocr_mode)
        wiki = Path(wiki_root).expanduser().resolve()
        config.workspace(str(wiki))
        path = config.pdf_path(source)
        page = config.source_page(wiki, source_page)
        stat = os.stat(path)
        key = [os.path.normcase(str(wiki)), str(path), stat.st_size, stat.st_mtime_ns,
               config.fingerprint, page, title.strip()]
        if ocr_mode is not None:
            key.append(ocr_mode)
        request_key = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode("utf-8")).hexdigest()
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            # 同じ登録が受け付け済みか処理中なら、そのジョブを返す。完了、失敗、キャンセルしかなければ
            # 新しいジョブにする。大きさと更新時刻を変えずに中身を差し替えた PDF も読み直すため（ADR-0013）。
            row = db.execute("""SELECT id FROM ingest_jobs WHERE request_key=?
                AND status IN ('queued','running','paused','ocr_queued','ocr_running','ocr_paused')
                ORDER BY created_at DESC LIMIT 1""", (request_key,)).fetchone()
            if row:
                identity = row[0]
            else:
                identity = uuid.uuid4().hex
                db.execute("""INSERT INTO ingest_jobs
                    (id,wiki,source,source_page,title,size,mtime_ns,config,created_at,updated_at,request_key,dev,ino,ocr_mode,status)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (identity, str(wiki), config.pdf_source(source), page, title.strip(), stat.st_size, stat.st_mtime_ns,
                     json.dumps(config.snapshot(), ensure_ascii=False), now, now, request_key, str(stat.st_dev), str(stat.st_ino),
                     ocr_mode, "ocr_queued" if ocr_mode is not None else "queued"))
        return self.status(str(wiki), identity)

    def register_rebuild(self, config: Config, wiki_root: str, doc_id: str, version: int) -> dict | None:
        """台帳の版 version を受け持つ、確認の結果を当てる作り直しのジョブを登録する（ADR-0025）。wiki と PDF ごとに 1 つ。

        ジョブの行が、受け持つ台帳の版（review_version）を持つ。確かめることと登録することを、ジョブの DB の 1 つの
        トランザクションで行う。取り込みのジョブの重複の除き方（request_key）は使わない。

        - 同じ wiki と PDF の作り直しが待っていれば、それに version を受け持たせて返す（始めるときに台帳の最新の版を読む）。
        - 処理中なら rerun の印も付け、終わったときにもう一度待ちに戻す（処理中に受け付けた確認を取りこぼさない）。
        - version を受け持ったジョブが、状態によらず（取り消し、失敗、完了を含めて）あれば、登録せずに None を返す。
          確認を受け付けた側と、状態からの登録し直しの、どちらが先に登録しても、同じ版を 2 度登録しない。取り消したジョブと
          失敗したジョブを、利用者の明示的な再試行なしに復活させない。受け持ったジョブは rebuild_for で引ける。
        """
        wiki = Path(wiki_root).expanduser().resolve()
        config.workspace(str(wiki))
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("""SELECT 1 FROM ingest_jobs WHERE kind='review' AND wiki=? AND doc_id=?
                    AND review_version>=? LIMIT 1""", (str(wiki), doc_id, int(version))).fetchone():
                return None
            row = db.execute("""SELECT id,status FROM ingest_jobs WHERE kind='review' AND wiki=? AND doc_id=?
                AND status IN ('queued','running','paused') ORDER BY created_at DESC LIMIT 1""", (str(wiki), doc_id)).fetchone()
            if row:
                identity = row["id"]
                db.execute("UPDATE ingest_jobs SET review_version=MAX(COALESCE(review_version,0),?),updated_at=? WHERE id=?",
                           (int(version), now, identity))
                if row["status"] == "running":
                    db.execute("UPDATE ingest_jobs SET rerun=1,updated_at=? WHERE id=?", (now, identity))
            else:
                identity = uuid.uuid4().hex
                db.execute("""INSERT INTO ingest_jobs
                    (id,wiki,source,source_page,title,size,mtime_ns,config,created_at,updated_at,request_key,kind,doc_id,phase,
                     review_version)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (identity, str(wiki), "", "", "", 0, 0, json.dumps(config.snapshot(), ensure_ascii=False), now, now,
                     "review:" + identity, "review", doc_id, "確認の結果を当てる作り直しを受付", int(version)))
        return self.status(str(wiki), identity)

    def rebuild_for(self, wiki_root: str, doc_id: str, version: int) -> dict | None:
        """台帳の版 version を受け持った、いちばん新しい作り直しのジョブ。"""
        wiki = str(Path(wiki_root).expanduser().resolve())
        with self.connect() as db:
            row = db.execute("""SELECT id FROM ingest_jobs WHERE kind='review' AND wiki=? AND doc_id=? AND review_version>=?
                ORDER BY created_at DESC LIMIT 1""", (wiki, doc_id, int(version))).fetchone()
        return self.status(wiki, row[0]) if row else None

    def status(self, wiki_root: str, job_id: str, page_report_from: int = 0, threshold: float | None = None) -> dict:
        """ジョブの状態を返す。結果の page_report の一覧は、page_report_from の位置から 200 個の範囲を返す。

        page_report の確認の状態（印の付いた行があるページ、確認待ち、反映待ちなど）は、返すときに、その wiki の台帳と
        公開した版から作る。threshold を省くと、ジョブを登録したときの設定の閾値を使う。
        """
        wiki = str(Path(wiki_root).expanduser().resolve())
        with self.connect() as db:
            row = db.execute("SELECT * FROM ingest_jobs WHERE id=? AND wiki=?", (job_id, wiki)).fetchone()
        if row is None:
            raise ValueError("この wiki に指定のジョブがありません。")
        result = dict(row)
        # OCR 方針を指定したジョブの状態は旧ワーカーが取れないよう区別し、MCP では既存の状態名で返す。
        result["status"] = result["status"].removeprefix("ocr_")
        job_config = json.loads(result["config"])
        result.pop("config")
        result.pop("rerun", None)
        result.pop("owner")
        result.pop("request_key")
        result.pop("dev")
        result.pop("ino")
        result["job_id"] = result.pop("id")
        result["result"] = json.loads(result["result"]) if result["result"] else None
        if result["result"] and result["result"].get("page_report"):
            from rag_pdf import render_page_report
            report = result["result"]["page_report"]
            if threshold is None:
                threshold = Config(job_config).ocr_confidence_threshold
            report = self._with_review(report, job_config, wiki, result["result"].get("sha256") or result.get("doc_id"),
                                       threshold, use_published_extraction=result["status"] == "completed")
            result["result"]["page_report"] = render_page_report(report, page_report_from)
            review = report.get("review", {})
            if review.get("extracted_markdown"):
                # PDF の OCR 方針や確認が変わったあとは、公開している版の本文を返す。
                result["result"]["extracted_markdown"] = review["extracted_markdown"]
                result["result"]["extraction"] = report.get("extraction", result["result"].get("extraction"))
            if review.get("indexed"):
                # 本文に付ける確認の版も、公開している版の値にする
                result["result"]["review"] = {"ledger_version": review["ledger_version"],
                                              "published_version": review["published_version"]}
        return result

    @staticmethod
    def _with_review(report: dict, job_config: dict, wiki: str, doc_id: str | None, threshold: float, *,
                     use_published_extraction: bool = False) -> dict:
        """page_report に、印の付いた行があるページと確認の状態を足す（ADR-0025 の「状態の表示」）。"""
        from rag_config import OCR_CONFIDENCE_THRESHOLD_CALIBRATED
        from rag_ocr_flags import OCR_FLAG_REVISION
        from rag_pdf_layer import page_ranges
        from rag_review import (Ledger, document_ocr_confidence, load_summary, published_documents,
                                published_folder, review_lists)
        confidence = report.get("confidence") or {}
        # 確認の状態は、ジョブを保存したときの記録ではなく、その wiki で今公開している版の要約から作る
        # （OCR をやり直して本文が変わったあとも、公開している版の状態を返す）。文書がその wiki の索引になければ、
        # ジョブの記録の確信度だけを使い、確認の状態は返さない
        job_summary = {int(page): entry for page, entry in confidence.get("pages", {}).items()}
        summary = job_summary
        published_version, ledger_version, ledger_decisions, published_decisions, published = 0, 0, {}, {}, None
        extraction = None
        if doc_id:
            folder = Config(job_config).workspace(wiki)
            # 公開している generation を読んでから要約を読むあいだに、次の版の公開と前の版の後始末が入ると、要約が消える。
            # generation を読み直し、要約と同じ時点のものだけを使う。前のジョブの記録の要約には戻らない（OCR の本文が
            # 変わったあとに、古くなった確認を当たっていると誤って示すため）
            published, loaded = None, None
            for _ in range(5):
                extraction = None
                published = published_documents(folder).get(doc_id)
                if not published:
                    break
                loaded = load_summary(folder, doc_id, published["generation"])
                mode = published["ocr_mode"]
                switched = use_published_extraction and mode is not None and mode != report.get("ocr", {}).get("mode")
                if switched:
                    path = published_folder(folder, doc_id, published["generation"]) / "extraction.json"
                    try:
                        extraction = json.loads(path.read_text(encoding="utf-8"))
                    except FileNotFoundError:
                        pass
                if (loaded is not None and not switched) or published_documents(folder).get(doc_id) == published:
                    if switched and extraction is None:
                        published = None  # 公開中の本文を読めなければ、以前の本文に別の版の確認を合わせない。
                    break
            snapshot = Ledger(folder).state(doc_id, published["review_version"] if published else 0)
            ledger_version = snapshot["version"]
            if published:
                published_version = published["review_version"]
                summary = loaded if loaded is not None else {}  # 要約がない版では、確認の状態を返さない
                ledger_decisions, published_decisions = snapshot["latest"], snapshot["published"]
        if extraction is not None:
            report = extraction["page_report"]
            confidence = report.get("confidence") or {}
        lists = dict(report["lists"])
        for name, numbers in review_lists(summary, ledger_decisions, published_decisions, threshold).items():
            lists[name] = {"count": len(numbers), "ranges": page_ranges(numbers)}
        markdown = extraction["extracted_markdown"] if extraction is not None else None
        if published:
            reviewed = published_folder(folder, doc_id, published["generation"]) / "document.md"
            if published_version and reviewed.exists():
                markdown = str(reviewed)
        # 同じ OCR 方針でも、解像度などが変わると別の抽出になる。ジョブのページ一覧に公開版を合わせるときは、
        # OCR ページごとの本文と信頼度が同じことを確かめる。公開版のページ一覧を読めた場合はその要約を使う。
        confidence_pages = summary
        if published and extraction is None:
            fields = ("ocr_sha256", "confidence_min", "confidence_revision")
            confidence_pages = {
                n: entry for n, entry in summary.items() if n in job_summary and
                all(entry.get(field) == job_summary[n].get(field) for field in fields)
            }
        document_min = document_ocr_confidence(report, confidence_pages) if use_published_extraction else None
        return {**report, "lists": lists,
                "review": {"ledger_version": ledger_version, "published_version": published_version,
                           "indexed": bool(published),
                           # 確認を当てた本文（公開している版）。確認の結果がなければ None（ジョブの extracted_markdown を読む）
                           "extracted_markdown": markdown},
                "confidence": {"revision": confidence.get("revision"), "threshold": threshold,
                               "document_min": document_min,
                               "threshold_calibrated": OCR_CONFIDENCE_THRESHOLD_CALIBRATED,
                               # 行の印の決め方の版（ADR-0025 の「行の印」）。確認が要るページは、印の付いた行で決まる
                               "flag_revision": OCR_FLAG_REVISION}}

    def completed_document(self, wiki_root: str, job_id: str) -> str:
        """完了した取り込みのジョブの PDF の SHA-256 を返す。失敗したジョブと作り直しのジョブは受け付けない。"""
        wiki = str(Path(wiki_root).expanduser().resolve())
        with self.connect() as db:
            row = db.execute("SELECT status,result,kind FROM ingest_jobs WHERE id=? AND wiki=?", (job_id, wiki)).fetchone()
        if row is None:
            raise ValueError("この wiki に指定のジョブがありません。")
        result = json.loads(row["result"]) if row["result"] else {}
        if row["status"] != "completed" or not result.get("sha256"):
            raise ValueError("完了した取り込みのジョブを指定してください（失敗したジョブには、確かめる OCR の本文がありません）。")
        return result["sha256"]

    def list(self, wiki_root: str) -> list[dict]:
        wiki = str(Path(wiki_root).expanduser().resolve())
        with self.connect() as db:
            ids = [row[0] for row in db.execute("SELECT id FROM ingest_jobs WHERE wiki=? ORDER BY created_at DESC", (wiki,))]
        return [self.status(wiki, identity) for identity in ids]

    def legacy_data(self) -> list[str]:
        """0.3.0 が残したデータの場所を返す。新しい版は開かず、消してよい（ADR-0013）。"""
        names = ("jobs.sqlite", "jobs.sqlite-wal", "jobs.sqlite-shm", "wikis")
        return [str(self.data_dir / name) for name in names if (self.data_dir / name).exists()]

    def unfinished(self) -> bool:
        with self.connect() as db:
            # 失敗したジョブは明示的な再試行でしか動かないので、設定の変更を塞がない（ADR-0013）。
            ingest = db.execute("""SELECT 1 FROM ingest_jobs
                WHERE status IN ('queued','running','paused','ocr_queued','ocr_running','ocr_paused') LIMIT 1""").fetchone()
            search = db.execute("SELECT 1 FROM search_requests WHERE status IN ('queued','running') AND updated_at>? LIMIT 1", (time.time() - 5,)).fetchone()
            return bool(ingest or search)

    def recover(self):
        # ワーカーの排他ロックを取得した実行者だけが呼ぶ。
        with self.connect() as db:
            db.execute("""UPDATE ingest_jobs SET status='paused',phase='再開待ち',owner=NULL,updated_at=?
                WHERE status IN ('running','ocr_running')""", (time.time(),))
            db.execute("UPDATE search_requests SET status='queued' WHERE status='running'")

    def request_search(self, config: Config, wiki_root: str, query: str, limit: int) -> str:
        config.workspace(wiki_root)
        if not query.strip() or not 1 <= limit <= 50:
            raise ValueError("空でない質問と、1〜50 の limit を指定してください。")
        identity = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO search_requests(id,config,wiki,query,result_limit,updated_at) VALUES (?,?,?,?,?,?)",
                       (identity, json.dumps(config.snapshot(), ensure_ascii=False), wiki_root, query, limit, time.time()))
        return identity

    def search_status(self, identity: str) -> dict:
        with self.connect() as db:
            db.execute("UPDATE search_requests SET updated_at=? WHERE id=?", (time.time(), identity))
            row = db.execute("SELECT status,result,error FROM search_requests WHERE id=?", (identity,)).fetchone()
        if row is None:
            raise ValueError("検索要求が見つかりません。")
        return dict(row)

    def claim_search(self) -> dict | None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            # MCP が消失した検索要求を残し続けない。生存中の呼び出しは定期的に更新する。
            db.execute("DELETE FROM search_requests WHERE updated_at<?", (time.time() - 30,))
            row = db.execute("SELECT * FROM search_requests WHERE status='queued' AND updated_at>? LIMIT 1", (time.time() - 5,)).fetchone()
            if row is None:
                return None
            db.execute("UPDATE search_requests SET status='running' WHERE id=?", (row["id"],))
            return dict(row)

    def finish_search(self, identity: str, result=None, error=None):
        with self.connect() as db:
            db.execute("UPDATE search_requests SET status=?,result=?,error=? WHERE id=?",
                       ("failed" if error else "completed", json.dumps(result, ensure_ascii=False), error, identity))

    def drop_search(self, identity: str):
        with self.connect() as db:
            db.execute("DELETE FROM search_requests WHERE id=?", (identity,))

    def claim(self, owner: str) -> dict | None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            # 待ちに入った順に取る。rerun と再試行で待ちに戻ったジョブは、戻った時点で列の最後に並ぶ（同じ文書に確認が
            # 続いても、ほかの文書の作り直しと取り込みを追い越し続けない。ADR-0025）
            row = db.execute("""SELECT * FROM ingest_jobs WHERE status IN ('queued','paused','ocr_queued','ocr_paused')
                ORDER BY COALESCE(queued_at, created_at), created_at LIMIT 1""").fetchone()
            if row is None:
                return None
            db.execute("UPDATE ingest_jobs SET status=?,phase='開始',owner=?,attempts=attempts+1,error=NULL,updated_at=? WHERE id=?",
                       ("ocr_running" if row["ocr_mode"] is not None else "running", owner, time.time(), row["id"]))
            return dict(row)

    def progress(self, identity: str, owner: str, phase: str, completed: int, total: int):
        with self.connect() as db:
            changed = db.execute("""UPDATE ingest_jobs SET phase=?,completed=?,total=?,updated_at=?
                WHERE id=? AND owner=? AND status IN ('running','ocr_running')""",
                (phase, completed, total, time.time(), identity, owner)).rowcount
        if not changed:
            raise JobCancelled()

    def begin_publication(self, identity: str, owner: str):
        # 公開開始後はキャンセルを受理しない。台帳の切り替えとキャンセルの競合を防ぐ。
        with self.connect() as db:
            changed = db.execute("""UPDATE ingest_jobs SET phase='索引の公開',publication_started=1,updated_at=?
                WHERE id=? AND owner=? AND status IN ('running','ocr_running')""",
                                 (time.time(), identity, owner)).rowcount
        if not changed:
            raise JobCancelled()

    def finish(self, identity: str, owner: str, *, result=None, error=None):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if error is None and isinstance(result, dict):
                # 作り直しのジョブが受け持つ台帳の版を、実際に公開した版に合わせる。何もせずに終わった（deferred）なら
                # 手放す（NULL）。受け持ったまま完了すると、公開していない版を二度と登録しなくなる
                published = (result.get("review") or {}).get("published_version")
                # 自分が持つ処理中のジョブだけを変える（完了を書く前に取り消されたジョブの受け持つ版は変えない）
                db.execute("""UPDATE ingest_jobs SET review_version=? WHERE id=? AND owner=? AND status='running'
                    AND kind='review' AND rerun=0""",
                           (None if result.get("status") == "deferred" else published, identity, owner))
            # 作り直しの処理中に次の確認を受け付けていたら、終えずに待ちに戻す（ADR-0025 の「作り直しのジョブ」）
            # queued_at には今の時刻を別に渡す（SQLite の UPDATE の右辺は更新前の行で評価されるので、
            # queued_at=updated_at では古い updated_at が入り、待っているジョブより前に並んでしまう）
            now = time.time()
            if error is None and db.execute("UPDATE ingest_jobs SET status='queued',phase='確認の結果を当てる作り直しを再受付',"
                                            "rerun=0,publication_started=0,result=?,owner=NULL,updated_at=?,queued_at=? "
                                            "WHERE id=? AND owner=? AND status='running' "
                                            "AND kind='review' AND rerun=1",
                                            (json.dumps(result, ensure_ascii=False) if result is not None else None,
                                             now, now, identity, owner)).rowcount:
                return
            failed = error is not None  # 空の文字列も失敗として扱う（メッセージのない例外など）
            db.execute("""UPDATE ingest_jobs SET status=?,phase=?,result=?,error=?,owner=NULL,updated_at=?
                WHERE id=? AND owner=? AND status IN ('running','ocr_running')""",
                ("failed" if failed else "completed", "失敗" if failed else "完了",
                 json.dumps(result, ensure_ascii=False) if result is not None else None,
                 error, time.time(), identity, owner))

    def pause(self, owner: str):
        with self.connect() as db:
            db.execute("""UPDATE ingest_jobs SET status='paused',owner=NULL,updated_at=?
                WHERE owner=? AND status IN ('running','ocr_running')""", (time.time(), owner))

    def cancel(self, wiki_root: str, job_id: str) -> dict:
        current = self.status(wiki_root, job_id)
        with self.connect() as db:
            changed = db.execute("""UPDATE ingest_jobs SET status='cancelled',phase='キャンセル',updated_at=?
                WHERE id=? AND status IN ('queued','paused','running','ocr_queued','ocr_paused','ocr_running','failed')
                AND publication_started=0""",
                (time.time(), job_id)).rowcount
        return {**self.status(current["wiki"], job_id), "cancellation_accepted": bool(changed)}

    def retry(self, wiki_root: str, job_id: str) -> dict:
        current = self.status(wiki_root, job_id)
        if current.get("kind") == "review":
            # 作り直しのジョブは、wiki と PDF ごとに 1 つだけ持つ。待っているか処理中のものがあれば、それを返す。
            # 確かめることと待ちに戻すことを、1 つのトランザクションで行う（別の接続が、あいだに登録できないように）
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("""SELECT id FROM ingest_jobs WHERE kind='review' AND wiki=? AND doc_id=? AND id!=?
                    AND status IN ('queued','running','paused') LIMIT 1""", (current["wiki"], current["doc_id"], job_id)).fetchone()
                if row is None:
                    now = time.time()  # queued_at は今の時刻（finish の再受付と同じ理由）
                    db.execute("UPDATE ingest_jobs SET status='queued',phase='再試行待ち',owner=NULL,error=NULL,"
                               "publication_started=0,updated_at=?,queued_at=? WHERE id=? AND status IN ('failed','cancelled')",
                               (now, now, job_id))
            return self.status(current["wiki"], row[0] if row else job_id)
        with self.connect() as db:
            # 前の試行の「公開を始めた」印を戻す（新しい試行は、まだ公開を始めていないので取り消せる）
            now = time.time()  # queued_at は今の時刻（finish の再受付と同じ理由）
            db.execute("UPDATE ingest_jobs SET status='queued',phase='再試行待ち',owner=NULL,error=NULL,publication_started=0,"
                       "updated_at=?,queued_at=? WHERE id=? AND status IN ('failed','cancelled')", (now, now, job_id))
        return self.status(current["wiki"], job_id)
