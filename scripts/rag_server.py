# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "mcp>=1.28,<2", "lancedb>=0.25,<0.30", "pypdfium2==5.15.2", "pdfminer.six==20260107",
#   "sentence-transformers>=5,<6", "sudachipy>=0.6,<0.8", "sudachidict-core",
#   "pyyaml>=6,<7", "filelock>=3,<5", "psutil>=7,<8", "torch==2.8.0", "numpy>=2,<3", "pillow>=11,<14", "onnxruntime>=1.31,<2",
# ]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""wiki の PDF インジェストと検索に使う、ローカル stdio MCP サーバー。"""

from __future__ import annotations

import asyncio
import hmac
import json
import secrets
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from filelock import FileLock
from mcp.server.fastmcp import FastMCP

from rag_config import Config, config_path, configure_plan, write_json
from rag_index import Engine
from rag_jobs import Jobs
from rag_worker import WorkerHost

for stream in (sys.stdin, sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

_engine = None
_config = None
_jobs = None
_host = None
_lock = threading.RLock()
_citation_key = secrets.token_bytes(32)


def configuration() -> Config:
    global _config
    if _config is None:
        _config = Config()
    return _config


def jobs() -> Jobs:
    global _jobs
    if _jobs is None:
        _jobs = Jobs(configuration().data_dir)
    return _jobs


@asynccontextmanager
async def lifespan(_server):
    global _host
    _host = WorkerHost(jobs())
    _host.start()
    try:
        yield {}
    finally:
        if _host:
            _host.close()


server = FastMCP("info-hive-rag", lifespan=lifespan)


def engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine(configuration())
    return _engine


def current_configuration() -> Config:
    current = configuration()
    saved = Config()
    if (saved.path, saved.values) != (current.path, current.values):
        raise ValueError("別のセッションで設定が変わりました。rag の接続を開き直してください。")
    return current


@server.tool()
def preview_configure(data_dir: str = "", embedding_model: str = "", retrieval: dict | None = None,
                      ocr_mode: str | None = None, ocr_dpi: int | None = None) -> dict:
    """候補の設定と PDF の再取り込みへの影響を返す。指定しない項目は現在の値を使う。
    ocr_mode は auto / always / off、ocr_dpi は 72〜300。reingest_required が true なら再取り込みが必要で、
    extraction_changed が true なら全体の抽出条件も変わる。保存する場合は plan_sha256 を apply_configure に渡す。"""
    with _lock:
        _, result = configure_plan(current_configuration(), data_dir, embedding_model, retrieval, ocr_mode, ocr_dpi)
        return result


@server.tool()
def configure(data_dir: str = "", embedding_model: str = "", retrieval: dict | None = None,
              ocr_mode: str | None = None, ocr_dpi: int | None = None, expect_sha256: str | None = None) -> dict:
    """派生データの保存先、モデル、検索、OCR の設定を保存する互換ツール。
    ocr_mode は auto / always / off、ocr_dpi は 72〜300。reingest_required は再取り込みの要否、
    extraction_changed は 全体の抽出条件が変わったかどうか。確認済みの設定案には apply_configure を使う。"""
    global _engine, _jobs, _host, _config
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, FileLock(str(path) + ".lock", timeout=30):
        checked, result = configure_plan(current_configuration(), data_dir, embedding_model, retrieval, ocr_mode, ocr_dpi)
        if expect_sha256 is not None and expect_sha256 != result["plan_sha256"]:
            raise ValueError("確認した設定案の指紋が一致しません。preview_configure からやり直してください。")
        current_jobs = jobs()
        if current_jobs.unfinished():
            raise ValueError("未完了ジョブがあります。完了させるかキャンセルしてから設定を変更してください。")
        next_jobs = current_jobs if checked.data_dir == current_jobs.data_dir else Jobs(checked.data_dir)
        next_host = WorkerHost(next_jobs)
        write_json(checked.path, checked.values)
        if _host:
            _host.close()
        _config, _engine, _jobs, _host = checked, None, next_jobs, next_host
        _host.start()
        return result


@server.tool()
def apply_configure(expect_sha256: str, data_dir: str = "", embedding_model: str = "",
                    retrieval: dict | None = None, ocr_mode: str | None = None, ocr_dpi: int | None = None) -> dict:
    """preview_configure に渡した設定と返された plan_sha256 を照合し、一致した設定案を保存する。"""
    if not expect_sha256:
        raise ValueError("preview_configure が返した plan_sha256 を指定してください。")
    return configure(data_dir, embedding_model, retrieval, ocr_mode, ocr_dpi, expect_sha256)


@server.tool()
def register_pdf(wiki_root: str, source: str, source_page: str, title: str = "", ocr_mode: str | None = None) -> dict:
    """wiki の PDF 取り込みを受け付け、永続ジョブを返す。source は利用者が指定した PDF の絶対パス。
    ocr_mode はこの wiki の同じ内容の PDF にだけ適用する（auto / always / off）。inherit で全体設定に戻す。
    省略時はその PDF の指定を引き継ぐ。queued は索引化完了ではない。原本はコピーしない。"""
    with _lock:
        return jobs().register(configuration(), wiki_root, source, source_page, title, ocr_mode)


@server.tool()
def ingest_pdf(wiki_root: str, source: str, source_page: str, title: str = "", ocr_mode: str | None = None) -> dict:
    """register_pdf の互換名。ジョブを受け付けて返し、完了は job_status で確認する。"""
    return register_pdf(wiki_root, source, source_page, title, ocr_mode)


@server.tool()
async def job_status(wiki_root: str, job_id: str, wait_seconds: int = 0, page_report_from: int = 0) -> dict:
    """進捗と完了時の抽出 Markdown を返す。wait_seconds=1〜30 で完了を短時間待てる。
    同じ内容の PDF の OCR 方針が後から変わった場合、完了した以前のジョブも公開中の本文とページの情報を返す。
    result.page_report は、判定ごとのページ、確かめるべきページ、OCR したページ、OCR の結果が空のページを、
    続いた番号の範囲で返す（失敗したジョブでも、それまでのページの分を返す）。範囲の数が 200 を超える一覧は
    next に位置が入るので、page_report_from にその位置を渡して続きを取る。
    confidence.document_min は、完了時の OCR 信頼度の最小値（小数 2 桁の文字列）。OCR を使わないか、不明なら null。"""
    if not 0 <= wait_seconds <= 30:
        raise ValueError("wait_seconds は 0〜30 にしてください。")
    if page_report_from < 0:
        raise ValueError("page_report_from は 0 以上にしてください。")
    deadline = time.monotonic() + wait_seconds
    while True:
        result = jobs().status(wiki_root, job_id, page_report_from, configuration().ocr_confidence_threshold)
        if result["status"] in {"completed", "failed", "cancelled"} or time.monotonic() >= deadline:
            return result
        await asyncio.sleep(.1)


@server.tool()
def ocr_page_detail(wiki_root: str, job_id: str, page: int) -> dict:
    """完了した取り込みのジョブの、OCR したページの詳しいことを返す（ADR-0025）。OCR の本文、その SHA-256、
    印の付いた行（flagged_lines。行の番号、本文、印の理由 reasons（low: 確信度が閾値より低い、blur: ぼかした読みと違う、
    alt: 別の解像度の読みと違い確信度が 0.9 未満、rapid: 別の認識器の読みが英数字か記号を足すか置き換えた）、
    ぼかした読み blur_text、別の解像度の読み alt_text、別の認識器の読み rapid_text、確信度、ページの中の位置）、
    今の確認の結果と履歴、台帳の確認の版、公開した確認の版。
    OCR の本文は共有の抽出の結果から返すので、直したり却下したりしたあとでも、元の OCR の本文が分かる。"""
    from rag_review import page_detail
    doc_id = jobs().completed_document(wiki_root, job_id)
    return page_detail(configuration(), wiki_root, doc_id, page)


@server.tool()
def decide_ocr_pages(wiki_root: str, job_id: str, base_version: int, decisions: list[dict]) -> dict:
    """OCR の印の付いた行があるページの確認の結果を受け付ける（ADR-0025）。decisions はページごとに
    {"page", "action": accept / fix / reject, "text"（fix のとき、直した本文）, "decided_by": user / agent_draft_approved,
    "ocr_sha256"（ocr_page_detail で確かめた OCR の本文の SHA-256）}。base_version は、もとにした台帳の確認の版
    （ocr_page_detail の ledger_version）。台帳の版か SHA-256 が今と違えば受け付けない。受け付けたら台帳の版を上げ、
    その wiki の本文と索引を作り直すジョブを登録して返す。反映は rebuild_job を job_status で確かめる。"""
    from rag_review import decide
    with _lock:
        doc_id = jobs().completed_document(wiki_root, job_id)
        version = decide(configuration(), wiki_root, doc_id, base_version, decisions)
        # この版を受け持つ作り直しのジョブを登録する。台帳に書いたあと、ここまでに止まっても、ワーカーが状態から登録し直す。
        # ワーカーが先に登録していれば（取り消されていても）、そのジョブを返す
        rebuild = jobs().register_rebuild(configuration(), wiki_root, doc_id, version) \
            or jobs().rebuild_for(wiki_root, doc_id, version)
    return {"ledger_version": version, "rebuild_job": rebuild}


@server.tool()
def cancel_job(wiki_root: str, job_id: str) -> dict:
    """明示キャンセルし、次回接続時の自動再開から外す。公開開始後はキャンセルを受理しない。"""
    return jobs().cancel(wiki_root, job_id)


@server.tool()
def retry_job(wiki_root: str, job_id: str) -> dict:
    """失敗またはキャンセルしたジョブを明示的に再試行し、チェックポイントを再利用する。"""
    return jobs().retry(wiki_root, job_id)


@server.tool()
async def search(wiki_root: str, query: str, limit: int = 10) -> dict:
    """取り込み済み PDF を BM25 とベクトルで検索し、RRF 順位、本文、ページ、出典を返す。原本を読み直さない。"""
    wiki_root = str(Path(wiki_root).expanduser().resolve())
    identity = jobs().request_search(configuration(), wiki_root, query, limit)
    try:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            result = jobs().search_status(identity)
            if result["status"] == "completed":
                response = json.loads(result["result"])
                for chunk in response["results"]:
                    chunk["citation_proof"] = citation_proof(wiki_root, chunk)
                return response
            if result["status"] == "failed":
                raise ValueError(result["error"])
            await asyncio.sleep(.02)
        raise TimeoutError("検索の待機が時間切れになりました。索引化中の場合は完了後に再検索してください。")
    finally:
        jobs().drop_search(identity)


def citation_proof(wiki_root: str, result: dict) -> str:
    fields = ("chunk_id", "title", "page", "raw", "source_pages")
    data = json.dumps([wiki_root, *(result[field] for field in fields)], separators=(",", ":")).encode("utf-8")
    return hmac.digest(_citation_key, data, "sha256").hex()


@server.tool()
def format_search_citations(wiki_root: str, results: list[dict], chunk_ids: list[str]) -> dict:
    """search が返した結果から、回答で使う chunk_id の PDF ページと出典を整形する。

    results には search の results（複数回ならつないだもの）を渡す。
    各要素の chunk_id、title、page、raw、source_pages、citation_proof をそのまま渡す。
    同じ MCP 接続の search が返した出典だけを受け付ける。
    """
    wiki_root = str(Path(wiki_root).expanduser().resolve())
    selected = dict.fromkeys(chunk_ids)
    for result in results:
        identity = result.get("chunk_id")
        if not isinstance(identity, str) or identity not in selected:
            continue
        page, raw, sources = result.get("page"), result.get("raw"), result.get("source_pages")
        title = result.get("title")
        if (type(page) is not int or page < 1 or not isinstance(title, str) or
                (raw is not None and not isinstance(raw, str)) or "raw" not in result or
                not isinstance(sources, list) or any(not isinstance(path, str) for path in sources)):
            raise ValueError(f"検索結果の出典欄を確認できません: {identity}")
        proof = result.get("citation_proof")
        if (not isinstance(proof, str) or not proof.isascii() or
                not hmac.compare_digest(citation_proof(wiki_root, result), proof)):
            raise ValueError(f"この wiki の検索応答で出典を確認できません: {identity}")
        citation = f"{title}、PDF {page} ページ"
        if raw:
            citation += f"（原本 {raw}）"
        if sources:
            sources = sorted(set(sources))
            citation += "。wiki の出典 " + "、".join(sources)
        entry = {"chunk_id": identity, "page": page, "title": title, "raw": raw,
                 "source_pages": sources, "citation": citation}
        if selected[identity] is not None and selected[identity] != entry:
            raise ValueError(f"同じ検索結果の出典が一致しません: {identity}")
        selected[identity] = entry
    missing = [identity for identity, entry in selected.items() if entry is None]
    if missing:
        raise ValueError("検索結果にないチャンク: " + "、".join(missing))
    return {"citations": list(selected.values())}


def status_report(result: dict) -> str:
    lines = [f"索引は PDF {result['documents']} 件、チャンク {result['chunks']} 件です。"]
    jobs = result["jobs"]
    completed_jobs = sum(job["status"] == "completed" for job in jobs)
    if completed_jobs:
        lines.append(f"完了したジョブは {completed_jobs} 件です。")
    states = {"queued": "受付済み", "running": "処理中", "paused": "再開待ち",
              "failed": "失敗", "cancelled": "キャンセル済み"}
    for job in jobs:
        if job["status"] == "completed":
            continue
        state = states.get(job["status"], job["status"])
        phase = job.get("phase")
        progress = f"、{job['completed']}/{job['total']}" if job.get("total") else ""
        error = f"。理由は {job['error']}" if job.get("error") else ""
        lines.append(f"- {job['job_id']}  {state}" + (f"、{phase}" if phase and phase != state else "") + progress + error)
    if any(job["status"] in {"queued", "running", "paused"} for job in jobs):
        lines.append("受付済み・処理中・再開待ちのジョブは、接続が切れた場合も次の rag 接続で再開します。")
    if result.get("legacy_data"):
        legacy = result["legacy_data"]
        lines.append("rag 0.3.0 のデータが次の場所に残っています。")
        lines.extend(f"- {path}" for path in legacy["paths"])
        lines.append("旧版で取り込んだ PDF は /wiki:ingest で取り込み直せます。")
    if result["reingest_required"]:
        lines.append("次の PDF は /wiki:ingest で取り込み直す必要があります。")
        for row in result["reingest"]:
            paths = "、".join(row["paths"])
            pages = "、".join(row["source_pages"])
            lines.append(f"- {row['title']}  {paths}" + (f"。wiki の出典 {pages}" if pages else ""))
        lines.append("抽出設定が以前と同じで保存済みの抽出を使える場合は、OCR の結果を再利用します。")
    if result.get("search_blocked"):
        lines.append("設定に合う PDF を取り込み直すまで、この wiki の PDF を検索できません。")
    elif result["reingest_required"]:
        lines.append("取り込み直しが必要な PDF は、完了したものから検索できます。")
    return "\n".join(lines)


@server.tool()
def status(wiki_root: str) -> dict:
    """取り込み済みの件数と、中断・失敗した処理を確認する。settings に全体の OCR 設定（ocr_mode、ocr_dpi）を返す。"""
    result = engine().status(wiki_root)
    current = configuration()
    result["settings"] = {"ocr_mode": current.ocr_mode, "ocr_dpi": current.ocr_dpi,
                          "ocr_confidence_threshold": current.ocr_confidence_threshold}
    result["index_jobs"] = result.pop("jobs")
    result["jobs"] = jobs().list(wiki_root)
    legacy = jobs().legacy_data()
    if legacy:
        result["legacy_data"] = {"paths": legacy,
                                 "message": "rag 0.3.0 のデータが残っています。新しい版は読まないので、消してかまいません。"}
    result["report"] = status_report(result)
    return result


if __name__ == "__main__":
    server.run(transport="stdio")
