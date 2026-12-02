"""MCP の接続中だけ動くワーカーと、その子プロセスの管理。"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import psutil
from filelock import FileLock, Timeout

from rag_config import Config
from rag_jobs import JobCancelled, Jobs


def stop_tree(pid: int):
    """自分が起動したプロセスと、その子孫だけを停止する。"""
    try:
        process = psutil.Process(pid)
        descendants = process.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    for child in reversed(descendants):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    try:
        process.kill()
    except psutil.NoSuchProcess:
        pass
    psutil.wait_procs(descendants + [process], timeout=5)


class WorkerHost:
    def __init__(self, jobs: Jobs):
        self.jobs = jobs
        self.stopped = threading.Event()
        self.process = None
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._supervise, name="rag-worker-host", daemon=True)
        self.thread.start()

    def _supervise(self):
        log_path = self.jobs.data_dir / "worker.log"
        while not self.stopped.is_set():
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
            try:
                with log_path.open("a", encoding="utf-8") as log:
                    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--data-dir", str(self.jobs.data_dir)],
                                             stdin=subprocess.PIPE, stdout=log, stderr=log, env=env, creationflags=flags)
                    self.process = child
                    while not self.stopped.wait(.1) and child.poll() is None:
                        pass
                    if self.stopped.is_set():
                        child.stdin.close()
                        try:
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            stop_tree(child.pid)
                            child.wait(timeout=5)
                    else:
                        child.stdin.close()
                        if child.returncode not in (None,0):
                            log.write(f"ワーカーが終了しました（終了コード {child.returncode}）。未完了の処理は再開します。\n")
                            log.flush()
            except Exception as error:
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"ワーカーを起動できませんでした: {error}\n")
            if not self.stopped.is_set():
                self.stopped.wait(1)

    def close(self):
        self.stopped.set()
        if self.thread:
            self.thread.join(timeout=12)


def run(data_dir: str):
    jobs = Jobs(Path(data_dir))
    owner = uuid.uuid4().hex
    # 同じ保存先では、複数の MCP 接続があってもモデルを持つワーカーを一つにする。
    try:
        lock = FileLock(str(jobs.data_dir / "worker.lock"), timeout=0)
        lock.acquire()
    except Timeout:
        return

    if os.name == "nt":
        import ctypes
        import msvcrt
        from ctypes import wintypes
        input_handle = wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdin.fileno()))
        peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
        peek.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        peek.restype = wintypes.BOOL

    def parent_closed():
        # 親が強制終了してもパイプの EOF を受け取れる。OCR の uv とその子孫も停止する。
        if os.name == "nt":
            # ブロックする CRT の stdin 読み取りと、NumPy 等の DLL 初期化を競合させない。
            while peek(input_handle, None, 0, None, None, None):
                time.sleep(.1)
        else:
            sys.stdin.buffer.read()
        try:
            jobs.pause(owner)
        finally:
            for child in reversed(psutil.Process().children(recursive=True)):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            os._exit(0)

    threading.Thread(target=parent_closed, name="rag-parent-watch", daemon=True).start()
    try:
        jobs.recover()
        try:
            reconcile_rebuilds(jobs)
        except Exception:
            pass  # 登録し直しに失敗しても、ワーカーは動かす（次の待ちのあいだにもう一度試す）
        reconciled = time.monotonic()
        engine, engine_key = None, None
        def get_engine(values):
            nonlocal engine, engine_key
            from rag_index import Engine
            config = Config(json.loads(values))
            key = json.dumps(config.snapshot(), sort_keys=True)
            if key != engine_key:
                engine, engine_key = Engine(config), key
            return engine
        streak = 0
        while True:
            if time.monotonic() - reconciled > 60:
                # 検索が続いていても、1 分おきに、台帳と公開した版の差から作り直しのジョブを登録し直す
                try:
                    reconcile_rebuilds(jobs)
                except Exception:
                    pass
                reconciled = time.monotonic()
            kind, item, streak = next_work(jobs, owner, streak)
            if kind == "search":
                try:
                    result = get_engine(item["config"]).search(item["wiki"], item["query"], item["result_limit"])
                    jobs.finish_search(item["id"], result=result)
                except Exception as error:
                    jobs.finish_search(item["id"], error=str(error))
            elif kind == "job":
                process_job(jobs, owner, item, get_engine(engine_config(jobs, item)))
            else:
                time.sleep(.02)
    finally:
        jobs.pause(owner)
        lock.release()


# 検索を続けて処理するのは、この件数まで。そのあとは、待っているジョブを 1 つ処理する
SEARCH_STREAK_LIMIT = 10


def next_work(jobs: Jobs, owner: str, streak: int) -> tuple[str | None, dict | None, int]:
    """次に処理するもの（"search"、"job"、None）と、それと、続けて処理した検索の数を返す。

    検索を優先するが、SEARCH_STREAK_LIMIT 件続けたら、待っているジョブを先に取る。複数の接続から検索が途切れなく
    来ても、取り込みと、確認を当てる作り直しに順番が回る（受け付けた確認を、いつか索引に反映するため。ADR-0025）。
    """
    if streak < SEARCH_STREAK_LIMIT:
        request = jobs.claim_search()
        if request:
            return "search", request, streak + 1
    job = jobs.claim(owner)
    if job is not None:
        return "job", job, 0
    request = jobs.claim_search()
    if request:
        return "search", request, 1
    return None, None, 0


def engine_config(jobs: Jobs, job: dict) -> str:
    """ジョブを動かす設定。取り込みは登録したときの設定、確認を当てる作り直しは今の設定（ADR-0025）。

    作り直しを登録したときの設定で動かすと、そのあとで設定を変えて取り込み直した索引に当てられず、何もせずに終わる。
    """
    if job.get("kind") != "review":
        return job["config"]
    current = Config()
    if Path(current.data_dir) != jobs.data_dir:
        current = Config({**current.values, "data_dir": str(jobs.data_dir)})
    return json.dumps(current.snapshot(), ensure_ascii=False)


def reconcile_rebuilds(jobs: Jobs) -> list[dict]:
        """台帳の版が公開した確認の版より新しい文書に、作り直しのジョブを登録し直す（ADR-0025）。

        確認を台帳に書いたあと、作り直しのジョブを登録する前に止まっても、次にワーカーが起動したときに反映する。
        """
        from rag_review import pending_rebuilds
        found = []
        config = Config()
        if Path(config.data_dir) != jobs.data_dir:
            config = Config({**config.values, "data_dir": str(jobs.data_dir)})
        for wiki, doc_id, version in pending_rebuilds(jobs.data_dir, config.fingerprint):
            try:
                # 走査で読んだ版を受け持たせる。その版を受け持ったジョブが（取り消し、失敗を含めて）あれば登録しない
                registered = jobs.register_rebuild(config, wiki, doc_id, version)
            except ValueError:
                continue  # wiki を消したなど
            if registered:
                found.append(registered)
        return found


def process_job(jobs: Jobs, owner: str, job: dict, engine) -> None:
    """取り出したジョブを 1 件処理し、結果か失敗を台帳に書く。"""
    progress = lambda phase, completed, total: jobs.progress(job["id"], owner, phase, completed, total)  # noqa: E731
    publish = lambda: jobs.begin_publication(job["id"], owner)  # noqa: E731
    try:
        if job.get("kind") == "review":
            # 確認の結果を当てる作り直し（ADR-0025）。PDF は索引の台帳に記録した場所から読む
            result = engine.rebuild_reviewed(job["wiki"], job["doc_id"], progress=progress, before_publish=publish)
            jobs.finish(job["id"], owner, result=result)
            return
        source = Path(job["source"])
        stat = source.stat()
        if (stat.st_size, stat.st_mtime_ns) != (job["size"], job["mtime_ns"]):
            raise ValueError("登録後に PDF が変わりました。新しいジョブで取り込んでください。")
        result = engine.ingest_pdf(job["wiki"], job["source"], job["source_page"], job["title"],
            progress=progress, before_publish=publish,
            expected=(job["dev"], job["ino"], job["size"], job["mtime_ns"]), ocr_mode=job.get("ocr_mode"))
        jobs.finish(job["id"], owner, result=result)
    except JobCancelled:
        pass
    except Exception as error:
        # 失敗したときも、それまでに処理したページの情報を残す（ADR-0025）
        report = getattr(error, "page_report", None)
        # メッセージのない例外（RuntimeError() など）でも、空でない理由を残す
        message = str(error) or type(error).__name__
        jobs.finish(job["id"], owner, error=message, result={"page_report": report} if report else None)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="接続中の RAG ジョブを処理する。")
    parser.add_argument("--data-dir", required=True)
    run(parser.parse_args().data_dir)
