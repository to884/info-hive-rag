"""PC ごとの設定と、原資料から独立した派生データの配置。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import sys
import time
import uuid
from pathlib import Path

# 文字の層の取り出しと判定は、wiki と同じ中身の rag_pdf_layer に置く（ADR-0025）。版の定数もそこを正にする。
# rag_pdf_layer は最上位で標準ライブラリだけを読み込むので、ここで読み込んでも pdfminer を必要としない。
import rag_pdf_layer


MODELS = {
    "cl-nagoya/ruri-v3-30m": 256,
    "cl-nagoya/ruri-v3-70m": 384,
    "cl-nagoya/ruri-v3-130m": 512,
    "cl-nagoya/ruri-v3-310m": 768,
}
DEFAULT_MODEL = "cl-nagoya/ruri-v3-130m"
OCR_MODES = frozenset({"auto", "always", "off"})
DEFAULT_REVISION = "e3114c6ee10dbab8b4b235fbc6dcf9dd4d5ac1a6"
OCR_REVISION = "e57f7c6bd9cfb3de5f12f008e71ad2122bd44bfd"
# ページの判定（文字化け、縦書き、スキャン）やテキストの取り出し方を変えたら上げる。抽出をやり直す（ADR-0014）。
# 値は rag_pdf_layer.EXTRACT_REVISION（wiki と同じ）。extract-v2 から、文字の層は pdfminer の本文になった（ADR-0025）。
EXTRACT_REVISION = rag_pdf_layer.EXTRACT_REVISION
# 0.4.0 の抽出は extract-v1 にあたる。0.4.0 が wiki ごとに置いた結果を移すのは、この版のときだけ。
LEGACY_EXTRACT_REVISION = "extract-v1"
# OCR の結果を別に保存する形の版（ADR-0025）。保存の形を変えたら上げる。
# v2 から、別の解像度の読みと、行の印（rag_ocr_flags）を一緒に保存する。
OCR_STORE_REVISION = "ocr-store-v2"
# OCR の確信度の数え方の版（ADR-0025）。rag_ocr.py の数え方を変えたら上げる。版が違う結果は「確信度が不明」になる。
# OCR の鍵には入れない（数え方を変えても OCR はやり直さない）。
OCR_CONFIDENCE_REVISION = "confidence-v1"
# 行の印の 1（確信度が低い）の閾値の既定値（ADR-0025 の「行の印」）。承認の条件 5 の選ぶ資料で選んだ値で、
# 確かめる資料で確かめるまでは、page_report に「未校正」と出す。
# 索引の方針の指紋には入れない（閾値を変えても、取り込み直しは要らない）。
DEFAULT_OCR_CONFIDENCE_THRESHOLD = 0.3
OCR_CONFIDENCE_THRESHOLD_CALIBRATED = False


def text_layer_identity() -> dict:
    """文字の層の識別（宣言した版）。保存の鍵と索引の指紋に入れる。

    実際に読み込んだ版との照合は、取り出すとき（rag_pdf_layer.extraction_identity）に行う。指紋は MCP の
    サーバーのプロセスでも計算するので、ここでは pdfminer を読み込まない。
    """
    return {"extract_revision": EXTRACT_REVISION, "order_revision": rag_pdf_layer.ORDER_REVISION,
            "pdfminer.six": rag_pdf_layer.PDFMINER_VERSION, "laparams": dict(rag_pdf_layer.LAPARAMS),
            "pypdfium2": rag_pdf_layer.PYPDFIUM2_VERSION}


def render_identity(dpi: int) -> dict:
    """OCR に渡す画像の描画の識別（pypdfium2 の宣言した版と dpi）。変われば OCR の結果を使い回さない。"""
    return {"pypdfium2": rag_pdf_layer.PYPDFIUM2_VERSION, "dpi": int(dpi)}


def short_hash(value: object, length: int = 12) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:length]
MODEL_REVISIONS = {
    "cl-nagoya/ruri-v3-30m": "24899e5de370b56d179604a007c0d727bf144504",
    "cl-nagoya/ruri-v3-70m": "07a8b0aba47d29d2ca21f89b915c1efe2c23d1cc",
    DEFAULT_MODEL: DEFAULT_REVISION,
}


def app_data() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "info-hive/rag"


def config_path() -> Path:
    return Path(os.environ.get("INFO_HIVE_RAG_CONFIG", app_data() / "config.json")).expanduser().resolve()


def _has_control(text: str) -> bool:
    """C0 と C1 の制御文字（改行、タブ、U+0085 など）を含むなら True を返す。frontmatter に書くと、
    wiki の手書きのパーサーと PyYAML で値が食い違う。"""
    import unicodedata
    return any(unicodedata.category(character) == "Cc" for character in text)


def _network_drive(path: Path) -> bool:
    """Windows で、パスのドライブ文字が、利用者が割り当てたネットワークドライブなら True を返す。"""
    if not path.drive or not path.drive.endswith(":"):
        return False
    import ctypes
    return ctypes.windll.kernel32.GetDriveTypeW(path.drive + "\\") == 4  # DRIVE_REMOTE


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Windows で短時間だけ共有違反になる場合に、保存途中のデータを公開せず再試行する。
    for attempt in range(8):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(.01 * 2 ** attempt, .2))


class Config:
    def __init__(self, values: dict | None = None):
        self.path = config_path()
        if values is None:
            values = json.loads(self.path.read_text(encoding="utf-8-sig")) if self.path.exists() else {}
        self.values = values
        self.data_dir = Path(values.get("data_dir", app_data() / "data")).expanduser().resolve()
        self.model = values.get("embedding_model", DEFAULT_MODEL)
        if self.model not in MODELS:
            raise ValueError("embedding_model は Ruri v3 の 30m、70m、130m、310m から選んでください。")
        self.revision = values.get("embedding_revision", MODEL_REVISIONS.get(self.model, "main"))
        self.model_cache_dir = Path(values.get("model_cache_dir", self.data_dir / "models")).expanduser().resolve()
        self.uv_cache_dir = Path(values.get("uv_cache_dir", self.data_dir / "uv-cache")).expanduser().resolve()
        self.dimension = MODELS[self.model]
        self.chunk_chars = int(values.get("chunk_chars", 800))
        self.overlap = int(values.get("chunk_overlap", 100))
        self.batch_size = int(values.get("batch_size", 16))
        self.threads = int(values.get("cpu_threads", max(1, min(os.cpu_count() or 1, 8))))
        self.ocr_mode = values.get("ocr_mode", "auto")
        self.ocr_dpi = int(values.get("ocr_dpi", 150))
        self.ocr_confidence_threshold = float(values.get("ocr_confidence_threshold", DEFAULT_OCR_CONFIDENCE_THRESHOLD))
        if not (math.isfinite(self.ocr_confidence_threshold) and 0 < self.ocr_confidence_threshold <= 1):
            raise ValueError("ocr_confidence_threshold は 0 より大きく 1 以下にしてください。")
        self.reranker = values.get("reranker", "off")
        self.rerank_limit = int(values.get("rerank_limit", 8))
        threshold = values.get("min_rerank_score")
        self.min_rerank_score = float(threshold) if threshold is not None else None
        self.search_nprobes = int(values.get("search_nprobes", 20))
        self.search_refine_factor = int(values.get("search_refine_factor", 4))
        self.ann_min_rows = int(values.get("ann_min_rows",256))
        self.ann_rebuild_growth = float(values.get("ann_rebuild_growth",4))
        self.index_cleanup_age_days = int(values.get("index_cleanup_age_days",7))
        if not 100 <= self.chunk_chars <= 1000 or not 0 <= self.overlap < self.chunk_chars // 2:
            raise ValueError("chunk_chars は 100〜1000、chunk_overlap はその半分未満にしてください。")
        if not 1 <= self.batch_size <= 128 or not 1 <= self.threads <= 256:
            raise ValueError("batch_size は 1〜128、cpu_threads は 1〜256 にしてください。")
        if self.ocr_mode not in OCR_MODES or not 72 <= self.ocr_dpi <= 300:
            raise ValueError("ocr_mode は auto / always / off、ocr_dpi は 72〜300 にしてください。")
        if self.reranker not in {"off", "xsmall-int8", "tiny-int8"} or not 1 <= self.rerank_limit <= 50:
            raise ValueError("reranker は off / xsmall-int8 / tiny-int8、rerank_limit は 1〜50 にしてください。")
        if self.min_rerank_score is not None and (not math.isfinite(self.min_rerank_score) or self.reranker == "off"):
            raise ValueError("min_rerank_score は有限の数値とし、リランカーを有効にしてください。")
        if not 1 <= self.search_nprobes <= 4096 or not 1 <= self.search_refine_factor <= 100:
            raise ValueError("search_nprobes は 1〜4096、search_refine_factor は 1〜100 にしてください。")
        if not 1<=self.ann_min_rows<=1000000 or not math.isfinite(self.ann_rebuild_growth) or not 2<=self.ann_rebuild_growth<=16 or not 1<=self.index_cleanup_age_days<=36500:
            raise ValueError('ann_min_rows は1〜1000000、ann_rebuild_growth は2〜16、index_cleanup_age_days は1〜36500にしてください。')

    def snapshot(self) -> dict:
        values = {key: value for key, value in self.values.items() if key != "reference_roots"}
        return {**values, "data_dir": str(self.data_dir),
                "embedding_model": self.model, "embedding_revision": self.revision,
                "model_cache_dir": str(self.model_cache_dir), "uv_cache_dir": str(self.uv_cache_dir)}

    @staticmethod
    def validate_pdf_ocr_mode(mode: str | None) -> None:
        if mode is not None and mode not in OCR_MODES and mode != "inherit":
            raise ValueError("PDF の ocr_mode は auto / always / off / inherit にしてください。")

    def with_ocr_mode(self, mode: str | None) -> Config:
        if mode is None or mode == self.ocr_mode:
            return self
        return Config({**self.snapshot(), "ocr_mode": mode})

    def source_page(self, wiki: Path, source_page: str) -> str:
        page = (wiki / source_page).resolve()
        if not page.is_relative_to(wiki / "sources") or page.suffix.lower() != ".md":
            raise ValueError("source_page は wiki 内の sources/<スラッグ>.md にしてください。")
        return page.relative_to(wiki).as_posix()

    def _base_policy(self) -> list:
        return ["rag-v2", self.model, self.revision, self.dimension, self.chunk_chars,
                self.overlap, self.ocr_mode, self.ocr_dpi, OCR_REVISION, "sudachi-C-normalized", "ruri-prefix-v1", "native-context-token-budget-v1"]

    @property
    def legacy_fingerprint(self) -> str:
        """rag 0.4.0〜0.5.3（抽出の版 extract-v1）の式で計算した、この設定の指紋。

        0.4.0 が wiki ごとに置いた抽出の結果の場所（sha256(doc_id + 指紋)）を探して後始末するために使う。
        今の指紋（fingerprint）とは、抽出の版と文字の層の識別を入れない点が違う。
        """
        return hashlib.sha256(json.dumps(self._base_policy()).encode("utf-8")).hexdigest()

    @property
    def fingerprint(self) -> str:
        policy = self._base_policy()
        # 抽出の版を上げたら、索引の方針も変わる（取り込み直しで抽出と埋め込みをやり直す）。extract-v1 のあいだは、
        # 0.4.0 の索引をそのまま使えるよう、0.4.0 と同じ値にする（ADR-0014）。
        if EXTRACT_REVISION != LEGACY_EXTRACT_REVISION:
            policy.append(EXTRACT_REVISION)
            # extract-v2 からは、文字の層の識別（pdfminer の版、LAParams、並びの決め方、pypdfium2 の版）も入れる（ADR-0025）。
            policy.append(text_layer_identity())
        return hashlib.sha256(json.dumps(policy, sort_keys=True).encode("utf-8")).hexdigest()

    @property
    def extraction_key(self) -> str:
        """抽出の結果（ページごとの最終の本文）の鍵。埋め込みのモデル、分割、題名は入れない（ADR-0014）。

        OCR の設定と、文字の層の識別の短い印を入れる。OCR の結果そのものは ocr_dir に別に保存し、
        文字の層の取り出し方だけを変えたときは使い回す（ADR-0025）。
        """
        key = f"{self.ocr_mode}-{self.ocr_dpi}-{OCR_REVISION[:12]}-{EXTRACT_REVISION}"
        if EXTRACT_REVISION != LEGACY_EXTRACT_REVISION:
            key += "-" + short_hash(text_layer_identity(), 8)
        return key

    @property
    def ocr_key(self) -> str:
        """OCR の結果の鍵。描画の識別（pypdfium2 の版と dpi、読み直しの dpi）と OCR の版と印の版で決まる。
        ocr_mode と文字の層は入れない。"""
        from rag_ocr_flags import OCR_FLAG_REVISION, alt_dpi

        render = {"render": render_identity(self.ocr_dpi), "alt_render": render_identity(alt_dpi(self.ocr_dpi)),
                  "flags": OCR_FLAG_REVISION}
        return f"{OCR_STORE_REVISION}-{OCR_REVISION[:12]}-{short_hash(render, 12)}"

    def ocr_dir(self, doc_id: str) -> Path:
        """OCR の結果の置き場所。抽出の結果と同じく文書ごとに置き、同じロックと後始末に乗せる。"""
        return self.extraction_root / doc_id / "ocr" / self.ocr_key

    @property
    def extraction_root(self) -> Path:
        """同じ data_dir を使う wiki のあいだで共有する、抽出の結果の置き場所。"""
        return self.data_dir / "extracted"

    def extraction_dir(self, doc_id: str) -> Path:
        return self.extraction_root / doc_id / self.extraction_key

    @property
    def adopts_legacy_extraction(self) -> bool:
        """0.4.0 が wiki ごとに置いた抽出の結果（extract-v1）を、今の抽出の版の結果として使えるなら True。"""
        return EXTRACT_REVISION == LEGACY_EXTRACT_REVISION

    def generation(self, doc_id: str, review_version: int = 0, ocr_mode: str | None = None) -> str:
        """索引の行と埋め込みの途中経過の鍵。指紋（抽出の版を含む）が変われば変わるので、前の方針の途中経過を使い回さない。

        確認の結果を当てた版（review_version）も入れる（ADR-0025）。確認の版ごとに別の行と途中経過になり、前の版の
        途中経過を使い回さない。版が 0（確認の結果がない）のときは、今までと同じ値にする。
        """
        identity = doc_id + self.fingerprint
        if ocr_mode is not None and ocr_mode != self.ocr_mode:
            identity += f":ocr-{ocr_mode}"
        if review_version:
            identity += f":review-{int(review_version)}"
        return hashlib.sha256(identity.encode("ascii")).hexdigest()

    @staticmethod
    def pdf_source(source: str) -> str:
        """ジョブに記録する、利用者が渡したままの絶対パス。ネットワークドライブの PDF は解決すると UNC に
        なるので、解決したパスではなくこちらを記録し、ワーカーで同じように確かめ直す。"""
        return str(Path(str(source).strip()).expanduser())

    def workspace(self, wiki_root: str) -> Path:
        wiki = Path(wiki_root).expanduser().resolve()
        if not (wiki / "SCHEMA.md").is_file():
            raise ValueError("wiki_root に SCHEMA.md がありません。先に wiki を初期化してください。")
        identity = hashlib.sha256(os.path.normcase(str(wiki)).encode("utf-8")).hexdigest()[:24]
        return self.data_dir / "wikis-v2" / identity

    def pdf_path(self, source: str) -> Path:
        """登録する PDF の絶対パスを確かめ、解決したパスを返す。中身は読まない（ADR-0013）。"""
        text = str(source).strip()
        if not text:
            raise ValueError("PDF の絶対パスを指定してください。")
        if _has_control(text):
            raise ValueError("改行などの制御文字を含むパスは指定できません。")
        # UNC とデバイスのパスは、解決する前に拒む。知らないサーバーに接続させないため。
        # Windows では /\server/... のように区切りを混ぜても UNC になるので、組み立てたパスのドライブでも見る。
        unc = ValueError("UNC パスとデバイスのパスは指定できません。ネットワークの PDF は、ドライブ文字を割り当ててから指定してください。")
        if text.startswith("\\\\") or (sys.platform == "win32" and text[:2] in ("//", "/\\", "\\/")):
            raise unc
        path = Path(text).expanduser()
        if path.drive.startswith(("\\\\", "//")) or str(path).startswith("\\\\"):
            raise unc
        if not path.is_absolute():
            raise ValueError("PDF は絶対パスで指定してください。")
        try:
            resolved = path.resolve(strict=True)
            info = os.lstat(resolved)
        except OSError:
            raise ValueError("PDF が見つかりません。絶対パスを確かめてください。") from None
        if _has_control(str(resolved)):
            raise ValueError("解決したパスが、改行などの制御文字を含みます。")
        if not stat.S_ISREG(info.st_mode) or resolved.suffix.lower() != ".pdf":
            raise ValueError("読み取れる PDF ファイル（拡張子 .pdf）を指定してください。")
        if sys.platform == "win32" and str(resolved).startswith("\\\\") and not _network_drive(path):
            # ローカルのフォルダーに置かれたリンクが、ネットワーク上のファイルを指している。
            raise ValueError("ローカルのフォルダーから、ネットワーク上のファイルへのリンクはたどりません。")
        for folder in (self.data_dir, self.model_cache_dir, self.uv_cache_dir):
            if resolved == folder or resolved.is_relative_to(folder):
                raise ValueError("rag の派生データやキャッシュの中の PDF は登録できません。")
        return resolved


def configure_plan(current: Config, data_dir: str = "", embedding_model: str = "", retrieval: dict | None = None,
                   ocr_mode: str | None = None, ocr_dpi: int | None = None) -> tuple[Config, dict]:
    """明示した設定だけを変更し、保存前に検証と影響計算を行う。"""
    model = embedding_model or current.model
    values = {key: value for key, value in current.values.items() if key != "reference_roots"}
    values["embedding_model"] = model
    if model != current.model:
        values.pop("embedding_revision", None)
    if data_dir:
        values["data_dir"] = data_dir
    if retrieval is not None:
        allowed = {"reranker", "rerank_limit", "min_rerank_score", "search_nprobes", "search_refine_factor"}
        if set(retrieval) - allowed:
            raise ValueError("retrieval に未対応の設定名があります。")
        values.update(retrieval)
    if ocr_mode is not None:
        values["ocr_mode"] = ocr_mode
    if ocr_dpi is not None:
        values["ocr_dpi"] = ocr_dpi
    checked = Config(values)
    moved = checked.data_dir != current.data_dir
    before_index, after_index = current.fingerprint, checked.fingerprint
    before_extraction, after_extraction = current.extraction_key, checked.extraction_key
    plan = {"config": str(checked.path), "before": current.values, "after": values,
            "before_effective": current.snapshot(), "after_effective": checked.snapshot(),
            "indexes": [before_index, after_index], "extractions": [before_extraction, after_extraction]}
    return checked, {
        "config": str(checked.path), "data_dir": str(checked.data_dir), "embedding_model": checked.model,
        "ocr_mode": checked.ocr_mode, "ocr_dpi": checked.ocr_dpi,
        "reingest_required": moved or before_index != after_index,
        "extraction_changed": moved or before_extraction != after_extraction,
        "plan_sha256": short_hash(plan, 64),
    }
