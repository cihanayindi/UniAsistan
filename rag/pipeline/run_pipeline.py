"""
run_pipeline.py  —  Tam pipeline orchestrator

Kullanım:
    python run_pipeline.py              # tüm adımlar
    python run_pipeline.py --from chunk # chunk ve embed (extract atla)
    python run_pipeline.py --from embed # sadece embed

Yaptığı işlemler:
  0. Mevcut output/ klasörünü output_DD-MM-YYYY_HH-MM/ olarak yedekler
  1. extract  — PDF/DOCX + JSON → university_raw.jsonl
  2. chunk    — raw JSONL → university_chunks.jsonl
  3. embed    — chunks → FAISS index

Loglama:
  - Konsola (INFO+)
  - rag/output/logs/pipeline_DD-MM-YYYY_HH-MM.log dosyasına (DEBUG+)
"""

import argparse
import logging
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

# Pipeline adımlarının bulunduğu dizin
_PIPELINE_DIR = Path(__file__).resolve().parent
_RAG_ROOT     = _PIPELINE_DIR.parent
_OUTPUT_DIR   = _RAG_ROOT / "output"
_LOGS_DIR     = _OUTPUT_DIR / "logs"

sys.path.insert(0, str(_PIPELINE_DIR))


# ── Loglama kurulumu ──────────────────────────────────────────────────────────

def _setup_logging(timestamp: str) -> logging.Logger:
    _LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = _LOGS_DIR / f"pipeline_{timestamp}.log"

    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.DEBUG)

    # Konsol: INFO ve üstü
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", "%H:%M:%S"))

    # Dosya: DEBUG ve üstü (tüm detay)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", "%Y-%m-%d %H:%M:%S"))

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger, log_file


# ── Output yedekleme ──────────────────────────────────────────────────────────

def _backup_output(timestamp: str, logger: logging.Logger) -> None:
    """Mevcut output/ klasörünü output_DD-MM-YYYY_HH-MM/ olarak yedekler."""
    if not _OUTPUT_DIR.exists():
        logger.info("output/ klasörü yok, yedekleme atlanıyor.")
        return

    # logs/ klasörü dışında içerik var mı kontrol et
    non_log_items = [p for p in _OUTPUT_DIR.iterdir() if p.name != "logs"]
    if not non_log_items:
        logger.info("output/ boş, yedekleme atlanıyor.")
        return

    backup_dir = _RAG_ROOT / f"output_{timestamp}"
    logger.info("Mevcut output/ yedekleniyor → %s", backup_dir.name)

    # logs/ hariç tüm içeriği yedekle
    backup_dir.mkdir(exist_ok=True)
    for item in non_log_items:
        dest = backup_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)

    logger.info("Yedekleme tamamlandı: %s", backup_dir)


# ── Adım çalıştırıcı ─────────────────────────────────────────────────────────

def _run_step(name: str, func, logger: logging.Logger) -> float:
    logger.info("=" * 60)
    logger.info("BAŞLIYOR: %s", name)
    logger.info("=" * 60)
    t0 = time.time()
    func()
    elapsed = time.time() - t0
    logger.info("TAMAMLANDI: %s  (%.1fs)", name, elapsed)
    return elapsed


# ── Ana akış ─────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="UniAsistan RAG pipeline")
    parser.add_argument(
        "--from",
        dest="start_from",
        choices=["extract", "chunk", "embed"],
        default="extract",
        help="Hangi adımdan başlanacağı (varsayılan: extract)",
    )
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M")
    logger, log_file = _setup_logging(timestamp)

    logger.info("UniAsistan RAG Pipeline başlıyor  [%s]", timestamp)
    logger.info("Log dosyası: %s", log_file)
    logger.info("Başlangıç adımı: %s", args.start_from)

    steps = ["extract", "chunk", "embed"]
    start_index = steps.index(args.start_from)

    # Yedekleme: sadece en baştan çalışıyorsa (extract dahilse) yap
    if start_index == 0:
        _backup_output(timestamp, logger)

    # Adımları import et (gecikmeli — yedekleme öncesinde yükleme yapma)
    from extract import main as run_extract
    from chunk   import main as run_chunk
    from embed   import main as run_embed

    step_fns = {
        "extract": ("1/3 — Extract: belgelerden metin çıkar", run_extract),
        "chunk":   ("2/3 — Chunk: belgeleri parçala",         run_chunk),
        "embed":   ("3/3 — Embed: FAISS index oluştur",       run_embed),
    }

    total_start = time.time()
    times: dict[str, float] = {}

    for step in steps[start_index:]:
        name, fn = step_fns[step]
        times[step] = _run_step(name, fn, logger)

    total = time.time() - total_start

    logger.info("")
    logger.info("━" * 60)
    logger.info("PIPELINE TAMAMLANDI")
    for step, t in times.items():
        logger.info("  %-10s  %.1fs", step, t)
    logger.info("  %-10s  %.1fs", "TOPLAM", total)
    logger.info("━" * 60)
    logger.info("FAISS index hazır: %s", _OUTPUT_DIR / "faiss")
    logger.info("Log kaydedildi  : %s", log_file)


if __name__ == "__main__":
    main()
