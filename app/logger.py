"""统一日志：控制台 + 文件双输出，按天切割文件名。"""
import logging
import sys
from datetime import date
from pathlib import Path

from app.config import PROJECT_ROOT

LOG_DIR = PROJECT_ROOT / "data" / "logs"


def get_logger(name: str = "llm_chat") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S"
    )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    file_handler = logging.FileHandler(
        LOG_DIR / f"app-{date.today():%Y%m%d}.log", encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    return logger
