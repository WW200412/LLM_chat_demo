"""把 knowledge/ 目录下的创作参考文档批量灌进知识库。

用法：python -m app.seed_kb
"""
from pathlib import Path

from app import rag
from app.config import PROJECT_ROOT
from app.logger import get_logger
from app.store import init_db

log = get_logger("seed_kb")
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"


def seed() -> list[dict]:
    init_db()
    if not KNOWLEDGE_DIR.exists():
        return []
    results = []
    for path in sorted(KNOWLEDGE_DIR.glob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        results.append(rag.ingest(path.name, text))
    return results


if __name__ == "__main__":
    for item in seed():
        print(f"{item['doc_name']}: {item['chunks']} 块（{item['status']}）")
