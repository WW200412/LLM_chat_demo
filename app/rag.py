"""RAG 知识库：切分 → 向量化 → 余弦检索 → 带出处拼接。

向量化有两条路：
1. 默认 TF-IDF（字符 n-gram，中文友好，纯本地、零下载、可离线跑测试）
2. 若安装了 fastembed 并设置 RAG_EMBED=fastembed，则用 bge-small-zh 语义向量
"""
import os
import pickle
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

from app.config import PROJECT_ROOT, settings
from app.logger import get_logger
from app.store import _LOCK, _connect

log = get_logger("rag")
VECTOR_PATH = PROJECT_ROOT / "data" / "vectorizer.pkl"
EMBED_MODE = os.getenv("RAG_EMBED", "tfidf").lower()


# ---------- 切分 ----------
def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    size = size or settings.rag_chunk_size
    overlap = settings.rag_chunk_overlap if overlap is None else overlap
    text = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n")).strip()
    if not text:
        return []
    # 先按段落/句子切，再把小句拼到接近 size
    units = re.split(r"(?<=[。！？；\n])", text)
    chunks, buf = [], ""
    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        if len(buf) + len(unit) <= size:
            buf += unit
        else:
            if buf:
                chunks.append(buf)
            buf = unit if len(unit) <= size else ""
            while len(unit) > size:  # 超长段落硬切
                chunks.append(unit[:size])
                unit = unit[size - overlap:]
            if unit:
                buf = unit
    if buf:
        chunks.append(buf)
    # 加重叠，保证跨块语义连续
    if overlap and len(chunks) > 1:
        merged = [chunks[0]]
        for i in range(1, len(chunks)):
            merged.append(chunks[i - 1][-overlap:] + chunks[i])
        chunks = merged
    return [c.strip() for c in chunks if c.strip()]


# ---------- 向量化 ----------
def _tfidf_fit(corpus: list[str]):
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), min_df=1, sublinear_tf=True)
    matrix = vec.fit_transform(corpus)
    VECTOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    VECTOR_PATH.write_bytes(pickle.dumps(vec))
    return matrix.toarray().astype(np.float32)


def _tfidf_transform(corpus: list[str]) -> np.ndarray:
    if not VECTOR_PATH.exists():
        raise FileNotFoundError("向量器尚未训练，请先上传文档")
    vec = pickle.loads(VECTOR_PATH.read_bytes())
    return vec.transform(corpus).toarray().astype(np.float32)


def _fastembed(texts: list[str]) -> np.ndarray:
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5")
    return np.array(list(model.embed(texts)), dtype=np.float32)


def _normalize(mat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(mat, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return mat / norm


def embed(texts: list[str], fit: bool = False) -> np.ndarray:
    if EMBED_MODE == "fastembed":
        return _normalize(_fastembed(texts))
    return _normalize(_tfidf_fit(texts) if fit else _tfidf_transform(texts))


# ---------- 入库 / 检索 ----------
def _load_all(conn: sqlite3.Connection) -> tuple[list[dict], np.ndarray]:
    rows = [dict(r) for r in conn.execute(
        "SELECT id, doc_name, chunk_index, content, embedding FROM chunks ORDER BY id").fetchall()]
    if not rows:
        return [], np.zeros((0, 1), dtype=np.float32)
    missing = any(r["embedding"] is None for r in rows)
    if missing:  # 有过期向量时整体重算，保证同一向量空间
        mat = embed([r["content"] for r in rows], fit=True)
        with _LOCK, _connect() as c2:
            for r, v in zip(rows, mat):
                c2.execute("UPDATE chunks SET embedding=? WHERE id=?", (v.tobytes(), r["id"]))
    else:
        mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        mat = _normalize(mat)
    return rows, mat


def ingest(doc_name: str, text: str) -> dict:
    chunks = chunk_text(text)
    if not chunks:
        return {"doc_name": doc_name, "chunks": 0, "status": "empty"}
    with _LOCK, _connect() as conn:
        conn.execute("DELETE FROM chunks WHERE doc_name=?", (doc_name,))
        for i, ch in enumerate(chunks):
            conn.execute(
                "INSERT INTO chunks(doc_name, chunk_index, content, embedding, created_at) VALUES(?,?,?,?,?)",
                (doc_name, i, ch, None, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
    with _LOCK, _connect() as conn:
        _load_all(conn)  # 触发整体重算，写入向量
    log.info("文档入库：%s，共 %s 块", doc_name, len(chunks))
    return {"doc_name": doc_name, "chunks": len(chunks), "status": "ok"}


def search(query: str, top_k: int | None = None, min_score: float = 0.05) -> list[dict]:
    top_k = top_k or settings.rag_top_k
    if not query.strip():
        return []
    with _LOCK, _connect() as conn:
        rows, mat = _load_all(conn)
    if not rows:
        return []
    q = embed([query])[0]
    scores = mat @ q
    order = np.argsort(-scores)[:top_k]
    result = []
    for idx in order:
        score = float(scores[idx])
        if score < min_score:
            continue
        item = rows[int(idx)]
        result.append({
            "doc_name": item["doc_name"],
            "chunk_index": item["chunk_index"],
            "citation": f"《{item['doc_name']}》第{item['chunk_index'] + 1}段",
            "content": item["content"],
            "score": round(score, 4),
        })
    return result


def format_sources(hits: list[dict]) -> list[dict]:
    """给界面用的召回来源（去掉向量等内部字段，只留可展示的）。"""
    return [
        {
            "citation": h.get("citation") or f"《{h['doc_name']}》第{h['chunk_index'] + 1}段",
            "doc_name": h["doc_name"],
            "chunk_index": h["chunk_index"],
            "score": h["score"],
            "snippet": h["content"][:160],
        }
        for h in hits
    ]


def build_context_block(hits: list[dict]) -> str:
    if not hits:
        return ""
    lines = []
    for i, h in enumerate(hits, 1):
        lines.append(f"[{i}] 出处《{h['doc_name']}》第{h['chunk_index'] + 1}段（相关度{h['score']}）\n{h['content']}")
    return "\n\n".join(lines)


def list_docs() -> list[dict]:
    with _LOCK, _connect() as conn:
        rows = conn.execute(
            """SELECT doc_name, COUNT(*) AS chunks, MAX(created_at) AS created_at
               FROM chunks GROUP BY doc_name ORDER BY created_at DESC"""
        ).fetchall()
    return [dict(r) for r in rows]


def delete_doc(doc_name: str) -> int:
    with _LOCK, _connect() as conn:
        cur = conn.execute("DELETE FROM chunks WHERE doc_name=?", (doc_name,))
        return cur.rowcount
