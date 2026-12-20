"""长期记忆：跨会话记住「用户偏好」和「历史创作需求」，对话时向量召回。

和短期记忆的分工（面试一定会问）：
- **短期**：本次会话的上下文，`app/memory.py` 用滑动窗口 + 摘要压缩，会话关掉就没用了；
- **长期**：用户稳定偏好（"我喜欢快节奏卡点"）和历史创作需求（"上次要过 30 秒种草"），
  存在 SQLite `memories` 表，用向量召回后拼进 system prompt，跨会话生效。

向量后端：优先 FAISS（IndexFlatIP + L2 归一化 = 余弦相似度），
没装 faiss-cpu 时自动降级成 numpy 矩阵乘，接口完全一致。
文本向量用 TF-IDF 字符 n-gram（纯本地、可离线、中文不用分词）。
"""
import re
import threading

import numpy as np

from app import store
from app.logger import get_logger

log = get_logger("memory_store")

_INDEX_LOCK = threading.RLock()
_CACHE: dict = {"n": -1, "ids": [], "vectors": None, "index": None}

try:  # FAISS 是可选依赖
    import faiss

    HAS_FAISS = True
except Exception:  # pragma: no cover - 取决于环境
    faiss = None
    HAS_FAISS = False


def _norm(mat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(mat, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return (mat / norm).astype(np.float32)


def _build_index() -> dict:
    """把 memories 表全量读出来重建索引；条数没变就直接复用缓存。

    注意：TF-IDF 的词表随语料变化，**查询向量必须用同一份 vectorizer 做 transform**，
    不能对查询单独 fit，否则维度/词表对不上（会直接 assert 失败）。
    """
    with _INDEX_LOCK:
        rows = store.list_memories(limit=5000)
        n = len(rows)
        if _CACHE["n"] == n and _CACHE["vectors"] is not None:
            return _CACHE
        if n == 0:
            _CACHE.update({"n": 0, "ids": [], "vectors": None, "index": None, "vec": None})
            return _CACHE
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), min_df=1, sublinear_tf=True)
        vectors = _norm(vec.fit_transform([r["content"] for r in rows]).toarray())
        index = None
        if HAS_FAISS:
            index = faiss.IndexFlatIP(vectors.shape[1])  # 内积 + 归一化 = 余弦
            index.add(vectors)
        _CACHE.update({"n": n, "ids": [r["id"] for r in rows],
                       "vectors": vectors, "index": index, "vec": vec})
        return _CACHE


def add(content: str, kind: str = "preference", session_id: int | None = None,
        dedupe: bool = True) -> int | None:
    text = (content or "").strip()
    if len(text) < 4:
        return None
    if dedupe and store.memory_exists(text):
        return None
    memory_id = store.add_memory(text, kind=kind, session_id=session_id)
    with _INDEX_LOCK:
        _CACHE["n"] = -1  # 让下次检索重建
    log.info("写入长期记忆 #%s[%s]：%s", memory_id, kind, text[:40])
    return memory_id


def recall(query: str, top_k: int = 3, min_score: float = 0.08) -> list[dict]:
    if not query.strip():
        return []
    cache = _build_index()
    if not cache["ids"]:
        return []
    q = _norm(cache["vec"].transform([query]).toarray())
    if cache["index"] is not None:
        scores, idx = cache["index"].search(q, min(top_k, len(cache["ids"])))
        pairs = list(zip(idx[0].tolist(), scores[0].tolist()))
    else:
        sims = (cache["vectors"] @ q[0]).tolist()
        order = np.argsort(-np.array(sims))[:top_k]
        pairs = [(int(i), float(sims[i])) for i in order]

    rows = {r["id"]: r for r in store.list_memories(limit=5000)}
    hits = []
    for i, score in pairs:
        if i < 0 or score < min_score:
            continue
        row = rows.get(cache["ids"][i])
        if row:
            hits.append({"id": row["id"], "kind": row["kind"], "content": row["content"],
                         "score": round(float(score), 4)})
    return hits


def build_block(hits: list[dict]) -> str:
    if not hits:
        return ""
    lines = [f"- [{h['kind']}] {h['content']}" for h in hits]
    return "\n".join(lines)


# ---------------- 偏好抽取（规则，零成本、可测试） ----------------

_PREF_PATTERNS = [
    r"我(?:更)?(?:喜欢|偏好|习惯|爱用|常用)[^，。；！？\n]{2,30}",
    r"以后(?:都|请|就)[^，。；！？\n]{2,30}",
    r"(?:不要|别|不用|避免)[^，。；！？\n]{2,30}",
    r"记住[^，。；！？\n]{2,40}",
    r"我的风格是[^，。；！？\n]{2,30}",
]
_PREF_RE = re.compile("|".join(_PREF_PATTERNS))


def extract_preferences(text: str) -> list[str]:
    """从用户原话里抽偏好句，宁缺毋滥：只保留含明确偏好信号的短句。"""
    found: list[str] = []
    for sentence in re.split(r"[。！？\n，,；;]", text or ""):
        sentence = sentence.strip()
        if not (4 <= len(sentence) <= 60):
            continue
        match = _PREF_RE.search(sentence)
        if match:
            snippet = match.group(0).strip("，, 、")
            if snippet not in found:
                found.append(snippet)
    return found


def remember_from_user_text(text: str, session_id: int | None = None) -> list[str]:
    """每轮用户发言后调用：命中的偏好写库，返回新写入的条目。"""
    written = []
    for item in extract_preferences(text):
        if add(item, kind="preference", session_id=session_id):
            written.append(item)
    return written


def remember_creation_need(topic: str, duration: int, style: str,
                           session_id: int | None = None) -> None:
    """make_outline 成功后自动记一条「历史创作需求」，供下次召回。"""
    add(f"历史创作需求：主题「{topic}」/ 时长 {duration} 秒 / 风格 {style}",
        kind="creation", session_id=session_id)


def backend() -> str:
    return "faiss" if HAS_FAISS else "numpy"


def count() -> int:
    return len(store.list_memories(limit=5000))
