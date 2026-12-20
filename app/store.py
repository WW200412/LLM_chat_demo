"""SQLite 持久化：会话、消息、用量账单、知识库分块。"""
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from app.config import settings

_LOCK = threading.RLock()  # 可重入：rag._load_all 会在持锁上下文中再次取锁


def _connect() -> sqlite3.Connection:
    Path(settings.db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with _LOCK, _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL DEFAULT '新对话',
                summary TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tokens INTEGER DEFAULT 0,
                cost REAL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_name TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding BLOB,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id);
            CREATE INDEX IF NOT EXISTS idx_chunk_doc ON chunks(doc_name);
            CREATE TABLE IF NOT EXISTS tool_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                trace_id TEXT,
                step INTEGER DEFAULT 0,
                tool TEXT NOT NULL,
                args TEXT,
                ok INTEGER DEFAULT 1,
                output TEXT,
                error TEXT,
                latency_ms INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL DEFAULT 'preference',
                content TEXT NOT NULL,
                session_id INTEGER,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_tool_session ON tool_calls(session_id);
            """
        )


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def create_session(title: str = "新对话") -> int:
    with _LOCK, _connect() as conn:
        cur = conn.execute(
            "INSERT INTO sessions(title, created_at, updated_at) VALUES(?,?,?)",
            (title, _now(), _now()),
        )
        return int(cur.lastrowid)


def ensure_session(session_id: int | None) -> int:
    if session_id:
        with _LOCK, _connect() as conn:
            row = conn.execute("SELECT id FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row:
            return int(row["id"])
    return create_session()


def list_sessions(limit: int = 50) -> list[dict]:
    with _LOCK, _connect() as conn:
        rows = conn.execute(
            """SELECT s.id, s.title, s.created_at, s.updated_at,
                      (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS msg_count
               FROM sessions s ORDER BY s.updated_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_session(session_id: int) -> dict | None:
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
    return dict(row) if row else None


def touch_session(session_id: int, title: str | None = None) -> None:
    with _LOCK, _connect() as conn:
        if title:
            conn.execute("UPDATE sessions SET title=?, updated_at=? WHERE id=?",
                         (title[:30], _now(), session_id))
        else:
            conn.execute("UPDATE sessions SET updated_at=? WHERE id=?", (_now(), session_id))


def set_summary(session_id: int, summary: str) -> None:
    with _LOCK, _connect() as conn:
        conn.execute("UPDATE sessions SET summary=? WHERE id=?", (summary, session_id))


def add_message(session_id: int, role: str, content: str,
                tokens: int = 0, cost: float = 0.0) -> int:
    with _LOCK, _connect() as conn:
        cur = conn.execute(
            """INSERT INTO messages(session_id, role, content, tokens, cost, created_at)
               VALUES(?,?,?,?,?,?)""",
            (session_id, role, content, tokens, cost, _now()),
        )
        conn.execute("UPDATE sessions SET updated_at=? WHERE id=?", (_now(), session_id))
        return int(cur.lastrowid)


def get_messages(session_id: int, limit: int = 200) -> list[dict]:
    with _LOCK, _connect() as conn:
        rows = conn.execute(
            """SELECT role, content, tokens, cost, created_at FROM messages
               WHERE session_id=? ORDER BY id ASC LIMIT ?""",
            (session_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_session(session_id: int) -> None:
    with _LOCK, _connect() as conn:
        conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))


# ---------------- 工具调用记录（给界面和评测用） ----------------

def add_tool_call(session_id: int | None, trace_id: str, step: int, tool: str,
                  args: dict | str, ok: bool, output: str = "",
                  error: str = "", latency_ms: int = 0) -> int:
    import json as _json
    args_text = args if isinstance(args, str) else _json.dumps(args, ensure_ascii=False)
    with _LOCK, _connect() as conn:
        cur = conn.execute(
            """INSERT INTO tool_calls(session_id, trace_id, step, tool, args, ok, output,
                                      error, latency_ms, created_at)
               VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (session_id, trace_id, step, tool, args_text, 1 if ok else 0,
             output[:2000], error[:500], latency_ms, _now()),
        )
        return int(cur.lastrowid)


def list_tool_calls(session_id: int | None = None, limit: int = 50) -> list[dict]:
    with _LOCK, _connect() as conn:
        if session_id is None:
            rows = conn.execute(
                "SELECT * FROM tool_calls ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM tool_calls WHERE session_id=? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
    return [dict(r) for r in rows]


def tool_stats() -> dict:
    with _LOCK, _connect() as conn:
        row = conn.execute(
            """SELECT COUNT(*) AS total, COALESCE(SUM(ok),0) AS ok,
                      COALESCE(AVG(latency_ms),0) AS avg_latency FROM tool_calls"""
        ).fetchone()
    total = row["total"] or 0
    return {
        "total": total,
        "ok": row["ok"] or 0,
        "success_rate": round((row["ok"] or 0) / total, 4) if total else 0.0,
        "avg_latency_ms": round(row["avg_latency"] or 0, 1),
    }


# ---------------- 长期记忆 ----------------

def add_memory(content: str, kind: str = "preference", session_id: int | None = None) -> int:
    with _LOCK, _connect() as conn:
        cur = conn.execute(
            "INSERT INTO memories(kind, content, session_id, created_at) VALUES(?,?,?,?)",
            (kind, content.strip(), session_id, _now()),
        )
        return int(cur.lastrowid)


def list_memories(limit: int = 200) -> list[dict]:
    with _LOCK, _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM memories ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def delete_memory(memory_id: int) -> int:
    with _LOCK, _connect() as conn:
        cur = conn.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        return cur.rowcount


def memory_exists(content: str) -> bool:
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT id FROM memories WHERE content=?", (content,)).fetchone()
    return row is not None


def stats() -> dict:
    with _LOCK, _connect() as conn:
        msg = conn.execute(
            """SELECT COUNT(*) AS msgs, COALESCE(SUM(tokens),0) AS tokens,
                      COALESCE(SUM(cost),0) AS cost FROM messages"""
        ).fetchone()
        sess = conn.execute("SELECT COUNT(*) AS n FROM sessions").fetchone()
        chunks = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
    return {
        "sessions": sess["n"],
        "messages": msg["msgs"],
        "total_tokens": msg["tokens"],
        "total_cost_cny": round(msg["cost"], 6),
        "kb_chunks": chunks["n"],
    }
