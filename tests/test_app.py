"""单元测试：pytest -q

覆盖切分、上下文预算、工具执行、SQLite 存储、RAG 检索、空密钥报错。
全部离线运行，不消耗 API 额度。
"""
import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import memory, rag, store  # noqa: E402
from app.config import settings  # noqa: E402
from app.llm import LLMClient, LLMError, Usage, count_tokens  # noqa: E402
from app.tools import calculator, get_current_time, run_tool  # noqa: E402


@pytest.fixture(autouse=True)
def tmp_env(tmp_path, monkeypatch):
    """每个用例用独立数据库与向量器，互不污染。"""
    monkeypatch.setattr(settings, "db_path", str(tmp_path / "t.db"))
    monkeypatch.setattr(rag, "VECTOR_PATH", tmp_path / "vec.pkl")
    store.init_db()
    yield


def test_count_tokens_basic():
    assert count_tokens("") == 0
    assert count_tokens("hello world") >= 2


def test_chunk_text_split_and_overlap():
    text = "第一句话。" * 300
    chunks = rag.chunk_text(text, size=200, overlap=20)
    assert len(chunks) > 3
    assert all(len(c) <= 200 + 20 for c in chunks)
    assert "第一句话。" in chunks[0]


def test_chunk_text_empty():
    assert rag.chunk_text("   \n  ") == []


def test_build_context_budget():
    history = [{"role": "user", "content": "问题" * 50} for _ in range(20)]
    msgs = memory.build_context("你是助手", history, max_tokens=200, keep_recent=4)
    assert msgs[0]["role"] == "system"
    assert "当前真实时间" in msgs[0]["content"]
    assert len(msgs) >= 2
    total = sum(count_tokens(m["content"]) for m in msgs)
    assert total <= 200 + 200  # 允许 keep_recent 兜底的少量溢出


def test_build_context_with_summary_and_rag():
    msgs = memory.build_context(
        "你是助手",
        [{"role": "user", "content": "你好"}],
        summary="用户是计算机专业大三学生",
        extra_context="[1] 出处《讲义》第1段\nRAG 是检索增强生成",
    )
    assert "计算机专业大三学生" in msgs[0]["content"]
    assert "检索增强生成" in msgs[0]["content"]


def test_calculator_ok_and_blocked():
    assert calculator("(12+8)*3/7") == "8.5714285714"
    assert "计算失败" in calculator("__import__('os').system('dir')")


def test_tool_dispatch():
    assert "星期" in get_current_time()
    assert run_tool("calculator", {"expression": "2**10"}) == "1024"
    assert "未知工具" in run_tool("not_exist", {})


def test_store_crud():
    sid = store.create_session("测试会话")
    store.add_message(sid, "user", "你好", tokens=3, cost=0.001)
    store.add_message(sid, "assistant", "你好呀", tokens=5, cost=0.002)
    assert len(store.get_messages(sid)) == 2
    assert store.get_session(sid)["title"] == "测试会话"
    assert store.list_sessions()[0]["msg_count"] == 2
    st = store.stats()
    assert st["messages"] == 2 and st["total_tokens"] == 8
    store.delete_session(sid)
    assert store.get_messages(sid) == []


def test_rag_ingest_and_search():
    rag.ingest("操作系统讲义.txt", "页面置换算法有 FIFO、LRU 和 OPT 三种。LRU 淘汰最久未使用的页面。")
    rag.ingest("网络讲义.txt", "TCP 三次握手用于建立连接，四次挥手用于断开连接。")
    hits = rag.search("LRU 淘汰策略", top_k=2)
    assert hits, "检索结果不应为空"
    assert hits[0]["doc_name"] == "操作系统讲义.txt"
    assert "LRU" in hits[0]["content"]
    assert hits[0]["score"] > 0


def test_rag_docs_and_delete():
    rag.ingest("a.txt", "内容 A。")
    assert any(d["doc_name"] == "a.txt" for d in rag.list_docs())
    assert rag.delete_doc("a.txt") == 1


def test_usage_cost():
    u = Usage(prompt_tokens=1000, completion_tokens=1000)
    assert u.total_tokens == 2000
    assert u.cost_cny == pytest.approx(0.003, rel=1e-6)
    assert u.as_dict()["total_tokens"] == 2000


def test_missing_key_raises():
    client = LLMClient(key="")
    with pytest.raises(LLMError):
        asyncio.run(client.chat([{"role": "user", "content": "hi"}]))
