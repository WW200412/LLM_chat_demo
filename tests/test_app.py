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
from app.tools import count_words, get_current_time, make_outline, run_tool, validate_args  # noqa: E402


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


def test_count_words_and_outline():
    assert "口播约" in count_words("别买了，先看这个。")
    assert "15 秒" in make_outline("平价通勤穿搭", 15, "种草")


def test_validate_args_rejects_bad_input():
    assert validate_args("count_words", {})[1]  # 缺必填
    assert validate_args("count_words", {"text": "x", "extra": 1})[1]  # 多余字段
    assert validate_args("search_knowledge_base", {"query": "字幕", "top_k": 9})[1]  # 越界
    assert validate_args("make_outline",
                         {"topic": "穿搭", "duration": 45, "style": "种草"})[1]  # 枚举外
    cleaned, err = validate_args("make_outline",
                                 {"topic": "穿搭", "duration": "30", "style": "vlog"})
    assert not err and cleaned["duration"] == 30  # 字符串数字被宽容转换


def test_tool_dispatch():
    assert "星期" in get_current_time()
    assert run_tool("get_current_time", {}).ok
    assert run_tool("count_words", {"text": "你好世界"}).ok
    bad = run_tool("not_exist", {})
    assert not bad.ok and "未知工具" in bad.error


def test_read_local_doc_whitelist(tmp_path):
    """防越权：只允许读 knowledge/ 下的文件，禁止目录穿越。"""
    ok = run_tool("read_local_doc", {"filename": "文案模板.md"})
    assert ok.ok and "钩子" in ok.output
    blocked = run_tool("read_local_doc", {"filename": "../.env"})
    assert not blocked.ok and "路径" in blocked.error
    missing = run_tool("read_local_doc", {"filename": "根本没有.md"})
    assert not missing.ok and "文件不存在" in missing.error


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


# ---------------- /chat 接口层（全部离线，不打真实接口） ----------------

def _api():
    from fastapi.testclient import TestClient

    import app.main as m

    store.init_db()
    return TestClient(m.app), m


def test_chat_param_validation():
    tc, _ = _api()
    r = tc.post("/chat", json={"stream": False})
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "参数校验失败"
    assert isinstance(body["detail"], list)


def test_chat_messages_must_contain_user():
    tc, _ = _api()
    r = tc.post("/chat", json={"messages": [{"role": "assistant", "content": "在"}]})
    assert r.status_code == 422


def test_chat_role_whitelist():
    tc, _ = _api()
    r = tc.post("/chat", json={"messages": [{"role": "user", "content": "hi"}], "role": "越权角色"})
    assert r.status_code == 422


def test_chat_ok(monkeypatch):
    tc, m = _api()

    async def fake_answer(body, tr=None):
        return {"content": "你好呀", "session_id": None,
                "usage": {"total_tokens": 3, "cost_cny": 0.0}, "hits": [], "trace": []}

    monkeypatch.setattr(m, "_answer", fake_answer)
    r = tc.post("/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    data = r.json()
    assert data["content"] == "你好呀"
    assert data["stream"] is False
    assert "latency_ms" in data


def test_chat_maps_llm_error_to_502(monkeypatch):
    tc, m = _api()

    async def boom(body, tr=None):
        raise LLMError("HTTP 429: rate limited")

    monkeypatch.setattr(m, "_answer", boom)
    r = tc.post("/chat", json={"message": "hi"})
    assert r.status_code == 502
    assert "上游模型调用失败" in r.json()["error"]


def test_chat_maps_timeout_to_504(monkeypatch):
    tc, m = _api()

    async def slow(body, tr=None):
        raise m.UpstreamTimeout("上游 0.1s 内未响应")

    monkeypatch.setattr(m, "_answer", slow)
    r = tc.post("/chat", json={"message": "hi", "timeout": 0.1, "max_retries": 0})
    assert r.status_code == 504


def test_chat_stream_returns_sse(monkeypatch):
    tc, m = _api()

    async def fake_stream(body, tr=None):
        yield m._event({"type": "delta", "content": "流式"})

    monkeypatch.setattr(m, "_stream", fake_stream)
    r = tc.post("/chat", json={"message": "hi", "stream": True})
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    assert "流式" in r.text


def test_with_retry_recovers_from_timeout():
    _, m = _api()
    calls = {"n": 0}

    async def factory():
        calls["n"] += 1
        if calls["n"] < 3:
            await asyncio.sleep(5)  # 每次都被 wait_for 掐断
        return "ok"

    body = m.ChatRequest(message="hi", timeout=0.05, max_retries=3)
    assert asyncio.run(m._with_retry(factory, body)) == "ok"
    assert calls["n"] == 3


def test_with_retry_raises_504_after_exhausted():
    _, m = _api()

    async def always_slow():
        await asyncio.sleep(5)

    body = m.ChatRequest(message="hi", timeout=0.05, max_retries=1)
    with pytest.raises(m.UpstreamTimeout):
        asyncio.run(m._with_retry(always_slow, body))


def test_prepare_creates_session_for_stateful_mode():
    """回归：只传 message 且不带 session_id 时必须自动建会话，否则消息无处落库。"""
    _, m = _api()
    _, sid, _, _, _ = m._prepare(m.ChatRequest(message="只有一条 message"))
    assert sid is not None


def test_prepare_stateless_does_not_create_session():
    _, m = _api()
    body = m.ChatRequest(messages=[{"role": "user", "content": "无状态"}])
    _, sid, _, _, _ = m._prepare(body)
    assert sid is None


def test_with_retry_does_not_retry_business_error():
    _, m = _api()
    calls = {"n": 0}

    async def bad_request():
        calls["n"] += 1
        raise ValueError("参数错了")

    body = m.ChatRequest(message="hi", timeout=1, max_retries=3)
    with pytest.raises(ValueError):
        asyncio.run(m._with_retry(bad_request, body))
    assert calls["n"] == 1  # 业务错误不重试

