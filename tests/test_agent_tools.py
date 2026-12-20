"""Function Calling 闭环 / 长期记忆 / trace / 评测 的离线测试（全部不打真实模型）。

python -m pytest -q tests/test_agent_tools.py
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import memory_store, rag, store, trace as tracing  # noqa: E402
from app.config import PROJECT_ROOT, settings  # noqa: E402
from app.tools import answer_with_tools, run_tool  # noqa: E402


@pytest.fixture(autouse=True)
def tmp_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", str(tmp_path / "t.db"))
    monkeypatch.setattr(rag, "VECTOR_PATH", tmp_path / "vec.pkl")
    monkeypatch.setattr(tracing, "LOG_DIR", tmp_path / "logs")
    memory_store._CACHE.update({"n": -1, "ids": [], "vectors": None, "index": None, "vec": None})
    store.init_db()
    yield


class FakeUsage:
    def __init__(self, prompt=10, completion=5):
        self.prompt_tokens = prompt
        self.completion_tokens = completion


class FakeResult:
    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []
        self.usage = FakeUsage()


class FakeClient:
    """按脚本返回，记录被调用的次数与最后一次是否带工具。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.tools_disabled_at = []

    async def chat(self, messages, tools=None, **kwargs):
        self.calls += 1
        if tools is None:
            self.tools_disabled_at.append(self.calls)
        return self.replies.pop(0)


def _call(name, args, call_id="c1"):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def test_loop_calls_tool_then_answers():
    client = FakeClient([
        FakeResult(tool_calls=[_call("count_words", {"text": "别买了，先看这个。"})]),
        FakeResult(content="这段约 2 秒，适合 15 秒视频的钩子。"),
    ])
    seen = []
    out = asyncio_run(answer_with_tools(client, [{"role": "user", "content": "这段多长"}],
                                        on_trace=seen.append))
    assert out["content"].startswith("这段约 2 秒")
    assert out["tool_total"] == 1 and out["tool_ok"] == 1
    assert seen[0].tool == "count_words" and seen[0].ok
    assert client.calls == 2


def test_loop_forces_answer_at_max_steps():
    """模型一直要调工具时，必须在 max_steps 后强制收口，不能死循环。"""
    loop = [_call("get_current_time", {}) for _ in range(3)]
    client = FakeClient([FakeResult(tool_calls=[c]) for c in loop] + [FakeResult(content="收口")])
    out = asyncio_run(answer_with_tools(client, [{"role": "user", "content": "循环"}],
                                        max_steps=3))
    assert out["content"] == "收口"
    assert out.get("max_steps_reached") is True
    assert client.tools_disabled_at == [4]  # 第 4 次调用不带工具


def test_loop_shorts_circuit_duplicate_calls():
    same = _call("count_words", {"text": "同一段话"})
    client = FakeClient([
        FakeResult(tool_calls=[same, dict(same, id="c2")]),
        FakeResult(content="完成"),
    ])
    seen = []
    out = asyncio_run(answer_with_tools(client, [{"role": "user", "content": "x"}],
                                        on_trace=seen.append))
    assert out["tool_total"] == 2
    assert seen[1].duplicate is True  # 第二次相同调用被短路


def test_loop_feedback_on_invalid_args():
    """参数不合法时不抛异常，而是把错误文本回灌给模型。"""
    client = FakeClient([
        FakeResult(tool_calls=[_call("make_outline",
                                     {"topic": "穿搭", "duration": 45, "style": "种草"})]),
        FakeResult(content="时长只支持 15/30/60 秒，我按 30 秒给你写。"),
    ])
    seen = []
    out = asyncio_run(answer_with_tools(client, [{"role": "user", "content": "写个 45 秒"}],
                                        on_trace=seen.append))
    assert out["tool_ok"] == 0 and out["tool_total"] == 1
    assert "参数校验失败" in seen[0].error
    assert out["content"].startswith("时长只支持")


def test_memory_add_recall_and_preferences():
    assert memory_store.add("我喜欢快节奏卡点的剪辑风格") is not None
    assert memory_store.add("我喜欢快节奏卡点的剪辑风格") is None  # 去重
    hits = memory_store.recall("帮我剪个卡点视频")
    assert hits and "卡点" in hits[0]["content"]
    assert memory_store.recall("完全无关的话") == []

    prefs = memory_store.extract_preferences("我喜欢慢镜头，以后都不要加飞入动效")
    assert any("慢镜头" in p for p in prefs)
    assert any("飞入" in p for p in prefs)

    memory_store.remember_creation_need("平价通勤穿搭", 30, "种草")
    assert memory_store.count() == 2


def test_trace_roundtrip():
    tr = tracing.start("/chat")
    tr.add("rag.search", hits=2)
    tracing.finish(tr)
    loaded = tracing.load(tr.id)
    assert loaded and loaded["endpoint"] == "/chat"
    assert any(e["kind"] == "rag.search" for e in loaded["events"])


def test_eval_offline_metrics():
    from app.eval import run_offline

    for path in sorted((PROJECT_ROOT / "knowledge").glob("*.md")):
        rag.ingest(path.name, path.read_text(encoding="utf-8"))
    report = run_offline()
    assert report["docs"] >= 3
    assert report["hit@3"] >= 0.75
    assert report["citation_format"] == 1.0
    assert report["tool_success_rate"] == 1.0  # 12 个用例（含故意传错参数）全部符合预期


def asyncio_run(coro):
    import asyncio

    return asyncio.run(coro)
