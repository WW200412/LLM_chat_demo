"""LangGraph Agent 的离线测试：不打真实模型，只用假模型验证 State/Node/Edge 接线。

python -m pytest -q tests/test_agent.py
"""
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402

from app import rag, store  # noqa: E402
from app.config import settings  # noqa: E402
from langgraph_agent.agent import build_graph, query_database, query_docs  # noqa: E402


@pytest.fixture(autouse=True)
def tmp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", str(tmp_path / "t.db"))
    monkeypatch.setattr(rag, "VECTOR_PATH", tmp_path / "vec.pkl")
    store.init_db()
    yield


class FakeModel:
    """假模型：按脚本返回，不联网。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def bind_tools(self, tools):
        self.bound = [t.name for t in tools]
        return self

    def invoke(self, messages):
        self.calls += 1
        return self.replies.pop(0)


def test_tool_rejects_write_sql():
    assert "拒绝执行" in query_database.invoke({"sql": "DELETE FROM messages"})


def test_tool_adds_limit_and_reads(sqlite3_module=None):
    store.create_session("测试会话")
    out = query_database.invoke({"sql": "SELECT id, title FROM sessions"})
    assert "测试会话" in out


def test_tool_returns_empty_notice():
    assert "没有数据" in query_database.invoke({"sql": "SELECT * FROM chunks"})


def test_doc_tool_without_docs():
    assert "没有检索到" in query_docs.invoke({"query": "不存在的内容"})


def test_graph_single_step_answer():
    graph = build_graph(FakeModel([AIMessage(content="直接回答")]))
    state = graph.invoke({"messages": [("user", "hi")], "tool_steps": 0})
    assert state["messages"][-1].content == "直接回答"


def test_graph_routes_to_tools_then_back():
    model = FakeModel([
        AIMessage(content="", tool_calls=[
            {"name": "query_database", "args": {"sql": "SELECT COUNT(*) AS n FROM sessions"},
             "id": "call_1"}
        ]),
        AIMessage(content="一共 0 个会话"),
    ])
    graph = build_graph(model)
    state = graph.invoke({"messages": [("user", "几个会话")], "tool_steps": 0})

    kinds = [type(m).__name__ for m in state["messages"]]
    assert "ToolMessage" in kinds          # tools 节点真的执行了
    assert state["tool_steps"] == 1        # State 被更新
    assert state["messages"][-1].content == "一共 0 个会话"
    assert model.calls == 2                # agent 节点被走了两次


def test_graph_stops_at_max_steps():
    loop_reply = lambda: AIMessage(content="", tool_calls=[  # noqa: E731
        {"name": "query_docs", "args": {"query": "x"}, "id": "c"}
    ])
    model = FakeModel([loop_reply() for _ in range(20)])
    graph = build_graph(model)
    state = graph.invoke({"messages": [("user", "循环")], "tool_steps": 0},
                         config={"recursion_limit": 20})
    assert state["tool_steps"] <= 7  # MAX_STEPS 兜底生效，不会无限循环
    assert isinstance(state["messages"][-1], AIMessage)
