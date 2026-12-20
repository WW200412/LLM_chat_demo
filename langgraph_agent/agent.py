"""最小 Tool Calling Agent（LangGraph 手写 StateGraph）。

三个概念对应到代码：
- **State**：`AgentState`，一个在节点之间传递的字典。`messages` 用 `add_messages`
  做 reducer（追加而不是覆盖），其他字段默认覆盖。
- **Node**：一个普通函数，入参是当前 State，返回值是「要更新的字段」。
  本文件两个节点：`agent`（问模型）、`tools`（执行工具）。
- **Edge**：`add_edge` 是固定边；`add_conditional_edges` 是条件边，用函数决定下一步。

两个工具：查数据库（SQLite，只读）、查文档（项目里的 TF-IDF 知识库）。

用法：
    python -m langgraph_agent.agent "知识库里 LRU 是怎么定义的"
    python -m langgraph_agent.agent "数据库里一共有几个会话" --graph
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path
from typing import Annotated, Literal, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.graph.message import add_messages  # noqa: E402

from app import rag  # noqa: E402
from app.config import settings  # noqa: E402

MAX_ROWS = 20
MAX_STEPS = 6  # 防止模型无限调工具

SYSTEM_PROMPT = (
    "你是数据分析助手。查库用 query_database，查资料用 query_docs；"
    "两个工具返回的内容不许编造，查不到就直说。回答用中文，简明扼要。"
)


# ---------------- 工具 1：查数据库 ----------------

@tool
def query_database(sql: str) -> str:
    """查询本地 SQLite 数据库（只读）。只允许单条 SELECT，自动补 LIMIT 20。

    表结构：
    - sessions(id, title, created_at)
    - messages(id, session_id, role, content, tokens, cost, created_at)
    - chunks(id, doc_name, chunk_index, content)
    """
    stmt = sql.strip().rstrip(";")
    low = stmt.lower()
    if not low.startswith(("select", "with")):
        return "拒绝执行：只允许 SELECT 查询。"
    for bad in ("insert ", "update ", "delete ", "drop ", "alter ", "attach ", "pragma "):
        if bad in low:
            return f"拒绝执行：语句中包含 {bad.strip()}，本工具只读。"
    if "limit" not in low:
        stmt += f" LIMIT {MAX_ROWS}"

    conn = sqlite3.connect(settings.db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(stmt).fetchmany(MAX_ROWS)
        if not rows:
            return "查询成功，但没有数据。"
        return "\n".join(str(dict(r)) for r in rows)
    except sqlite3.Error as exc:
        return f"SQL 执行失败：{exc}"
    finally:
        conn.close()


# ---------------- 工具 2：查文档 ----------------

@tool
def query_docs(query: str) -> str:
    """在知识库文档中检索相关段落（TF-IDF 余弦相似度），返回文档名、段号与相关度。"""
    hits = rag.search(query, top_k=3)
    if not hits:
        return "知识库没有检索到相关内容。"
    return "\n\n".join(
        f"[{i}] {h['doc_name']} 第{h['chunk_index'] + 1}段（相关度 {h['score']}）\n{h['content']}"
        for i, h in enumerate(hits, 1)
    )


TOOLS = [query_database, query_docs]
TOOL_MAP = {t.name: t for t in TOOLS}


# ---------------- State ----------------

class AgentState(TypedDict):
    """图里流转的唯一数据。"""

    messages: Annotated[list, add_messages]  # reducer：新消息追加，不覆盖
    tool_steps: int                          # 已执行工具轮数，用于兜底退出


# ---------------- 图 ----------------

def build_graph(model=None):
    llm = model or ChatOpenAI(
        model=settings.model_name,
        base_url=settings.base_url,
        api_key=settings.deepseek_key,
        temperature=0,
        timeout=settings.request_timeout,
        max_retries=2,
    )
    llm_with_tools = llm.bind_tools(TOOLS)

    def agent_node(state: AgentState) -> dict:
        """Node 1：把整段对话交给模型，模型要么回答，要么给出 tool_calls。"""
        reply = llm_with_tools.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [reply]}

    def tools_node(state: AgentState) -> dict:
        """Node 2：执行上一条 AI 消息里请求的所有工具。"""
        outputs: list[ToolMessage] = []
        for call in state["messages"][-1].tool_calls:
            fn = TOOL_MAP.get(call["name"])
            result = fn.invoke(call["args"]) if fn else f"未知工具：{call['name']}"
            outputs.append(
                ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"])
            )
        return {"messages": outputs, "tool_steps": state.get("tool_steps", 0) + 1}

    def route(state: AgentState) -> Literal["tools", "end"]:
        """条件边：模型还想调工具就回 tools，否则结束。"""
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            if state.get("tool_steps", 0) >= MAX_STEPS:
                return "end"
            return "tools"
        return "end"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)   # 节点
    graph.add_node("tools", tools_node)
    graph.add_edge(START, "agent")        # 固定边：入口 → agent
    graph.add_conditional_edges(          # 条件边：agent → tools / END
        "agent", route, {"tools": "tools", "end": END}
    )
    graph.add_edge("tools", "agent")      # 固定边：工具执行完交回模型
    return graph.compile()


# ---------------- 运行 ----------------

def run(question: str, verbose: bool = True) -> str:
    app = build_graph()
    state = {"messages": [("user", question)], "tool_steps": 0}
    answer = ""

    for chunk in app.stream(state, stream_mode="updates", config={"recursion_limit": 20}):
        for node, update in chunk.items():
            if node == "agent":
                msg = update["messages"][-1]
                if verbose and msg.tool_calls:
                    for c in msg.tool_calls:
                        print(f"  🤔 模型决定调用 {c['name']}({c['args']})")
                elif msg.content:
                    answer = msg.content
            elif node == "tools":
                for m in update["messages"]:
                    if verbose:
                        preview = str(m.content).replace("\n", " ")[:120]
                        print(f"  🔧 {m.name} 返回：{preview}")

    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph 最小 Tool Calling Agent")
    parser.add_argument("question", nargs="?", default="数据库里一共有几个会话？")
    parser.add_argument("--graph", action="store_true", help="打印图的 Mermaid 结构后退出")
    args = parser.parse_args()

    app = build_graph()
    if args.graph:
        print(app.get_graph().draw_mermaid())
        return

    print(f"🙋 {args.question}")
    answer = run(args.question)
    print(f"\n💬 {answer}")


if __name__ == "__main__":
    main()
