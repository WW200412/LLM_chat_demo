"""Streamlit 前端：只负责界面，全部能力走 FastAPI（前后端分离，面试可讲）。

启动顺序：先起 uvicorn 后端（启动服务.bat），再起本界面（启动界面.bat）。
"""
import json

import requests
import streamlit as st

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="LLM Chat Demo", layout="wide", page_icon="🤖")
st.title("LLM Chat Demo")
st.caption("FastAPI + SSE 流式后端 · RAG 知识库 · Function Calling · Token 成本统计")


def api_get(path: str, default=None):
    try:
        r = requests.get(f"{API}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"后端未就绪（{exc}）。请先双击「启动服务.bat」再刷本页。")
        return default


# ---------------- 侧边栏 ----------------
with st.sidebar:
    st.subheader("会话")
    sessions = api_get("/sessions", []) or []
    options = {f"#{s['id']} {s['title']}（{s['msg_count']}条）": s["id"] for s in sessions}
    label = st.selectbox("选择会话", ["➕ 新建对话", *options.keys()])
    if label == "➕ 新建对话":
        if st.button("确认新建", use_container_width=True):
            r = requests.post(f"{API}/sessions", json={"title": "新对话"}, timeout=10).json()
            st.session_state.session_id = r["session_id"]
            st.rerun()
    else:
        st.session_state.session_id = options[label]

    if st.button("清空当前会话", use_container_width=True) and st.session_state.get("session_id"):
        requests.delete(f"{API}/sessions/{st.session_state.session_id}", timeout=10)
        st.session_state.session_id = None
        st.rerun()

    st.divider()
    st.subheader("参数")
    role = st.selectbox("角色", ["通用对话", "代码助手", "简历优化助手"])
    use_rag = st.toggle("启用知识库检索（RAG）", value=False)
    use_tools = st.toggle("启用工具调用（时间/计算/检索）", value=False)

    st.divider()
    st.subheader("知识库")
    up = st.file_uploader("上传 .txt / .md", type=["txt", "md"])
    if up and st.button("入库", use_container_width=True):
        files = {"file": (up.name, up.getvalue(), "text/plain")}
        res = requests.post(f"{API}/rag/upload", files=files, timeout=120)
        st.success(f"已入库：{res.json()}") if res.ok else st.error(res.text)
    docs = api_get("/rag/docs", []) or []
    for d in docs:
        st.caption(f"📄 {d['doc_name']} · {d['chunks']} 块")

    st.divider()
    stats = api_get("/stats", {}) or {}
    st.metric("累计 Token", stats.get("total_tokens", 0))
    st.metric("累计成本（元）", stats.get("total_cost_cny", 0))

# ---------------- 主对话区 ----------------
sid = st.session_state.get("session_id")
msgs = api_get(f"/sessions/{sid}/messages", []) if sid else []
for m in msgs:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("tokens"):
            st.caption(f"{m['tokens']} tokens · ¥{m.get('cost', 0):.6f}")

prompt = st.chat_input("请输入消息…")
if prompt:
    st.chat_message("user").write(prompt)
    payload = {
        "message": prompt,
        "session_id": sid,
        "role": role,
        "use_rag": use_rag,
        "use_tools": use_tools,
    }
    with st.chat_message("assistant"):
        area = st.empty()
        full, usage, hits = "", {}, []
        try:
            with requests.post(f"{API}/chat/stream", json=payload,
                               stream=True, timeout=300) as resp:
                for raw in resp.iter_lines(decode_unicode=True):
                    if not raw or not raw.startswith("data:"):
                        continue
                    event = json.loads(raw[5:].strip())
                    if event["type"] == "meta":
                        st.session_state.session_id = event["session_id"]
                    elif event["type"] == "delta":
                        full += event["content"]
                        area.write(full)
                    elif event["type"] == "done":
                        usage, hits = event.get("usage", {}), event.get("hits", [])
                    elif event["type"] == "error":
                        st.error(event["message"])
        except Exception as exc:
            st.error(f"连接中断：{exc}")

        if hits:
            with st.expander(f"📚 检索到 {len(hits)} 条参考资料"):
                for i, h in enumerate(hits, 1):
                    st.markdown(f"**[{i}] {h['doc_name']} 第{h['chunk_index'] + 1}段**（相关度 {h['score']}）")
                    st.caption(h["content"])
        if usage:
            st.caption(
                f"{usage.get('total_tokens', 0)} tokens · ¥{usage.get('cost_cny', 0):.6f}"
                f" · 重试 {usage.get('retries', 0)} 次"
            )
    st.rerun()
