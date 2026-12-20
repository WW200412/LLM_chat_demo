"""Streamlit 前端：微信风格聊天界面。

所有能力都走 FastAPI 后端（前后端分离，面试可讲）：
- 流式对话：POST /chat/stream（SSE）
- 会话：GET/POST/DELETE /sessions
- 知识库：POST /rag/upload、GET/DELETE /rag/docs
- 成本：GET /stats

启动：先起后端 uvicorn app.main:app --port 8000，再运行 streamlit run app/ui.py
"""
from __future__ import annotations

import json
from datetime import datetime

import requests
import streamlit as st

API = "http://127.0.0.1:8000"
ROLES = ["创作助手", "通用对话", "代码助手", "简历优化助手"]

st.set_page_config(page_title="LLM Chat Demo", page_icon="💬", layout="centered")

# ---------------- 微信风格样式 ----------------
st.markdown(
    """
<style>
:root{
  --wx-bg:#EDEDED;
  --wx-green:#95EC69;
  --wx-white:#FFFFFF;
  --wx-border:#E6E6E6;
  --wx-text-sub:#B2B2B2;
}

/* 页面底色：微信聊天那层灰 */
[data-testid="stAppViewContainer"]{ background: var(--wx-bg); }
[data-testid="stHeader"]{ background: transparent; }
[data-testid="stBottom"] > div{ background: var(--wx-bg); }

/* 侧边栏浅色分区 */
section[data-testid="stSidebar"]{
  background:#F7F7F7;
  border-right:1px solid var(--wx-border);
}

/* 气泡通用外观 */
[data-testid="stChatMessage"]{
  background: var(--wx-white);
  border:1px solid var(--wx-border);
  border-radius:10px;
  padding:10px 14px;
  width:fit-content;
  max-width:80%;
  margin-bottom:10px;
  box-shadow:0 1px 2px rgba(0,0,0,.04);
  position:relative;
}
/* 自己的消息：右侧、微信绿、头像在右 */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){
  background: var(--wx-green);
  border-color:#8FDB5E;
  margin-left:auto;
  flex-direction: row-reverse;
}

/* 头像一个方块，像微信列表头像 */
[data-testid^="stChatMessageAvatar"]{
  border-radius:6px !important;
  width:34px !important;
  height:34px !important;
  flex:0 0 34px !important;
}

/* 隐藏默认的 user / assistant 角色名 */
[data-testid="stChatMessageName"]{ display:none !important; }

/* 气泡内文字：首尾不要多余间距 */
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] > :first-child{ margin-top:0; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] > :last-child{ margin-bottom:0; }

/* 气泡内排版收紧，避免标题、代码块过大把气泡撑爆 */
[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3,
[data-testid="stChatMessage"] h4{
  font-size:1.02rem !important;
  font-weight:600 !important;
  line-height:1.5 !important;
  margin:10px 0 6px !important;
  padding:0 !important;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li{
  font-size:0.94rem;
  line-height:1.75;
}
[data-testid="stChatMessage"] code{
  font-size:0.84rem;
}
[data-testid="stChatMessage"] pre{
  font-size:0.84rem;
  border-radius:6px;
}

/* 时间分隔条 */
.wx-time{
  text-align:center;
  color:var(--wx-text-sub);
  font-size:12px;
  margin:14px 0 10px;
}
/* 系统提示 */
.wx-tip{
  text-align:center;
  color:#9A9A9A;
  font-size:12px;
  background:rgba(0,0,0,.04);
  border-radius:6px;
  padding:6px 10px;
  margin:10px auto;
  width:fit-content;
}
/* 空状态 */
.wx-empty{
  text-align:center;
  color:#9A9A9A;
  margin-top:12vh;
  font-size:14px;
  line-height:1.9;
}
/* 输入框圆角化 */
[data-testid="stChatInput"] textarea{ border-radius:8px; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------- 后端访问 ----------------
def api_get(path: str, default=None):
    try:
        r = requests.get(f"{API}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return default


def api_post(path: str, payload: dict | None = None):
    return requests.post(f"{API}{path}", json=payload or {}, timeout=15)


def backend_ok() -> bool:
    return api_get("/health") is not None


# ---------------- 侧边栏 ----------------
with st.sidebar:
    st.markdown("### 💬 LLM Chat Demo")

    if not backend_ok():
        st.error("后端未启动。请先双击「启动.bat」，再刷新本页。")
        st.stop()

    # ---- 会话（微信聊天列表风格：一条一个按钮，点谁进谁）----
    sessions = api_get("/sessions", []) or []
    st.markdown("### 会话")

    st.session_state.setdefault("session_id", None)

    if st.button("➕ 新建对话", use_container_width=True, type="primary"):
        r = api_post("/sessions", {"title": "新对话"})
        if r.ok:
            st.session_state.session_id = r.json()["session_id"]
            st.rerun()

    if not sessions:
        st.caption("还没有会话")
    with st.container(height=300):
        for s in sessions:
            active = s["id"] == st.session_state.session_id
            title = s["title"] or "新对话"
            if st.button(
                f"{'🟢 ' if active else '💬 '}{title}　{s['msg_count']} 条",
                key=f"sess_{s['id']}",
                use_container_width=True,
                type="primary" if active else "secondary",
            ):
                st.session_state.session_id = s["id"]
                st.rerun()

    if st.session_state.session_id and st.button("🗑 删除当前会话", use_container_width=True):
        requests.delete(f"{API}/sessions/{st.session_state.session_id}", timeout=10)
        st.session_state.session_id = None
        st.rerun()

    # ---- 参数 ----
    st.divider()
    st.markdown("### 参数")
    role = st.selectbox("角色", ROLES)
    use_rag = st.toggle("启用知识库检索（RAG）", value=False,
                        help="打开后会把知识库中相关段落作为参考资料喂给模型，并在回答中标注出处")
    use_tools = st.toggle("启用工具调用（读文档 / 统计字数 / 生成大纲 / 检索 / 时间）", value=True,
                          help="打开后模型可自主调用创作工具：读 knowledge/ 文档、统计字数、生成大纲、"
                               "知识库检索、当前时间；每次调用都会记进「工具调用记录」页签")

    # ---- 知识库 ----
    st.divider()
    st.markdown("### 知识库")
    up = st.file_uploader("上传 .txt / .md（PPT、PDF 请先转成纯文本）", type=["txt", "md"])
    if up is not None:
        files = {"file": (up.name, up.getvalue(), "text/plain")}
        res = requests.post(f"{API}/rag/upload", files=files, timeout=120)
        if res.ok:
            st.success(f"已入库：{res.json()}")
        else:
            st.error(f"入库失败：{res.text[:120]}")

    docs = api_get("/rag/docs", []) or []
    if not docs:
        st.caption("知识库还是空的")
    for d in docs:
        c1, c2 = st.columns([4, 1])
        c1.caption(f"📄 {d['doc_name']} · {d['chunks']} 块")
        if c2.button("🗑", key=f"del_{d['doc_name']}", help="删除该文档"):
            requests.delete(f"{API}/rag/docs/{d['doc_name']}", timeout=15)
            st.rerun()

    # ---- 用量 ----
    st.divider()
    stats = api_get("/stats", {}) or {}
    c1, c2 = st.columns(2)
    c1.metric("累计 Token", f"{stats.get('total_tokens', 0):,}")
    c2.metric("累计成本", f"¥{stats.get('total_cost_cny', 0):.4f}")
    mem_info = api_get("/memory", {}) or {}
    tool_info = api_get("/tools/stats", {}) or {}
    st.caption(f"会话 {stats.get('sessions', 0)} 个 · 消息 {stats.get('messages', 0)} 条 · 知识块 {stats.get('kb_chunks', 0)}")
    st.caption(f"长期记忆 {mem_info.get('count', 0)} 条（{mem_info.get('backend', '—')}）· "
               f"工具调用 {tool_info.get('total', 0)} 次")

    # ---- 导出 ----
    sid_now = st.session_state.session_id
    if sid_now:
        history = api_get(f"/sessions/{sid_now}/messages", []) or []
        if history:
            md = [f"# 对话导出\n", f"> 导出时间：{datetime.now():%Y-%m-%d %H:%M:%S}\n"]
            for m in history:
                who = "我" if m["role"] == "user" else "AI"
                md.append(f"**{who}**（{m.get('created_at', '')}）\n\n{m['content']}\n\n---\n")
            st.download_button(
                "⬇ 导出对话（Markdown）",
                data="\n".join(md).encode("utf-8"),
                file_name=f"chat_{sid_now}_{datetime.now():%Y%m%d_%H%M}.md",
                mime="text/markdown",
                use_container_width=True,
            )


# ---------------- 主聊天区 ----------------
sid = st.session_state.get("session_id")
msgs = api_get(f"/sessions/{sid}/messages", []) if sid else []


def fmt_time(raw: str) -> str:
    """把 '2026-12-19 21:03:11' 转成微信风格：今天 21:03 / 12月19日 21:03"""
    try:
        dt = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return ""
    if dt.date() == datetime.now().date():
        return f"{dt:%H:%M}"
    return f"{dt:%m月%d日 %H:%M}"


def gap_minutes(a: str, b: str) -> float:
    try:
        return abs((datetime.strptime(b, "%Y-%m-%d %H:%M:%S")
                    - datetime.strptime(a, "%Y-%m-%d %H:%M:%S")).total_seconds()) / 60
    except (TypeError, ValueError):
        return 999


st.markdown("#### LLM Chat Demo")
st.caption("FastAPI + SSE 流式后端 · 创作工具调用闭环 · 长期记忆 · RAG 引用 · Token 成本统计")

tab_chat, tab_tools, tab_sources, tab_memory = st.tabs(
    ["💬 对话", "🛠 工具调用记录", "📚 召回来源", "🧠 长期记忆"]
)

# ---------------- Tab1：对话 ----------------


def render_hits(hits: list, key_prefix: str = "") -> None:
    for i, h in enumerate(hits, 1):
        citation = h.get("citation") or f"《{h['doc_name']}》第{h['chunk_index'] + 1}段"
        st.markdown(f"**[{i}] {citation}**（相关度 {h['score']}）")
        # 用 st.text 而不是 markdown：检索片段里带 # 和 - 会被渲染成标题，撑破布局
        st.text(h["content"][:300])


with tab_chat:
    if not msgs:
        st.markdown(
            '<div class="wx-empty">还没有对话<br>在下面输入内容，开始和 AI 聊天吧</div>',
            unsafe_allow_html=True,
        )

    last_time = ""
    for m in msgs:
        created = m.get("created_at", "")
        if created and (not last_time or gap_minutes(last_time, created) >= 3):
            st.markdown(f'<div class="wx-time">{fmt_time(created)}</div>', unsafe_allow_html=True)
        last_time = created or last_time

        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            meta = st.session_state.get("last_meta") or {}
            matched = (
                m["role"] == "assistant"
                and meta.get("sid") == sid
                and meta.get("content") == m["content"]
            )
            if matched and meta.get("hits"):
                with st.expander(f"📚 参考资料（{len(meta['hits'])} 条）"):
                    render_hits(meta["hits"])
            if matched and meta.get("memories"):
                with st.expander(f"🧠 长期记忆召回（{len(meta['memories'])} 条）"):
                    for mem in meta["memories"]:
                        st.markdown(f"- `{mem['kind']}` {mem['content']}（{mem['score']}）")
            if matched and meta.get("trace"):
                with st.expander(f"🛠 工具调用轨迹（{len(meta['trace'])} 次）"):
                    for i, t in enumerate(meta["trace"], 1):
                        flag = "✅" if t.get("ok") else "❌"
                        dup = "（重复调用已短路）" if t.get("duplicate") else ""
                        st.markdown(
                            f"**{i}. {flag} `{t.get('tool')}`**{dup} "
                            f"参数 `{t.get('args')}` · {t.get('latency_ms')}ms"
                        )
                        st.text(f"返回：{str(t.get('output') or t.get('error'))[:300]}")
            if m.get("tokens"):
                st.caption(f"{m['tokens']} tokens · ¥{m.get('cost', 0):.6f}")
            elif matched and meta.get("usage"):
                st.caption(f"{meta['usage'].get('total_tokens', 0)} tokens · "
                           f"¥{meta['usage'].get('cost_cny', 0):.6f} · "
                           f"重试 {meta['usage'].get('retries', 0)} 次")

# ---------------- Tab2：工具调用记录 ----------------

with tab_tools:
    tstats = api_get("/tools/stats", {}) or {}
    c1, c2, c3 = st.columns(3)
    c1.metric("工具调用总数", tstats.get("total", 0))
    c2.metric("成功率", f"{(tstats.get('success_rate') or 0) * 100:.1f}%")
    c3.metric("平均耗时", f"{tstats.get('avg_latency_ms', 0)} ms")

    if not sid:
        st.caption("先在左侧选一个会话，再回来看它的工具调用记录。")
    else:
        calls = api_get(f"/tools/calls?session_id={sid}&limit=50", []) or []
        if not calls:
            st.caption("本会话还没有工具调用。在左侧打开「启用工具调用」再聊一句试试。")
        for c in calls:
            flag = "✅" if c.get("ok") else "❌"
            st.markdown(
                f"**{flag} `{c['tool']}`** · step {c.get('step', 0)} · "
                f"{c.get('latency_ms', 0)}ms · trace `{c.get('trace_id') or '—'}`"
            )
            st.text(f"参数：{c.get('args')}")
            body = c.get("output") or c.get("error") or ""
            st.text(f"{'返回' if c.get('ok') else '错误'}：{body[:300]}")
            st.divider()

# ---------------- Tab3：召回来源 ----------------

with tab_sources:
    meta = st.session_state.get("last_meta") or {}
    same_session = meta.get("sid") == sid
    hits = meta.get("hits") if same_session else []
    memories = meta.get("memories") if same_session else []

    st.markdown("**知识库召回（RAG）**")
    if hits:
        render_hits(hits)
    else:
        st.caption("最近一轮没有被「自动 RAG」命中（模型仍可能通过 search_knowledge_base 工具"
                   "主动查资料，那种调用记在「工具调用记录」页签里）。")

    st.divider()
    st.markdown("**长期记忆召回**")
    if memories:
        for mem in memories:
            st.markdown(f"- `{mem['kind']}` {mem['content']}（相似度 {mem['score']}）")
    else:
        st.caption("最近一轮没有命中长期记忆。")

    st.divider()
    with st.expander("🔍 手动检索试试"):
        q = st.text_input("检索词", key="manual_q")
        if q and st.button("检索知识库"):
            res = requests.post(f"{API}/rag/search", json={"query": q, "top_k": 4}, timeout=30)
            if res.ok and res.json():
                render_hits(res.json())
            elif res.ok:
                st.caption("没有命中，换个说法试试。")
            else:
                st.error(res.text[:120])

# ---------------- Tab4：长期记忆 ----------------

with tab_memory:
    mem_data = api_get("/memory", {}) or {}
    st.caption(f"向量后端：**{mem_data.get('backend', '未知')}** · 共 {mem_data.get('count', 0)} 条"
               "（跨会话生效，对话时按相似度召回并注入 system prompt）")

    with st.form("add_memory", clear_on_submit=True):
        content = st.text_input("新增记忆", placeholder="例如：我习惯把钩子放前 3 秒，别用长前奏")
        kind = st.selectbox("类型", ["preference", "creation", "fact"])
        if st.form_submit_button("写入长期记忆") and content.strip():
            r = api_post("/memory", {"content": content.strip(), "kind": kind})
            if r.ok:
                st.success("已写入")
                st.rerun()
            else:
                st.error(r.text[:120])

    for item in mem_data.get("items", []):
        c1, c2 = st.columns([6, 1])
        c1.markdown(f"`{item['kind']}` {item['content']}")
        c1.caption(f"#{item['id']} · {item['created_at']}")
        if c2.button("🗑", key=f"delmem_{item['id']}"):
            requests.delete(f"{API}/memory/{item['id']}", timeout=10)
            st.rerun()


# ---------------- 发送 ----------------
prompt = st.chat_input("请输入消息…")
if prompt:
    st.markdown(
        f'<div class="wx-time">{datetime.now():%H:%M}</div>', unsafe_allow_html=True
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = {
        "message": prompt,
        "session_id": sid,
        "role": role,
        "use_rag": use_rag,
        "use_tools": use_tools,
    }

    with st.chat_message("assistant"):
        area = st.empty()
        full, usage, hits, trace, memories = "", {}, [], [], []
        try:
            with requests.post(f"{API}/chat", json={**payload, "stream": True},
                               stream=True, timeout=300) as resp:
                resp.raise_for_status()
                for raw in resp.iter_lines(decode_unicode=True):
                    if not raw or not raw.startswith("data:"):
                        continue
                    try:
                        event = json.loads(raw[5:].strip())
                    except json.JSONDecodeError:
                        continue

                    etype = event.get("type")
                    if etype == "meta":
                        st.session_state.session_id = event["session_id"]
                        st.session_state.trace_id = event.get("trace_id", "")
                    elif etype == "delta":
                        full += event["content"]
                        area.markdown(full + "▌")
                    elif etype == "done":
                        usage = event.get("usage", {})
                        hits = event.get("hits", [])
                        memories = event.get("memories", [])
                        trace = event.get("trace", [])
                        st.session_state.trace_id = event.get("trace_id", "")
                    elif etype == "error":
                        area.empty()
                        st.error(event.get("message", "未知错误"))
        except Exception as exc:
            st.error(f"连接中断：{exc}")

        if full:
            area.markdown(full)

        if hits:
            with st.expander(f"📚 参考资料（{len(hits)} 条）"):
                render_hits(hits)

        if memories:
            with st.expander(f"🧠 长期记忆召回（{len(memories)} 条）"):
                for mem in memories:
                    st.markdown(f"- `{mem['kind']}` {mem['content']}（{mem['score']}）")

        if trace:
            with st.expander(f"🛠 工具调用轨迹（{len(trace)} 次）"):
                for i, t in enumerate(trace, 1):
                    flag = "✅" if t.get("ok") else "❌"
                    dup = "（重复调用已短路）" if t.get("duplicate") else ""
                    st.markdown(f"**{i}. {flag} `{t.get('tool')}`**{dup} "
                                f"参数 `{t.get('args')}` · {t.get('latency_ms')}ms")
                    st.caption(f"返回：{str(t.get('output') or t.get('error'))[:300]}")

        if usage:
            st.caption(
                f"{usage.get('total_tokens', 0)} tokens · ¥{usage.get('cost_cny', 0):.6f}"
                f" · 重试 {usage.get('retries', 0)} 次"
                + (f" · trace {st.session_state.get('trace_id')}"
                   if st.session_state.get("trace_id") else "")
            )

    if full:
        st.session_state.last_meta = {
            "sid": st.session_state.session_id,
            "content": full,
            "hits": hits,
            "memories": memories,
            "trace": trace,
            "usage": usage,
        }
    st.rerun()
