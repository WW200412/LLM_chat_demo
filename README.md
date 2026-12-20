# LLM Chat Demo（v2）

基于 **FastAPI + Streamlit + DeepSeek** 的大模型对话应用：前后端分离，支持 SSE 流式输出、多会话管理、RAG 知识库问答、Function Calling、Token 成本统计，配套 12 个单元测试与 Docker 部署。

## 架构

```
┌──────────────┐   HTTP/SSE   ┌───────────────────────┐   OpenAI 兼容协议  ┌──────────┐
│ Streamlit    │ ───────────► │ FastAPI (uvicorn)     │ ─────────────────► │ DeepSeek │
│ app/ui.py    │ ◄─────────── │ app/main.py           │ ◄───────────────── │ API      │
└──────────────┘   data:{}    └──────────┬────────────┘                    └──────────┘
                                         │
        ┌────────────────────────────────┼─────────────────────────────┐
        ▼                ▼               ▼                 ▼           ▼
   config.py        memory.py        rag.py           tools.py     store.py
   配置校验      滑动窗口+摘要   切分/向量/检索   时间/计算/检索   SQLite 持久化
```

## 目录结构

```
LLM_chat_demo/
├── app/
│   ├── config.py      # pydantic 配置校验（.env → 强类型）
│   ├── logger.py      # 控制台 + 按天切分文件日志
│   ├── llm.py         # 异步客户端：超时/重试/流式/成本统计
│   ├── memory.py      # 上下文：滑动窗口 + 摘要压缩 + 时间注入
│   ├── rag.py         # RAG：切分 → 向量化 → 余弦检索 → 出处拼接
│   ├── tools.py       # Function Calling：时间/计算器/知识库检索
│   ├── store.py       # SQLite：会话、消息、成本、知识块（WAL + RLock）
│   ├── main.py        # FastAPI：SSE 接口、会话、知识库、统计
│   └── ui.py          # Streamlit 前端（只调后端，不直连模型）
├── langgraph_agent/
│   └── agent.py       # LangGraph 最小 Tool Calling Agent（查数据库 + 查文档）
├── tests/
│   ├── test_app.py    # 24 个离线单测（含 /chat 接口层）
│   └── test_agent.py  # 7 个离线单测（图接线、工具只读校验）
├── docs/
│   ├── 面试八股.md      # 按本项目整理的面试问答
│   └── MCP笔记.md       # MCP 官方文档两页速记
├── data/              # 运行时生成：chat.db、向量器、日志（已忽略）
├── Dockerfile
├── 启动.bat            # 一键：后端 + 前端
└── requirements.txt
```

## 快速开始

**方式一：一键启动（推荐）**

双击 `启动.bat`：先拉起 FastAPI（8000），再拉起 Streamlit（8501）并自动打开浏览器。

**方式二：用新版前后端分离**

```powershell
cd D:\总人工\LLM_chat_demo
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# 另开一个窗口
.\.venv\Scripts\python.exe -m streamlit run app\ui.py
```


## 密钥配置

在项目根目录新建 `.env`（`app/config.py` 只读这一个文件）：

```env
DEEPSEEK_KEY=sk-你的密钥
BASE_URL=https://api.deepseek.com
MODEL_NAME=deepseek-chat
```

可选参数：`TEMPERATURE`、`MAX_CONTEXT_TOKENS`、`API_PORT`、`RAG_TOP_K`、`RAG_EMBED`（`tfidf` 默认 / `fastembed` 语义向量）。

## 接口一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查（含密钥是否配置） |
| POST | `/chat` | 统一对话入口：`stream` 决定返回 JSON 还是 SSE |
| POST | `/chat/stream` | 等价于 `/chat` + `stream=true`（兼容旧前端） |
| GET/POST/DELETE | `/sessions`、`/sessions/{id}` | 会话管理 |
| POST | `/rag/upload` | 上传 .txt/.md 入库 |
| POST | `/rag/search` | 检索，返回片段 + 相关度 |
| GET/DELETE | `/rag/docs` | 知识库文档列表/删除 |
| GET | `/stats` | 累计 Token、成本、知识块数 |

### `POST /chat` 请求体

```jsonc
{
  "messages": [                       // 无状态模式：上下文完全由调用方给
    {"role": "system",  "content": "你是简洁的中文助手"},
    {"role": "user",    "content": "用一句话解释依赖注入"}
  ],
  "message": "…",                     // 有状态模式：只传这一条，服务端按 session_id 带历史
  "session_id": 3,                    // 可选，有值时落库；无状态且不传则不建会话
  "stream": false,                    // true → SSE；false → JSON
  "use_rag": false,
  "use_tools": false,
  "role": "通用对话",                  // 通用对话 / 代码助手 / 简历优化助手
  "timeout": 60,                      // 单次尝试超时（秒），0 < timeout ≤ 300
  "max_retries": 2,                   // 超时/网络失败后的额外重试次数，0–3
  "temperature": 0.7
}
```

`messages` 与 `message` 二选一；`messages` 里必须有至少一条 `role=user`。返回：

```jsonc
{
  "content": "…", "session_id": null,
  "usage": {"prompt_tokens": 40, "completion_tokens": 22, "total_tokens": 62, "cost_cny": 0.000083, "retries": 0},
  "hits": [], "trace": [], "model": "deepseek-chat", "stream": false, "latency_ms": 1104
}
```

### 超时与重试（面试重点）

- **单次尝试**用 `asyncio.wait_for(factory(), timeout=body.timeout)` 硬超时，不会一直挂着；
- 只对**超时**和 `LLMError`（网络异常 / 429 / 5xx）重试，最多 `max_retries` 次，退避 `0.8 × 2^n`（上限 8s）；
- **业务错误不重试**（参数错、鉴权错重试也没用），直接抛；
- 每次重试**新建 LLMClient**，避免复用被 cancel 掉的连接池；
- **流式只在「一个字都还没吐出去」时重试**，已经输出过内容再重试会造成用户看到重复文本；
- 异常分层映射：超时 → `504`，上游失败 → `502`，未预期异常 → `500`，参数错 → `422`（自定义 `RequestValidationError` 处理器，把 Pydantic 报错压成一句人话）。

示例：

```powershell
curl.exe -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" `
  -d "{\"message\":\"LRU 和 FIFO 的区别\",\"use_rag\":true}"

# 无状态 + 流式
curl.exe -N -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" `
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"说三句话\"}],\"stream\":true}"
```


## 关键设计

1. **流式**：SSE（`text/event-stream`），前端逐字渲染，首字延迟 ≈ 网络 RTT。
2. **上下文**：滑动窗口按 token 预算从最新往前装；超过 2 倍预算自动生成摘要，避免信息丢失。
3. **RAG**：450 字切分 + 60 字重叠；默认 TF-IDF（字符 n-gram，中文友好、可离线），可切 fastembed 语义向量；回答带「《文档》第 N 段」出处。
4. **工具调用**：最多 3 步循环；计算器用 `ast` 白名单解析，禁用 `eval`。
5. **成本**：tiktoken 计数 + 单价折算，按消息落库，`/stats` 汇总。
6. **健壮性**：429/5xx/超时指数退避重试；4xx 直接回显错误；异常一律以 error 事件返回，不静默。

## 界面（微信风格）

前端刻意做成微信聊天窗：页面灰底、时间分隔条、自己的消息右侧绿色气泡、AI 消息左侧白色气泡 + 方形头像，气泡内标题/代码/正文字号统一收敛，长会话列表独立可滚动。

配套的四个实用按钮：

| 功能 | 说明 |
| --- | --- |
| 🗑 删除当前会话 | 会话与其消息一并删除，删完自动回到空状态 |
| 🗑（知识库文档） | 按文档名删除，同时重建 TF-IDF 索引，避免删完还能检索到 |
| ⬇ 导出对话 | 当前会话导出 Markdown（含角色、时间、token/成本），可直接贴进简历附件 |
| 📚 参考资料 / 🛠 工具调用轨迹 | 折叠展示命中片段（文档名+段落+相关度）与工具名、参数、返回 |

> 实现细节：`st.rerun()` 会按数据库重绘消息，而命中片段与工具轨迹并不落库。因此前端用 `st.session_state.last_meta` 暂存本轮结果，重绘时按「会话 + 内容」匹配回填，刷新后气泡里的折叠区不会丢。

## LangGraph 最小 Tool Calling Agent

`langgraph_agent/agent.py` 用 LangGraph 手写了一张只有两个节点的图（不是 `create_react_agent` 一行糊过去），目的是能讲清 State / Node / Edge：

```powershell
python -m langgraph_agent.agent --graph                      # 打印图结构（Mermaid）
python -m langgraph_agent.agent "数据库里一共有几个会话"        # 走 query_database
python -m langgraph_agent.agent "知识库里 LRU 怎么定义"         # 走 query_docs
```

```
__start__ ──► agent ──(有 tool_calls)──► tools ──┐
                │                                │
                └──(没有 tool_calls)──► __end__   └──► 回到 agent
```

- **State**：`AgentState` = `{messages, tool_steps}`。`messages` 用 `Annotated[..., add_messages]` 做 reducer——新消息**追加**而不是覆盖；`tool_steps` 普通字段，直接覆盖。
- **Node**：两个函数。`agent_node` 把整段对话交给模型，`tools_node` 执行上一条消息里请求的所有工具，各返回「要更新的字段」。
- **Edge**：`START→agent`、`tools→agent` 是固定边；`agent→tools/END` 是条件边，由 `route()` 函数按「最后一条是不是带 tool_calls 的 AIMessage」决定。

两个工具：`query_database`（SQLite 只读，白名单校验 + 自动补 `LIMIT 20`，防注入防全表）、`query_docs`（复用项目的 TF-IDF 知识库检索）。`MAX_STEPS` 兜底，防止模型在工具里无限打转。

## MCP 笔记

`docs/MCP笔记.md`：MCP 的定义、Host/Client/Server 三角色、数据层与传输层、三大 server 原语（Tools/Resources/Prompts）与 client 原语（Sampling/Elicitation/Logging）、`initialize → tools/list → tools/call` 三步交互，以及「MCP 与 Function Calling 是互补而非竞争」的对照。内容按官方 Intro 与 Architecture 两页核对过。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# 31 passed
```

覆盖：文本切分、上下文预算、工具白名单、SQLite CRUD、RAG 检索命中、空密钥报错；`/chat` 参数校验 422、上游错误 502、超时 504、SSE 返回、重试成功与重试耗尽、业务错误不重试；LangGraph 图的单步回答、走工具再回到模型、`MAX_STEPS` 兜底。全部离线，不消耗额度。


## Docker

```powershell
docker build -t llm-chat-demo .
docker run -p 8000:8000 -e DEEPSEEK_KEY=sk-xxx llm-chat-demo
```

## 说明

- `.env`、`data/`、`*.db`、缓存均已 `.gitignore`，密钥不会进仓库。
- 面试准备见 `docs/面试八股.md`（39 问，按本项目代码定位）。
