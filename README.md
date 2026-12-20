# LLM Chat Demo（v3 · 剪映创作 Agent 版）

基于 **FastAPI + Streamlit + DeepSeek** 的大模型 Agent 应用：前后端分离，支持 SSE 流式输出、多会话管理、**创作场景 Function Calling 闭环**、**短期/长期记忆分离**、**带引用的 RAG 知识库**、**trace 链路日志与离线评测**，配套 40 个离线单测与 Docker 部署。

选题对齐「后端开发实习生（创作 Agent）」类岗位：工具调用闭环、记忆系统、RAG 引用、工程化观测，四件事都能在代码里指到具体文件。

## 架构

```
┌──────────────┐   HTTP/SSE   ┌───────────────────────────┐  OpenAI 兼容  ┌──────────┐
│ Streamlit    │ ───────────► │ FastAPI (uvicorn)         │ ───────────► │ DeepSeek │
│ app/ui.py    │ ◄─────────── │ app/main.py               │ ◄─────────── │ API      │
│ 4 个页签     │   data:{}    └────────────┬──────────────┘               └──────────┘
└──────────────┘                           │
        ┌──────────┬──────────┬────────────┼───────────┬──────────┐
        ▼          ▼          ▼            ▼           ▼          ▼
   config.py   memory.py   memory_store  rag.py     tools.py   trace.py
   配置校验   短期上下文    长期记忆      切分/检索   工具闭环   链路日志
              (窗口+摘要)  (FAISS+SQLite) 带引用    校验/限步
                                        └──── store.py（SQLite：会话/消息/知识块/工具调用/记忆）
                                              eval.py（离线+在线评测）
```

## 目录结构

```
LLM_chat_demo/
├── app/
│   ├── config.py       # pydantic 配置校验（.env → 强类型）
│   ├── logger.py       # 控制台 + 按天切分文件日志
│   ├── llm.py          # 异步客户端：超时/重试/流式/成本统计
│   ├── memory.py       # 短期记忆：滑动窗口 + 摘要压缩 + 时间注入
│   ├── memory_store.py # 长期记忆：向量召回（FAISS，缺失降级 numpy）+ 偏好抽取
│   ├── rag.py          # RAG：切分 → 向量化 → 余弦检索 → 带《文档》第 N 段出处
│   ├── tools.py        # Function Calling：5 个创作工具 + 校验 + 调用闭环
│   ├── trace.py        # 请求级 trace：JSONL 落盘，可按 trace_id 回查
│   ├── eval.py         # 评测：检索命中率 / 引用率 / 工具成功率 / 记忆召回率
│   ├── seed_kb.py      # 把 knowledge/ 下的创作资料批量灌进知识库
│   ├── store.py        # SQLite：会话、消息、成本、知识块、工具调用、长期记忆
│   ├── main.py         # FastAPI：对话、会话、知识库、记忆、工具记录、trace、评测
│   └── ui.py           # Streamlit 前端（4 页签：对话 / 工具调用 / 召回来源 / 长期记忆）
├── knowledge/          # 创作参考文档（RAG 语料，也是 read_local_doc 的白名单目录）
│   ├── 文案模板.md
│   ├── 剪辑规范.md
│   └── 剪映创作brief.md
├── eval/golden_qa.json # 8 道标准问题（问题 + 应命中文档 + 关键数字）
├── langgraph_agent/
│   └── agent.py        # LangGraph 最小 Tool Calling Agent（查数据库 + 查文档）
├── tests/
│   ├── test_app.py        # 26 个离线单测（含 /chat 接口层、工具校验、防越权）
│   ├── test_agent.py      # 7 个离线单测（LangGraph 图接线、工具只读校验）
│   └── test_agent_tools.py# 7 个离线单测（工具闭环、长期记忆、trace、评测）
├── docs/
│   ├── 面试八股.md
│   └── MCP笔记.md
├── data/                # 运行时生成：chat.db、向量器、logs/trace-*.jsonl（已忽略）
├── Dockerfile
├── 启动.bat
└── requirements.txt
```

## 快速开始

**方式一：一键启动（推荐）**

双击 `启动.bat`：先拉起 FastAPI（8000），再拉起 Streamlit（8501）并自动打开浏览器。

**方式二：手动**

```powershell
cd D:\总人工\LLM_chat_demo
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# 另开一个窗口
.\.venv\Scripts\python.exe -m streamlit run app\ui.py
```

首次使用请先入知识库（3 个创作文档、6 块）：

```powershell
.\.venv\Scripts\python.exe -m app.seed_kb
```

## 密钥配置

在项目根目录新建 `.env`（`app/config.py` 只读这一个文件）：

```env
DEEPSEEK_KEY=sk-你的密钥
BASE_URL=https://api.deepseek.com
MODEL_NAME=deepseek-chat
```

可选参数：`TEMPERATURE`、`MAX_CONTEXT_TOKENS`、`API_PORT`、`RAG_TOP_K`、`RAG_EMBED`（`tfidf` 默认 / `fastembed` 语义向量）。

## 一、Function Calling 闭环（创作场景）

`app/tools.py` 只有 5 个工具，全部围绕「帮用户写短视频脚本」：

| 工具 | 作用 | 关键约束 |
| --- | --- | --- |
| `read_local_doc(filename)` | 读 `knowledge/` 下的原文 | 只传文件名、`Path().name` 去路径、目录前缀校验，防目录穿越 |
| `count_words(text)` | 统计字数 + 预估口播时长（每秒 4 字） | `text` 必填、空串直接报错 |
| `make_outline(topic,duration,style)` | 按 15/30/60 秒 × 种草/vlog/教程/卡点 出分镜级大纲 | `duration` 枚举 [15,30,60]，`style` 四选一，`additionalProperties=false` |
| `search_knowledge_base(query,top_k)` | 知识库检索（RAG） | `top_k` 限 1–5 |
| `get_current_time()` | 当前时间 | 无参数 |

闭环的四道闸（面试就讲这四点）：

1. **JSON Schema 声明 + 运行时校验**：`validate_args()` 逐个检查必填、类型、枚举、取值范围、多余字段。模型把 `duration` 写成 `"30"` 会被宽容转成 `30`，写成 `45` 直接拒绝——错误信息回灌给模型，让它自己改，而不是抛异常中断。
2. **调用循环 + 最大步数**：`answer_with_tools(..., max_steps=4)`，每轮把 `assistant(tool_calls)` 与 `tool` 结果追加进 messages；步数用完后**强制发一次不带工具的请求收口**，绝不无限循环。
3. **重复调用短路**：以 `工具名 + 排序后的参数 JSON` 为 key 做缓存，命中就直接复用上次结果并提示「勿再调用」，防止模型原地打转烧钱。
4. **异常捕获**：任何工具异常都转成 `ToolResult(ok=False, error=...)` 结构化文本回灌，工具层永不向上抛。

每次调用都会同时写两处：`trace`（JSONL，排查用）与 `tool_calls` 表（界面展示 + 评测统计）。`make_outline` 成功后会**自动写一条长期记忆**「历史创作需求：主题/时长/风格」，下次对话可召回。

实测一轮（真实模型）：

```
用户：按我的风格给我写个 15 秒卡点文案，主题是早八通勤
工具：make_outline(早八通勤,15,卡点) → search_knowledge_base(...) → count_words(73字≈18.2s)
      → count_words(60字=15.0s)   ← 模型自己发现超时，改稿后再核一次
回答：60 字、正好 15 秒，并逐条标注《剪辑规范.md》第 1/2/3 段出处
```

## 二、短期记忆 / 长期记忆分离

| | 短期记忆 `app/memory.py` | 长期记忆 `app/memory_store.py` |
| --- | --- | --- |
| 存什么 | 本次会话的上下文 | 用户稳定偏好 + 历史创作需求 |
| 存哪 | 请求时临时拼装（SQLite 消息表） | SQLite `memories` 表 + 向量索引 |
| 生命周期 | 会话内，靠窗口 + 摘要压缩 | 跨会话，一直有效 |
| 检索方式 | 从最新往前按 token 预算装 | 向量相似度召回 Top3，注入 system prompt |

实现要点：

- **向量后端**：优先 FAISS（`IndexFlatIP` + L2 归一化 = 余弦），没装 `faiss-cpu` 时自动降级为 numpy 矩阵乘，接口不变；文本向量用 TF-IDF 字符 n-gram（纯本地、可离线、中文免分词）。
- **坑**：TF-IDF 词表随语料变化，查询向量必须用**同一份 vectorizer** 做 `transform`，不能对查询单独 `fit`，否则维度对不上直接 assert 失败（本项目踩过并已修正）。
- **偏好抽取**：规则匹配（"我喜欢/我习惯/以后都/不要/别用/记住/我的风格是"），零成本、可测试；每轮用户发言后自动抽取写库，重复内容去重。
- 对话时召回结果拼进 system prompt 的「用户的长期记忆」段，并在返回体 `memories` 字段、界面「召回来源」页签里可见。

```powershell
curl.exe http://127.0.0.1:8000/memory
curl.exe -X POST http://127.0.0.1:8000/memory -H "Content-Type: application/json" `
  -d "{\"content\":\"我习惯把钩子放前 3 秒\",\"kind\":\"preference\"}"
```

实测：库里只有「我喜欢快节奏卡点的剪辑风格」时，问「按我的风格写个 15 秒卡点文案」，回答开头就是「按你的快节奏偏好，用卡点风格生成…」。

## 三、创作 RAG（带引用，降幻觉）

- 语料：`knowledge/文案模板.md`、`剪辑规范.md`、`剪映创作brief.md`（文案结构、字数区间、字幕/切镜/BGM 规范、账号 brief）。
- 切分 450 字 + 60 字重叠；默认 TF-IDF（字符 n-gram 2–3），可选 `RAG_EMBED=fastembed` 换 bge-small-zh 语义向量。
- 检索结果统一格式化成 `[1] 出处《文档名》第 N 段（相关度 x.xx）+ 原文`，system prompt 明确要求「引用知识库内容必须标注《文档名》第 N 段，不许编造规则」。
- 两条入口：`use_rag=true` 由服务端自动检索；或模型自己调 `search_knowledge_base` 工具按需检索（本轮实测就是后者）。

## 四、工程化：trace / 评测 / 界面分区

### 4.1 调用日志与 trace

- 每个请求一个 `trace_id`（uuid4 前 12 位），响应头带 `X-Trace-Id`，返回体也带 `trace_id`。
- 事件按行写 `data/logs/trace-YYYYMMDD.jsonl`：`request.start → rag.search → memory.recall → tool.call…（含参数、耗时、错误、是否重复）→ tools.summary → request.end`。
- 回查：`GET /trace/{trace_id}`。

```jsonc
{"trace_id":"3d740cb84c8a","endpoint":"/chat","events":[
  {"kind":"rag.search","hits":4,"citations":["《文案模板.md》第1段", "..."]},
  {"kind":"memory.recall","hits":1,"items":["我喜欢快节奏卡点的剪辑风格"]},
  {"kind":"tool.call","tool":"make_outline","args":{...},"ok":true,"latency_ms":0},
  {"kind":"tools.summary","steps":1,"ok":2,"total":2,"max_steps_reached":false}]}
```

### 4.2 简单评测

```powershell
.\.venv\Scripts\python.exe -m app.eval          # 离线：不花模型钱
.\.venv\Scripts\python.exe -m app.eval --live   # 在线：真跑 /chat（8 题）
```

**离线（`eval/golden_qa.json` 8 题 + 12 个工具用例 + 2 个记忆用例）实测：**

| 指标 | 数值 | 含义 |
| --- | --- | --- |
| hit@3 | **1.0** | 标准答案文档出现在检索 Top3 的比例 |
| keyword_coverage | **1.0** | 命中块里确实包含该问题的关键数字/词 |
| citation_format | **1.0** | 每条命中都带《文档》第 N 段出处 |
| tool_success_rate | **1.0** | 12 个工具用例（含故意传错参数）结果全部符合预期 |
| memory_recall_rate | **1.0** | 2 条偏好用「不同说法」探测都能召回 |

**在线（8 题，`use_rag+use_tools`）实测：**

| 指标 | 数值 |
| --- | --- |
| citation_rate（回答里出现《…》第 N 段 或 [1]） | **1.0**（8/8） |
| tool_success_rate（真实调用） | **1.0**（4 次调用全成功） |
| 单题延迟 | 1009–2643 ms |

工具侧另有累积统计接口：`GET /tools/stats`（总数 / 成功率 / 平均耗时），界面「工具调用记录」页签直接展示。

### 4.3 界面：4 个页签

| 页签 | 内容 |
| --- | --- |
| 💬 对话 | 微信风气泡；每条回答下方可展开「📚 参考资料 / 🧠 长期记忆召回 / 🛠 工具调用轨迹（含耗时、是否重复短路）」 |
| 🛠 工具调用记录 | 三个指标（总数 / 成功率 / 平均耗时）+ 本会话全部调用明细：工具名、step、耗时、trace_id、参数、返回/错误 |
| 📚 召回来源 | 最近一轮的 RAG 命中（带《文档》第 N 段）与长期记忆召回（带相似度），另有手动检索框 |
| 🧠 长期记忆 | 向量后端与条数、手动新增/删除记忆 |

> 实现细节：检索片段一律用 `st.text` 渲染而不是 `st.caption`——片段里的 `#`、`-` 会被 Markdown 解析成标题，把布局撑破（本项目踩过）。

## 接口一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查（含密钥是否配置） |
| POST | `/chat` | 统一对话入口：`stream` 决定返回 JSON 还是 SSE |
| POST | `/chat/stream` | 等价于 `/chat` + `stream=true`（兼容旧前端） |
| GET/POST/DELETE | `/sessions`、`/sessions/{id}` | 会话管理 |
| POST | `/rag/upload` | 上传 .txt/.md 入库 |
| POST | `/rag/search` | 检索，返回片段 + 相关度 + 出处 |
| GET/DELETE | `/rag/docs` | 知识库文档列表/删除 |
| GET/POST/DELETE | `/memory`、`/memory/{id}` | 长期记忆列表/新增/删除 |
| POST | `/memory/recall` | 记忆召回（相似度排序） |
| GET | `/tools/calls` | 工具调用明细（可按 `session_id` 过滤） |
| GET | `/tools/stats` | 工具调用成功率、平均耗时 |
| GET | `/trace/{trace_id}` | 按 trace_id 回查完整链路 |
| GET | `/eval` | 触发一次离线评测并返回指标 |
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
  "role": "创作助手",                  // 创作助手 / 通用对话 / 代码助手 / 简历优化助手
  "timeout": 60,                      // 单次尝试超时（秒），0 < timeout ≤ 300
  "max_retries": 2,                   // 超时/网络失败后的额外重试次数，0–3
  "temperature": 0.7
}
```

`messages` 与 `message` 二选一；`messages` 里必须有至少一条 `role=user`。返回：

```jsonc
{
  "content": "…", "session_id": 21,
  "usage": {"prompt_tokens": 40, "completion_tokens": 22, "total_tokens": 62, "cost_cny": 0.000083, "retries": 0},
  "hits": [{"doc_name":"文案模板.md","chunk_index":0,"citation":"《文案模板.md》第1段","score":0.1287}],
  "memories": [{"kind":"preference","content":"我喜欢快节奏卡点的剪辑风格","score":0.1925}],
  "trace": [{"step":0,"tool":"make_outline","ok":true,"latency_ms":0,"duplicate":false}],
  "trace_id": "3d740cb84c8a", "model": "deepseek-chat", "stream": false, "latency_ms": 6220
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
  -d "{\"message\":\"15 秒口播文案多少字\",\"use_rag\":true,\"use_tools\":true,\"role\":\"创作助手\"}"
```

## 关键设计

1. **流式**：SSE（`text/event-stream`），前端逐字渲染，首字延迟 ≈ 网络 RTT。
2. **上下文**：滑动窗口按 token 预算从最新往前装；超过 2 倍预算自动生成摘要，避免信息丢失。
3. **RAG**：450 字切分 + 60 字重叠；TF-IDF 字符 n-gram 纯本地可离线；回答带「《文档》第 N 段」出处。
4. **工具调用**：5 个创作工具 + Schema 校验 + 最多 4 步 + 重复短路 + 超限强制收口。
5. **长期记忆**：FAISS 向量召回偏好与历史需求，跨会话注入 system prompt。
6. **可观测**：trace JSONL + `tool_calls` 表 + 离线/在线评测，指标写进本 README。
7. **成本**：tiktoken 计数 + 单价折算，按消息落库，`/stats` 汇总。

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
- **Node / Edge**：`agent_node` 交对话给模型，`tools_node` 执行工具；固定边 `START→agent`、`tools→agent`，条件边 `agent→tools/END` 由 `route()` 按「最后一条是否带 tool_calls」决定。
- 工具：`query_database`（SQLite 只读白名单 + 自动补 `LIMIT 20`）、`query_docs`（复用知识库检索）。`MAX_STEPS` 兜底。
- 与 `app/tools.py` 的关系：LangGraph 版是「图编排的最小示范」，`app/tools.py` 是「真实业务用的闭环实现」（带 Schema 校验、短路、落库、trace）。

## MCP 笔记

`docs/MCP笔记.md`：MCP 的定义、Host/Client/Server 三角色、数据层与传输层、三大 server 原语（Tools/Resources/Prompts）与 client 原语（Sampling/Elicitation/Logging）、`initialize → tools/list → tools/call` 三步交互，以及「MCP 与 Function Calling 是互补而非竞争」的对照。内容按官方 Intro 与 Architecture 两页核对过。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# 40 passed
```

覆盖：
- `test_app.py`（26）：文本切分、上下文预算、工具枚举/多余字段/越界校验、`knowledge/` 防目录穿越、SQLite CRUD、RAG 检索命中、空密钥报错、`/chat` 参数校验 422 / 上游 502 / 超时 504 / SSE、重试成功与耗尽、业务错误不重试、`_prepare` 建会话回归。
- `test_agent.py`（7）：LangGraph 单步回答、走工具再回模型、`MAX_STEPS` 兜底、只读 SQL 拒绝。
- `test_agent_tools.py`（7）：工具闭环（走工具→回答）、最大步数强制收口、重复调用短路、非法参数回灌、长期记忆增删召回与偏好抽取、trace 往返、离线评测指标（hit@3 ≥ 0.75、工具用例 100% 符合预期）。

全部离线，不消耗额度。

## Docker

```powershell
docker build -t llm-chat-demo .
docker run -p 8000:8000 -e DEEPSEEK_KEY=sk-xxx llm-chat-demo
```

## 说明

- `.env`、`data/`、`*.db`、缓存均已 `.gitignore`，密钥不会进仓库。
- 面试准备见 `docs/面试八股.md`。
