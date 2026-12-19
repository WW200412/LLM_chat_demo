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
├── tests/test_app.py  # 12 个离线单测
├── web_chat/          # v1 单文件版（保留可运行）+ .env + .env.example
├── docs/面试八股.md    # 按本项目整理的面试问答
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

**方式三：v1 单文件版（最轻，只要 Streamlit，端口 8502）**

双击 `web_chat\启动旧版.bat`，浏览器访问 `http://localhost:8502`；或手动 `streamlit run web_chat\web_chat.py --server.port 8502`。

## 密钥配置

编辑 `web_chat\.env`（`app/config.py` 会自动读取该文件与根目录 `.env`）：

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
| POST | `/chat/stream` | SSE 流式对话，事件：meta / delta / done / error |
| POST | `/chat` | 非流式对话（脚本、单测用） |
| GET/POST/DELETE | `/sessions`、`/sessions/{id}` | 会话管理 |
| POST | `/rag/upload` | 上传 .txt/.md 入库 |
| POST | `/rag/search` | 检索，返回片段 + 相关度 |
| GET/DELETE | `/rag/docs` | 知识库文档列表/删除 |
| GET | `/stats` | 累计 Token、成本、知识块数 |

示例：

```powershell
curl.exe -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" `
  -d "{\"message\":\"LRU 和 FIFO 的区别\",\"use_rag\":true}"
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

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# 12 passed
```

覆盖切分、上下文预算、工具白名单、SQLite CRUD、RAG 检索命中、空密钥报错，全程离线不消耗额度。

## Docker

```powershell
docker build -t llm-chat-demo .
docker run -p 8000:8000 -e DEEPSEEK_KEY=sk-xxx llm-chat-demo
```

## 说明

- `.env`、`data/`、`*.db`、缓存均已 `.gitignore`，密钥不会进仓库。
- 面试准备见 `docs/面试八股.md`（39 问，按本项目代码定位）。
