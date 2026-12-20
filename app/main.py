"""FastAPI 服务层：SSE 流式对话、会话管理、知识库、用量统计。"""
import asyncio
import json
import time
from typing import List, Literal, Optional

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from app import memory, memory_store, rag, store, trace as tracing
from app.config import settings
from app.llm import LLMClient, LLMError, Usage
from app.logger import get_logger
from app.tools import answer_with_tools

log = get_logger("api")
app = FastAPI(title="LLM Chat Demo API", version="2.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)
store.init_db()

ROLE_PROMPTS = {
    "创作助手": (
        "你是剪映/CapCut 的创作助手，帮用户写短视频脚本、文案和分镜。"
        "需要结构时先调用 make_outline 拿骨架，需要核对资料时调用 search_knowledge_base，"
        "引用知识库内容必须标注《文档名》第 N 段，不要编造没有依据的规则。"
    ),
    "通用对话": "你是一个严谨、乐于助人的中文 AI 助手，回答简洁准确。",
    "代码助手": "你是专业 Python 开发助手，回答简洁，直接给可运行代码并说明关键点。",
    "简历优化助手": "你是求职简历优化顾问，帮用户把经历改写成量化、可验证的简历条目。",
}


class Message(BaseModel):
    """单条对话消息，和 OpenAI 的 message 结构一致。"""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    """`/chat` 的请求体。

    两种用法：
    1. 传 `messages`（无状态，上下文由调用方自己拼，最接近 OpenAI 官方接口形态）；
    2. 只传 `message`（有状态，服务端按 session_id 自动带出历史、做摘要压缩）。
    """

    messages: Optional[List[Message]] = None
    message: Optional[str] = Field(default=None, max_length=8000)  # 兼容旧调用
    stream: bool = False
    session_id: Optional[int] = None
    role: str = "通用对话"
    use_rag: bool = False
    use_tools: bool = False
    timeout: float = Field(default=60.0, gt=0, le=300, description="单次尝试的超时秒数")
    max_retries: int = Field(default=2, ge=0, le=3, description="超时/网络失败后的额外重试次数")
    temperature: Optional[float] = Field(default=None, ge=0, le=2)

    @model_validator(mode="after")
    def _validate(self) -> "ChatRequest":
        if self.messages:
            if not any(m.role == "user" for m in self.messages):
                raise ValueError("messages 里至少要有 1 条 role=user 的消息")
        elif not (self.message or "").strip():
            raise ValueError("请提供 messages 数组，或旧版字段 message（二选一）")
        if self.role not in ROLE_PROMPTS:
            raise ValueError(f"role 只能是：{'、'.join(ROLE_PROMPTS)}")
        return self

    @property
    def stateless(self) -> bool:
        return bool(self.messages)

    @property
    def query(self) -> str:
        """本轮用户输入：无状态取最后一条 user，有状态取 message。"""
        if self.messages:
            return [m.content for m in self.messages if m.role == "user"][-1]
        return self.message or ""


class ChatResponse(BaseModel):
    content: str
    session_id: Optional[int] = None
    usage: dict = Field(default_factory=dict)
    hits: list = Field(default_factory=list)
    memories: list = Field(default_factory=list)
    trace: list = Field(default_factory=list)
    trace_id: str = ""
    model: str = ""
    stream: bool = False
    latency_ms: int = 0


# 兼容：旧版前端/单测仍传 {message, use_rag, ...}
ChatIn = ChatRequest


class SessionIn(BaseModel):
    title: str = "新对话"


class RagQueryIn(BaseModel):
    query: str
    top_k: int = 4


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "key_configured": settings.has_key, "model": settings.model_name}


@app.get("/stats")
def stats() -> dict:
    return store.stats()


@app.get("/sessions")
def sessions() -> List[dict]:
    return store.list_sessions()


@app.post("/sessions")
def create_session(body: SessionIn) -> dict:
    sid = store.create_session(body.title)
    return {"session_id": sid}


@app.delete("/sessions/{session_id}")
def remove_session(session_id: int) -> dict:
    store.delete_session(session_id)
    return {"deleted": session_id}


@app.get("/sessions/{session_id}/messages")
def session_messages(session_id: int) -> List[dict]:
    return store.get_messages(session_id)


@app.post("/rag/upload")
async def rag_upload(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    name = file.filename or "unknown.txt"
    if name.lower().endswith(".pdf"):
        raise HTTPException(400, "PDF 需先安装 pypdf 并解压为文本，当前请上传 .txt/.md")
    for enc in ("utf-8", "gbk", "utf-16"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            text = ""
    if not text.strip():
        raise HTTPException(400, "文件为空或编码不支持（请用 UTF-8 保存）")
    return rag.ingest(name, text)


@app.get("/rag/docs")
def rag_docs() -> List[dict]:
    return rag.list_docs()


@app.delete("/rag/docs/{doc_name}")
def rag_delete(doc_name: str) -> dict:
    return {"deleted_rows": rag.delete_doc(doc_name)}


@app.post("/rag/search")
def rag_search(body: RagQueryIn) -> List[dict]:
    return rag.search(body.query, top_k=body.top_k)


# ---------------- 长期记忆 ----------------

class MemoryIn(BaseModel):
    content: str = Field(min_length=4, max_length=200)
    kind: Literal["preference", "creation", "fact"] = "preference"
    session_id: Optional[int] = None


@app.get("/memory")
def memory_list() -> dict:
    return {
        "backend": memory_store.backend(),
        "count": memory_store.count(),
        "items": store.list_memories(limit=100),
    }


@app.post("/memory")
def memory_add(body: MemoryIn) -> dict:
    mid = memory_store.add(body.content, kind=body.kind, session_id=body.session_id)
    if mid is None:
        return {"created": False, "reason": "内容太短或已存在"}
    return {"created": True, "id": mid}


@app.delete("/memory/{memory_id}")
def memory_delete(memory_id: int) -> dict:
    return {"deleted": store.delete_memory(memory_id)}


@app.post("/memory/recall")
def memory_recall(body: RagQueryIn) -> List[dict]:
    return memory_store.recall(body.query, top_k=body.top_k)


# ---------------- 工具调用记录 / trace / 评测 ----------------

@app.get("/tools/calls")
def tools_calls(session_id: Optional[int] = None, limit: int = 50) -> List[dict]:
    return store.list_tool_calls(session_id=session_id, limit=limit)


@app.get("/tools/stats")
def tools_stats() -> dict:
    return store.tool_stats()


@app.get("/trace/{trace_id}")
def get_trace(trace_id: str) -> dict:
    item = tracing.load(trace_id)
    if not item:
        raise HTTPException(404, f"没有找到 trace {trace_id}（只保留本地 JSONL 日志中的记录）")
    return item


@app.get("/eval")
def run_eval() -> dict:
    from app.eval import run_offline

    return run_offline()


# ---------------- 对话：超时 + 重试 + 异常分层 ----------------


class UpstreamTimeout(RuntimeError):
    """上游在超时预算内没有返回，映射为 504。"""


async def _with_retry(factory, body: ChatRequest, label: str = "chat"):
    """执行一次可能失败的异步调用：单次超时 + 指数退避重试。

    - 只重试「超时」和「LLMError（网络/限流/5xx）」；
    - 4xx 参数类错误由 LLMError 之外的地方直接抛出，不浪费重试；
    - 每次重试都新建客户端，避免复用被 cancel 掉的连接。
    """
    last: Optional[BaseException] = None
    for attempt in range(body.max_retries + 1):
        try:
            return await asyncio.wait_for(factory(), timeout=body.timeout)
        except (asyncio.TimeoutError, LLMError) as exc:
            last = exc
            if attempt >= body.max_retries:
                break
            delay = min(0.8 * (2 ** attempt), 8.0)
            log.warning("%s 第 %s 次失败（%s），%.1fs 后重试",
                        label, attempt + 1, exc or "timeout", delay)
            await asyncio.sleep(delay)
    if isinstance(last, asyncio.TimeoutError):
        raise UpstreamTimeout(f"上游 {body.timeout}s 内未响应，已重试 {body.max_retries} 次")
    raise last  # type: ignore[misc]


def _prepare(body: ChatRequest, tr: tracing.Trace | None = None
             ) -> tuple[list[dict], Optional[int], dict, list[dict], list[dict]]:
    """组上下文，返回 (messages, session_id, session, rag 命中, 长期记忆命中)。"""
    hits = rag.search(body.query) if body.use_rag else []
    mem_hits = memory_store.recall(body.query, top_k=3)
    if tr:
        tr.add("rag.search", enabled=body.use_rag, hits=len(hits),
               citations=[h.get("citation") for h in hits])
        tr.add("memory.recall", hits=len(mem_hits),
               items=[h["content"][:40] for h in mem_hits])

    parts = []
    context_block = rag.build_context_block(hits) if hits else ""
    if context_block:
        parts.append(f"【知识库检索结果】回答时优先依据下列内容，并用《文档名》第N段标注出处：\n{context_block}")
    mem_block = memory_store.build_block(mem_hits)
    if mem_block:
        parts.append(f"【用户的长期记忆（跨会话偏好/历史需求）】参考但不要机械复述：\n{mem_block}")
    extra_context = "\n\n".join(parts)

    session_id, session, history = body.session_id, {}, []
    # 有状态模式（只传 message）必须保证有会话：不传就新建，否则消息无处落库
    if session_id is not None or not body.stateless:
        session_id = store.ensure_session(session_id)
        session = store.get_session(session_id) or {}
        history = store.get_messages(session_id)

    if body.stateless:
        # 无状态模式：上下文完全由调用方给，服务端不叠加历史
        raw = [m.model_dump() for m in body.messages]
        system_prompt = next(
            (m["content"] for m in raw if m["role"] == "system"),
            ROLE_PROMPTS[body.role],
        )
        if extra_context:
            system_prompt = f"{system_prompt}\n\n{extra_context}"
        convo = [m for m in raw if m["role"] != "system"]
        messages = [{"role": "system", "content": system_prompt}, *convo]
    else:
        messages = memory.build_context(
            ROLE_PROMPTS[body.role],
            [*history, {"role": "user", "content": body.query}],
            summary=session.get("summary"),
            extra_context=extra_context,
            max_tokens=settings.max_context_tokens,
            keep_recent=settings.keep_recent_messages,
        )
    return messages, session_id, session, hits, mem_hits


def _tool_tracer(session_id: Optional[int], tr: tracing.Trace | None):
    """把每次工具调用同时写进 trace（排查链路）和 tool_calls 表（界面展示/评测）。"""
    def _on_trace(result) -> None:
        if tr:
            tr.add("tool.call", tool=result.tool, args=result.args, ok=result.ok,
                   latency_ms=result.latency_ms, error=result.error,
                   duplicate=result.duplicate)
        store.add_tool_call(
            session_id=session_id,
            trace_id=tr.id if tr else "",
            step=result.step, tool=result.tool, args=result.args, ok=result.ok,
            output=result.output, error=result.error, latency_ms=result.latency_ms,
        )
        if result.ok and result.tool == "make_outline":
            args = result.args
            memory_store.remember_creation_need(
                topic=str(args.get("topic", "")),
                duration=int(args.get("duration", 0) or 0),
                style=str(args.get("style", "")),
                session_id=session_id,
            )
    return _on_trace


def _persist(session_id: Optional[int], body: ChatRequest, answer: str, usage: dict) -> None:
    """落库。无状态且没传 session_id 时不建会话，避免产生垃圾会话。"""
    if session_id is None:
        return
    if not store.get_messages(session_id):
        store.touch_session(session_id, title=body.query[:20])
    store.add_message(session_id, "user", body.query)
    store.add_message(session_id, "assistant", answer,
                      tokens=usage.get("total_tokens", 0), cost=usage.get("cost_cny", 0.0))
    # 长期记忆：从用户原话里抽偏好（规则匹配，零成本）
    written = memory_store.remember_from_user_text(body.query, session_id)
    if written:
        log.info("本轮写入长期记忆 %s 条：%s", len(written), written)


async def _answer(body: ChatRequest, tr: tracing.Trace | None = None) -> dict:
    """非流式完整回答，带超时重试。"""
    messages, session_id, session, hits, mem_hits = _prepare(body, tr)

    if body.use_tools:
        on_trace = _tool_tracer(session_id, tr)

        async def call_tools():
            client = LLMClient()
            try:
                return await answer_with_tools(client, [m.copy() for m in messages],
                                               on_trace=on_trace)
            finally:
                await client.aclose()

        outcome = await _with_retry(call_tools, body, label="tools")
        usage = Usage(
            prompt_tokens=int(outcome["usage"].get("prompt_tokens", 0)),
            completion_tokens=int(outcome["usage"].get("completion_tokens", 0)),
        ).as_dict()
        answer, trace = outcome["content"], outcome.get("trace", [])
        if tr:
            tr.add("tools.summary", steps=outcome.get("steps"), ok=outcome.get("tool_ok"),
                   total=outcome.get("tool_total"),
                   max_steps_reached=outcome.get("max_steps_reached", False))
    else:
        async def call_llm():
            client = LLMClient()
            try:
                result = await client.chat(messages, temperature=body.temperature)
                return result.content, result.usage.as_dict()
            finally:
                await client.aclose()

        answer, usage = await _with_retry(call_llm, body, label="chat")
        trace = []

    _persist(session_id, body, answer, usage)
    if session_id is not None:
        client = LLMClient()
        try:
            await _maybe_summarize(client, session_id)
        finally:
            await client.aclose()
    return {"content": answer, "session_id": session_id, "usage": usage,
            "hits": hits, "memories": mem_hits, "trace": trace}


def _event(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def _stream(body: ChatRequest, tr: tracing.Trace | None = None):
    """SSE 生成器：meta → delta… → done / error。"""
    messages, session_id, session, hits, mem_hits = _prepare(body, tr)
    yield _event({"type": "meta", "session_id": session_id,
                  "trace_id": tr.id if tr else ""})
    answer, usage, trace = "", {}, []

    try:
        if body.use_tools:
            on_trace = _tool_tracer(session_id, tr)

            async def call_tools():
                client = LLMClient()
                try:
                    return await answer_with_tools(client, [m.copy() for m in messages],
                                                   on_trace=on_trace)
                finally:
                    await client.aclose()

            outcome = await _with_retry(call_tools, body, label="tools-stream")
            answer = outcome["content"]
            trace = outcome.get("trace", [])
            usage = Usage(
                prompt_tokens=int(outcome["usage"].get("prompt_tokens", 0)),
                completion_tokens=int(outcome["usage"].get("completion_tokens", 0)),
            ).as_dict()
            yield _event({"type": "delta", "content": answer})
        else:
            # 只在「一个字都还没输出」时重试，避免用户看到重复内容
            last: Optional[BaseException] = None
            client = gen = None
            first = ""
            for attempt in range(body.max_retries + 1):
                client = LLMClient()
                gen = client.stream(messages, temperature=body.temperature)
                try:
                    first = await asyncio.wait_for(gen.__anext__(), timeout=body.timeout)
                    break
                except StopAsyncIteration:
                    first = ""
                    break
                except (asyncio.TimeoutError, LLMError) as exc:
                    last = exc
                    await client.aclose()
                    client = gen = None
                    if attempt >= body.max_retries:
                        break
                    delay = min(0.8 * (2 ** attempt), 8.0)
                    log.warning("stream 首包第 %s 次失败（%s），%.1fs 后重试",
                                attempt + 1, exc or "timeout", delay)
                    await asyncio.sleep(delay)

            if client is None:
                if isinstance(last, asyncio.TimeoutError):
                    raise UpstreamTimeout(f"上游 {body.timeout}s 内未响应，已重试 {body.max_retries} 次")
                raise last  # type: ignore[misc]

            try:
                if first:
                    answer = first
                    yield _event({"type": "delta", "content": first})
                async for piece in gen:
                    answer += piece
                    yield _event({"type": "delta", "content": piece})
                usage = client.last_usage.as_dict()
            finally:
                await gen.aclose()
                await client.aclose()
    except UpstreamTimeout as exc:
        yield _event({"type": "error", "code": 504, "message": str(exc)})
        return
    except LLMError as exc:
        log.warning("调用失败：%s", exc)
        yield _event({"type": "error", "code": 502, "message": str(exc)})
        return
    except Exception as exc:
        log.exception("未预期异常")
        yield _event({"type": "error", "code": 500, "message": f"服务异常：{exc or type(exc).__name__}"})
        return

    _persist(session_id, body, answer, usage)
    yield _event({"type": "done", "usage": usage, "hits": hits, "memories": mem_hits,
                  "trace": trace, "session_id": session_id, "content": answer,
                  "trace_id": tr.id if tr else ""})


@app.exception_handler(RequestValidationError)
async def _on_validation_error(request, exc: RequestValidationError) -> JSONResponse:
    """把 Pydantic 的报错压成一句人话，前端不用再猜。"""
    fields = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ()) if x != "body")
        fields.append(f"{loc or 'body'}：{err.get('msg', '参数不合法')}")
    return JSONResponse(
        status_code=422,
        content={"error": "参数校验失败", "detail": fields},
    )


@app.exception_handler(HTTPException)
async def _on_http_error(request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code,
                        content={"error": exc.detail, "status_code": exc.status_code})


@app.post("/chat", response_model=None)
async def chat(body: ChatRequest, response: Response):
    """统一对话入口：`stream=false` 返回 JSON，`stream=true` 返回 SSE。"""
    started = time.perf_counter()
    tr = tracing.start("/chat")

    if body.stream:
        response.headers["X-Trace-Id"] = tr.id
        return StreamingResponse(
            _stream(body, tr),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                     "X-Trace-Id": tr.id, "Connection": "keep-alive"},
        )

    try:
        data = await _answer(body, tr)
    except UpstreamTimeout as exc:
        raise HTTPException(504, str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(502, f"上游模型调用失败：{exc}") from exc
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("chat 未预期异常")
        raise HTTPException(500, f"服务内部错误：{type(exc).__name__}") from exc
    finally:
        tracing.finish(tr)

    response.headers["X-Trace-Id"] = tr.id
    return ChatResponse(
        **data,
        trace_id=tr.id,
        model=settings.model_name,
        stream=False,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )


@app.post("/chat/stream")
async def chat_stream(body: ChatRequest):
    """兼容旧前端：等价于 `POST /chat` 且 `stream=true`。"""
    return await chat(body.model_copy(update={"stream": True}))



async def _maybe_summarize(client, session_id: int) -> None:
    """对话超过两倍上下文预算时，把较早一半压成摘要写回会话。"""
    try:
        msgs = store.get_messages(session_id)
        if len(msgs) < settings.keep_recent_messages * 2:
            return
        if memory.estimate_tokens(msgs) <= settings.max_context_tokens * 2:
            return
        cut = len(msgs) // 2
        summary = await memory.summarize_history(client, msgs[:cut])
        if summary:
            store.set_summary(session_id, summary)
            log.info("会话 %s 已生成摘要（%s 字）", session_id, len(summary))
    except Exception:
        log.exception("摘要失败（不影响主流程）")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=settings.api_host, port=settings.api_port, reload=False)
