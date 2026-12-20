"""FastAPI 服务层：SSE 流式对话、会话管理、知识库、用量统计。"""
import asyncio
import json
import time
from typing import List, Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from app import memory, rag, store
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
    trace: list = Field(default_factory=list)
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


def _prepare(body: ChatRequest) -> tuple[list[dict], Optional[int], dict, list[dict]]:
    """组上下文，返回 (发给模型的 messages, session_id, session, rag 命中)。"""
    hits = rag.search(body.query) if body.use_rag else []
    context_block = rag.build_context_block(hits) if hits else ""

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
        convo = [m for m in raw if m["role"] != "system"]
        if context_block:
            convo[0]["content"] = f"{context_block}\n\n{convo[0]['content']}"
        messages = [{"role": "system", "content": system_prompt}, *convo]
    else:
        messages = memory.build_context(
            ROLE_PROMPTS[body.role],
            [*history, {"role": "user", "content": body.query}],
            summary=session.get("summary"),
            extra_context=context_block,
            max_tokens=settings.max_context_tokens,
            keep_recent=settings.keep_recent_messages,
        )
    return messages, session_id, session, hits


def _persist(session_id: Optional[int], body: ChatRequest, answer: str, usage: dict) -> None:
    """落库。无状态且没传 session_id 时不建会话，避免产生垃圾会话。"""
    if session_id is None:
        return
    if not store.get_messages(session_id):
        store.touch_session(session_id, title=body.query[:20])
    store.add_message(session_id, "user", body.query)
    store.add_message(session_id, "assistant", answer,
                      tokens=usage.get("total_tokens", 0), cost=usage.get("cost_cny", 0.0))


async def _answer(body: ChatRequest) -> dict:
    """非流式完整回答，带超时重试。"""
    messages, session_id, session, hits = _prepare(body)

    if body.use_tools:
        async def call_tools():
            client = LLMClient()
            try:
                return await answer_with_tools(client, [m.copy() for m in messages])
            finally:
                await client.aclose()

        outcome = await _with_retry(call_tools, body, label="tools")
        usage = Usage(
            prompt_tokens=int(outcome["usage"].get("prompt_tokens", 0)),
            completion_tokens=int(outcome["usage"].get("completion_tokens", 0)),
        ).as_dict()
        answer, trace = outcome["content"], outcome.get("trace", [])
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
            "hits": hits, "trace": trace}


def _event(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def _stream(body: ChatRequest):
    """SSE 生成器：meta → delta… → done / error。"""
    messages, session_id, session, hits = _prepare(body)
    yield _event({"type": "meta", "session_id": session_id})
    answer, usage, trace = "", {}, []

    try:
        if body.use_tools:
            async def call_tools():
                client = LLMClient()
                try:
                    return await answer_with_tools(client, [m.copy() for m in messages])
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
    yield _event({"type": "done", "usage": usage, "hits": hits, "trace": trace,
                  "session_id": session_id, "content": answer})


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
async def chat(body: ChatRequest):
    """统一对话入口：`stream=false` 返回 JSON，`stream=true` 返回 SSE。"""
    started = time.perf_counter()

    if body.stream:
        return StreamingResponse(
            _stream(body),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                     "Connection": "keep-alive"},
        )

    try:
        data = await _answer(body)
    except UpstreamTimeout as exc:
        raise HTTPException(504, str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(502, f"上游模型调用失败：{exc}") from exc
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("chat 未预期异常")
        raise HTTPException(500, f"服务内部错误：{type(exc).__name__}") from exc

    return ChatResponse(
        **data,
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
