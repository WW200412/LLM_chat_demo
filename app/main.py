"""FastAPI 服务层：SSE 流式对话、会话管理、知识库、用量统计。"""
import json
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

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


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    session_id: Optional[int] = None
    role: str = "通用对话"
    use_rag: bool = False
    use_tools: bool = False


class SessionIn(BaseModel):
    title: str = "新对话"


class RagQueryIn(BaseModel):
    query: str
    top_k: int = 4


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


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


@app.post("/chat")
async def chat(body: ChatIn) -> dict:
    """非流式版本，方便单测和脚本调用。"""
    result = {"content": "", "session_id": None, "usage": {}, "hits": []}
    async for event in _chat_events(body):
        if event["type"] == "delta":
            result["content"] += event["content"]
        elif event["type"] == "meta":
            result["session_id"] = event["session_id"]
        elif event["type"] == "done":
            result["usage"] = event.get("usage", {})
            result["hits"] = event.get("hits", [])
        elif event["type"] == "error":
            raise HTTPException(502, event["message"])
    return result


@app.post("/chat/stream")
async def chat_stream(body: ChatIn) -> StreamingResponse:
    async def gen():
        async for event in _chat_events(body):
            yield _sse(event)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def _chat_events(body: ChatIn):
    client = LLMClient()
    session_id = store.ensure_session(body.session_id)
    yield {"type": "meta", "session_id": session_id}

    history = store.get_messages(session_id)
    session = store.get_session(session_id) or {}

    hits = rag.search(body.message) if body.use_rag else []
    context_block = rag.build_context_block(hits) if hits else ""
    messages = memory.build_context(
        ROLE_PROMPTS.get(body.role, ROLE_PROMPTS["通用对话"]),
        [*history, {"role": "user", "content": body.message}],
        summary=session.get("summary"),
        extra_context=context_block,
        max_tokens=settings.max_context_tokens,
        keep_recent=settings.keep_recent_messages,
    )
    store.add_message(session_id, "user", body.message)
    if not history:  # 首轮：用首条消息当会话标题
        store.touch_session(session_id, title=body.message[:20])

    answer, usage, trace = "", {}, []
    try:
        if body.use_tools:
            outcome = await answer_with_tools(client, messages)
            answer = outcome["content"]
            usage = Usage(
                prompt_tokens=int(outcome["usage"].get("prompt_tokens", 0)),
                completion_tokens=int(outcome["usage"].get("completion_tokens", 0)),
            ).as_dict()
            trace = outcome.get("trace", [])
            yield {"type": "delta", "content": answer}
        else:
            async for piece in client.stream(messages):
                answer += piece
                yield {"type": "delta", "content": piece}
            usage = client.last_usage.as_dict() if hasattr(client, "last_usage") else {}
    except LLMError as exc:
        log.warning("调用失败：%s", exc)
        yield {"type": "error", "message": str(exc)}
        await client.aclose()
        return
    except Exception as exc:  # 兜底，绝不静默
        log.exception("未预期异常")
        yield {"type": "error", "message": f"服务异常：{exc or type(exc).__name__}"}
        await client.aclose()
        return

    cost = usage.get("cost_cny", 0.0)
    store.add_message(session_id, "assistant", answer,
                      tokens=usage.get("total_tokens", 0), cost=cost)
    await _maybe_summarize(client, session_id)
    await client.aclose()
    yield {"type": "done", "usage": usage, "hits": hits, "trace": trace,
           "session_id": session_id, "content": answer}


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
