"""LLM 客户端：OpenAI 兼容协议，带超时、重试、成本统计、流式输出。"""
import asyncio
import json
from dataclasses import dataclass, field

import httpx
import tiktoken

from app.config import settings
from app.logger import get_logger

log = get_logger("llm")
_ENC = tiktoken.get_encoding("cl100k_base")


class LLMError(RuntimeError):
    """接口调用失败，携带可读信息，供上层直接展示给用户。"""


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_ENC.encode(text))


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retries: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cost_cny(self) -> float:
        return round(
            self.prompt_tokens / 1000 * settings.price_input_per_1k
            + self.completion_tokens / 1000 * settings.price_output_per_1k,
            6,
        )

    def as_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_cny": self.cost_cny,
            "retries": self.retries,
        }


@dataclass
class ChatResult:
    content: str = ""
    tool_calls: list = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


class LLMClient:
    """一个客户端实例复用一个 httpx.AsyncClient，避免每次请求重建连接。"""

    def __init__(self, key: str | None = None, base_url: str | None = None,
                 model: str | None = None) -> None:
        self.key = settings.deepseek_key if key is None else key
        self.base_url = (base_url or settings.base_url).rstrip("/")
        self.model = model or settings.model_name
        self.last_usage = Usage()
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """连接复用：流式响应必须在客户端存活期间读完，所以不能每次请求都关客户端。"""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=settings.request_timeout)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    def _headers(self) -> dict:
        if not self.key:
            raise LLMError("未配置 DEEPSEEK_KEY，请在 web_chat/.env 中填写")
        return {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}

    async def _post(self, payload: dict, stream: bool) -> httpx.Response:
        """统一请求入口：429/5xx/超时自动重试，4xx 直接抛业务错误。"""
        last_err = ""
        for attempt in range(settings.max_retries):
            try:
                client = await self._get_client()
                req = client.build_request(
                    "POST", f"{self.base_url}/chat/completions",
                    headers=self._headers(), json=payload,
                )
                resp = await client.send(req, stream=stream)
                if resp.status_code == 200:
                    return resp
                body = (await resp.aread()).decode("utf-8", "ignore")[:300]
                await resp.aclose()
                last_err = f"HTTP {resp.status_code}: {body}"
                if resp.status_code in (429, 500, 502, 503, 504):
                    log.warning("第 %s 次调用被限流/服务异常，%ss 后重试", attempt + 1, 2 ** attempt)
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise LLMError(last_err)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = f"{type(exc).__name__}: {exc}".strip()
                log.warning("第 %s 次请求网络异常：%s", attempt + 1, last_err)
                await asyncio.sleep(2 ** attempt)
        raise LLMError(f"重试 {settings.max_retries} 次仍失败：{last_err}")

    async def chat(self, messages: list[dict], tools: list[dict] | None = None,
                   temperature: float | None = None, max_tokens: int | None = None) -> ChatResult:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": settings.temperature if temperature is None else temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        if max_tokens:
            payload["max_tokens"] = max_tokens

        resp = await self._post(payload, stream=False)
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage_raw = data.get("usage") or {}
        usage = Usage(
            prompt_tokens=usage_raw.get("prompt_tokens", 0),
            completion_tokens=usage_raw.get("completion_tokens", 0),
        )
        return ChatResult(
            content=msg.get("content") or "",
            tool_calls=msg.get("tool_calls") or [],
            usage=usage,
        )

    async def stream(self, messages: list[dict], temperature: float | None = None):
        """异步流式生成器：逐段 yield 文本，结束后把 usage 写入 self.last_usage。"""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": settings.temperature if temperature is None else temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        resp = await self._post(payload, stream=True)
        usage = Usage()
        text_accum: list[str] = []
        try:
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    u = obj["usage"]
                    usage.prompt_tokens = u.get("prompt_tokens", usage.prompt_tokens)
                    usage.completion_tokens = u.get("completion_tokens", usage.completion_tokens)
                for ch in obj.get("choices") or []:
                    delta = (ch.get("delta") or {}).get("content") or ""
                    if delta:
                        text_accum.append(delta)
                        yield delta
        except httpx.HTTPError as exc:
            raise LLMError(f"流式读取中断：{type(exc).__name__}") from exc
        finally:
            await resp.aclose()
        if not usage.prompt_tokens:
            usage.prompt_tokens = sum(count_tokens(m.get("content", "")) for m in messages)
        if not usage.completion_tokens:
            usage.completion_tokens = count_tokens("".join(text_accum))
        self.last_usage = usage
