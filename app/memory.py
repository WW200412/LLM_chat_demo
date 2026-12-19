"""上下文管理：滑动窗口 + 摘要压缩，替代「超长就硬砍」的做法。"""
from datetime import datetime

from app.llm import count_tokens


def time_context() -> str:
    now = datetime.now()
    weekday = "一二三四五六日"[now.weekday()]
    return (
        f"当前真实时间：{now:%Y-%m-%d %H:%M:%S}，星期{weekday}（北京时间 UTC+8）。"
        "用户问时间/日期/星期时直接以此为准回答，不要说无法获取实时时间。"
    )


def build_context(
    system_prompt: str,
    messages: list[dict],
    summary: str | None = None,
    extra_context: str | None = None,
    max_tokens: int = 2000,
    keep_recent: int = 6,
) -> list[dict]:
    """拼装最终发给模型的 messages。

    - system：角色提示词 + 时间 + 历史摘要 + RAG 检索片段
    - 历史：从最新往前装，装到 token 预算用完为止（滑动窗口）
    """
    sys_parts = [p for p in [system_prompt.strip(), time_context()] if p]
    if summary:
        sys_parts.append(f"以下是更早对话的摘要，供你参考：\n{summary}")
    if extra_context:
        sys_parts.append(f"以下是知识库检索到的参考资料，请优先依据它回答并标注出处：\n{extra_context}")
    system_content = "\n\n".join(sys_parts)

    budget = max_tokens - count_tokens(system_content)
    picked: list[dict] = []
    for msg in reversed(messages):
        cost = count_tokens(msg.get("content", "")) + 4  # 4 为角色标记的粗略开销
        if budget - cost < 0 and len(picked) >= keep_recent:
            break
        if budget - cost < 0 and picked:
            break
        picked.insert(0, {"role": msg["role"], "content": msg.get("content", "")})
        budget -= cost

    return [{"role": "system", "content": system_content}, *picked]


def estimate_tokens(messages: list[dict]) -> int:
    return sum(count_tokens(m.get("content", "")) for m in messages)


def needs_summary(messages: list[dict], threshold: int) -> bool:
    return estimate_tokens(messages) > threshold


async def summarize_history(client, messages: list[dict], max_chars: int = 300) -> str:
    """把较早的对话压成一段摘要，保留关键事实，控制成本。"""
    if not messages:
        return ""
    dialog = "\n".join(f"{m['role']}: {m.get('content', '')[:500]}" for m in messages)
    prompt = [
        {"role": "system", "content": "你是对话压缩助手，只输出摘要正文，不要客套。"},
        {
            "role": "user",
            "content": (
                f"请把下面这段对话压缩成不超过 {max_chars} 字的摘要，"
                "保留用户身份、已确认的事实、待办事项和结论：\n\n" + dialog
            ),
        },
    ]
    result = await client.chat(prompt, temperature=0.2, max_tokens=400)
    return result.content.strip()[:max_chars]
