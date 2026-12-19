"""工具调用（Function Calling）：时间、四则运算、知识库检索。

模型自己决定要不要调工具，这里只负责给出工具描述 + 执行 + 把结果回灌。
"""
import ast
import operator
from datetime import datetime

from app.logger import get_logger

log = get_logger("tools")

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前真实的日期、时间与星期。用户问现在几点、今天几号时调用。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式，支持 + - * / // % ** 与括号。用于精确算术，避免口算错误。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "例如 (12+8)*3/7"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "在上传的知识库文档中检索相关段落。用户问文档内容、资料、课件里的知识时必须调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或问题"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 3"},
                },
                "required": ["query"],
            },
        },
    },
]

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("表达式包含不允许的语法")


def calculator(expression: str) -> str:
    try:
        value = _safe_eval(ast.parse(expression, mode="eval").body)
    except Exception as exc:  # 对外只给可读信息
        return f"计算失败：{exc}"
    if isinstance(value, float):
        value = round(value, 10)
    return str(value)


def get_current_time() -> str:
    now = datetime.now()
    return f"{now:%Y-%m-%d %H:%M:%S} 星期{'一二三四五六日'[now.weekday()]}"


def run_tool(name: str, args: dict) -> str:
    log.info("执行工具 %s，参数 %s", name, args)
    try:
        if name == "get_current_time":
            return get_current_time()
        if name == "calculator":
            return calculator(args.get("expression", ""))
        if name == "search_knowledge_base":
            from app.rag import build_context_block, search

            hits = search(args.get("query", ""), top_k=int(args.get("top_k", 3) or 3))
            return build_context_block(hits) or "知识库中没有检索到相关内容"
        return f"未知工具：{name}"
    except Exception as exc:
        log.exception("工具执行异常")
        return f"工具执行出错：{exc}"


async def answer_with_tools(client, messages: list[dict], max_steps: int = 3) -> dict:
    """多步工具调用循环，返回最终答案与调用轨迹（面试可讲的 Agent 最小实现）。"""
    trace: list[dict] = []
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}
    for _ in range(max_steps):
        result = await client.chat(messages, tools=TOOL_SPECS)
        total_usage["prompt_tokens"] += result.usage.prompt_tokens
        total_usage["completion_tokens"] += result.usage.completion_tokens
        if not result.tool_calls:
            return {"content": result.content, "trace": trace, "usage": total_usage}

        messages.append({
            "role": "assistant",
            "content": result.content or None,
            "tool_calls": result.tool_calls,
        })
        import json as _json

        for call in result.tool_calls:
            fn = call.get("function", {})
            try:
                args = _json.loads(fn.get("arguments") or "{}")
            except _json.JSONDecodeError:
                args = {}
            output = run_tool(fn.get("name", ""), args)
            trace.append({"tool": fn.get("name"), "args": args, "output": output[:500]})
            messages.append({
                "role": "tool",
                "tool_call_id": call.get("id"),
                "content": output,
            })
    return {"content": "（工具调用超过最大步数，已停止）", "trace": trace, "usage": total_usage}
