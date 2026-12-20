"""Function Calling 工具层（剪映创作场景）。

工具不是越多越好，这里只放 5 个「创作助手真的会用到」的：

1. `read_local_doc`        读取 knowledge/ 目录下的创作参考文档（文案模板、剪辑规范）
2. `count_words`           统计字数、预估口播时长（按每秒 4 字）
3. `make_outline`          按 时长 + 风格 生成分镜级文案大纲（结构化模板，不花模型钱）
4. `search_knowledge_base` 知识库检索（RAG），返回带《文档》第 N 段出处
5. `get_current_time`      当前时间

工程上守住四件事（面试就讲这四点）：
- **JSON Schema 声明 + 运行时校验**：必填、类型、枚举、取值范围、禁止多余字段；
- **调用循环 + 最大步数**：最多 4 步，超了强制让模型不带工具收口，绝不死循环；
- **重复调用短路**：(工具名 + 参数) 完全相同的调用直接复用上次结果；
- **异常捕获**：任何工具异常都变成结构化错误文本回灌给模型，让模型自己改参数重试。
"""
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from app.config import PROJECT_ROOT
from app.logger import get_logger

log = get_logger("tools")

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"

# ---------------- 工具声明（JSON Schema） ----------------

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "read_local_doc",
            "description": (
                "读取本地创作参考文档的全文。只能读 knowledge/ 目录下的文件，"
                "例如 文案模板.md、剪辑规范.md。需要原文细节时用它。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "文件名，如 文案模板.md；只能传文件名，不能带路径",
                    }
                },
                "required": ["filename"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_words",
            "description": (
                "统计文案字数，并预估口播时长（中文按每秒 4 字估算）。"
                "用户问「这段多少字 / 够不够 30 秒」时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "要统计的文案正文"}
                },
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "make_outline",
            "description": (
                "按视频时长和内容风格生成一份文案大纲（分镜级），"
                "用户要「写脚本 / 出大纲 / 结构怎么排」时先调用它拿骨架。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "视频主题，如 平价通勤穿搭"},
                    "duration": {
                        "type": "integer",
                        "description": "视频时长（秒）",
                        "enum": [15, 30, 60],
                    },
                    "style": {
                        "type": "string",
                        "description": "内容风格",
                        "enum": ["种草", "vlog", "教程", "卡点"],
                    },
                },
                "required": ["topic", "duration", "style"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "在知识库（文案模板、剪辑规范等创作资料）中检索相关段落，"
                "返回带《文档》第 N 段出处。引用资料前必须先调用它。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或问题"},
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数，1-5，默认 3",
                        "minimum": 1,
                        "maximum": 5,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期、时间与星期。用户问今天几号、现在几点时调用。",
            "parameters": {
                "type": "object", "properties": {}, "required": [],
                "additionalProperties": False,
            },
        },
    },
]

_SPEC_MAP = {s["function"]["name"]: s["function"] for s in TOOL_SPECS}
_TYPE_MAP = {"string": str, "integer": int, "number": (int, float), "boolean": bool}

# 大纲模板：15s 钩子—卖点—收口；30s 加场景；60s 加对比
_OUTLINE_TEMPLATES = {
    15: [
        ("0-3s 钩子", "用一句反常识或强对比抓住注意力，画面先给结果特写"),
        ("3-10s 核心卖点", "只讲 1 个最硬的点，配 2 个镜头切换，字幕压关键词"),
        ("10-15s 收口", "一句行动指令 + 账号名/话题标签"),
    ],
    30: [
        ("0-3s 钩子", "痛点提问式开场，画面直接给「前后对比」"),
        ("3-12s 场景铺陈", "交代使用场景，出现 2-3 个细节镜头，节奏 2 秒一切"),
        ("12-24s 价值证明", "核心卖点 + 一个可验证的细节（数字/效果/对比）"),
        ("24-30s 收口", "一句总结 + 引导互动，结尾留 1 秒定格"),
    ],
    60: [
        ("0-5s 钩子", "强反差开场，先抛结论再解释"),
        ("5-20s 痛点与场景", "还原真实使用场景，用生活化语言，避免书面腔"),
        ("20-40s 方案与验证", "分 2-3 点讲清价值，每点配一个镜头 + 一句字幕"),
        ("40-52s 对比/反例", "给出「不用会怎样」，增强说服力"),
        ("52-60s 收口", "总结一句 + 明确的下一步动作"),
    ],
}

_STYLE_HINT = {
    "种草": "第一人称体验口吻，多用具体感受词，少堆形容词；避免绝对化用词（最、第一、100%）。",
    "vlog": "口语化、有情绪起伏，允许停顿和口头语，画面优先于台词。",
    "教程": "步骤化、可跟做，每步一句短句，术语先解释再用。",
    "卡点": "短句、强节奏，每句 6-10 字，配合鼓点切镜，文案只做提示不做叙述。",
}


# ---------------- 参数校验 ----------------

@dataclass
class ToolResult:
    tool: str
    args: dict
    ok: bool
    output: str = ""
    error: str = ""
    latency_ms: int = 0
    duplicate: bool = False
    step: int = 0


def validate_args(name: str, args: dict) -> tuple[dict, str]:
    """按 JSON Schema 做运行时校验，返回 (清洗后的参数, 错误信息)。"""
    spec = _SPEC_MAP.get(name)
    if spec is None:
        return {}, f"未知工具：{name}（可用：{'、'.join(_SPEC_MAP)}）"
    if not isinstance(args, dict):
        return {}, "参数必须是 JSON 对象"

    props: dict = spec["parameters"].get("properties", {})
    required: list = spec["parameters"].get("required", [])

    for key in required:
        if key not in args or args[key] in (None, ""):
            return {}, f"缺少必填参数 {key}"

    cleaned: dict = {}
    for key, value in args.items():
        if key not in props:
            if spec["parameters"].get("additionalProperties") is False:
                return {}, f"不支持参数 {key}，可用参数：{'、'.join(props) or '无'}"
            continue
        rule = props[key]
        expected = rule.get("type")
        py_type = _TYPE_MAP.get(expected)
        # 模型常把 30 写成 "30"，这里宽容一次
        if expected == "integer" and isinstance(value, str) and value.strip().lstrip("-").isdigit():
            value = int(value.strip())
        elif expected == "number" and isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                return {}, f"参数 {key} 应为 {expected}"
        elif expected == "string" and isinstance(value, (int, float)):
            value = str(value)
        elif expected == "boolean" and isinstance(value, str):
            value = value.strip().lower() in ("true", "1", "yes")
        if py_type and not isinstance(value, py_type):
            return {}, f"参数 {key} 类型应为 {expected}"
        if "enum" in rule and value not in rule["enum"]:
            return {}, f"参数 {key} 只能取 {rule['enum']}，收到 {value!r}"
        if "minimum" in rule and value < rule["minimum"]:
            return {}, f"参数 {key} 不能小于 {rule['minimum']}"
        if "maximum" in rule and value > rule["maximum"]:
            return {}, f"参数 {key} 不能大于 {rule['maximum']}"
        if expected == "string":
            value = value.strip()
        cleaned[key] = value
    return cleaned, ""


# ---------------- 工具实现 ----------------

def read_local_doc(filename: str) -> str:
    """只允许读 knowledge/ 下的文件，防目录穿越（面试问「怎么防越权」就答这条）。"""
    name = Path(filename).name
    if name != filename.strip():
        raise ValueError("只允许传文件名，不能带路径")
    target = (KNOWLEDGE_DIR / name).resolve()
    if not str(target).startswith(str(KNOWLEDGE_DIR.resolve())):
        raise ValueError("越权访问：只能读取 knowledge 目录下的文件")
    if not target.exists():
        available = sorted(p.name for p in KNOWLEDGE_DIR.glob("*") if p.is_file())
        raise FileNotFoundError(f"文件不存在：{name}；可用文件：{'、'.join(available) or '无'}")
    if target.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("文件过大（>2MB），请分篇上传")
    return target.read_text(encoding="utf-8", errors="ignore")[:6000]


def count_words(text: str) -> str:
    body = text.strip()
    if not body:
        raise ValueError("text 为空，无法统计")
    chinese = sum(1 for ch in body if "\u4e00" <= ch <= "\u9fff")
    total = len(body)
    seconds = round(total / 4, 1)  # 中文口播约每秒 4 字
    return f"总字符 {total}，其中汉字 {chinese}；按每秒 4 字估算，口播约 {seconds} 秒。"


def make_outline(topic: str, duration: int, style: str) -> str:
    plan = _OUTLINE_TEMPLATES.get(int(duration))
    if not plan:
        raise ValueError("duration 只支持 15 / 30 / 60 秒")
    lines = [f"《{topic}》{duration} 秒 · {style} 风格大纲", f"风格要求：{_STYLE_HINT[style]}", ""]
    for i, (stage, how) in enumerate(plan, 1):
        lines.append(f"{i}. {stage}")
        lines.append(f"   - 内容：围绕「{topic}」展开")
        lines.append(f"   - 做法：{how}")
    lines.append("")
    lines.append("备注：每段台词控制在 3 句以内，字幕与台词不要逐字重复。")
    return "\n".join(lines)


def search_knowledge_base(query: str, top_k: int = 3) -> str:
    from app import rag

    hits = rag.search(query, top_k=int(top_k or 3))
    if not hits:
        return "知识库没有检索到相关内容（不要编造，直接告诉用户没查到）。"
    return rag.build_context_block(hits)


def get_current_time() -> str:
    now = datetime.now()
    return f"{now:%Y-%m-%d %H:%M:%S} 星期{'一二三四五六日'[now.weekday()]}"


_HANDLERS = {
    "read_local_doc": read_local_doc,
    "count_words": count_words,
    "make_outline": make_outline,
    "search_knowledge_base": search_knowledge_base,
    "get_current_time": get_current_time,
}


def run_tool(name: str, args: dict, step: int = 0) -> ToolResult:
    """执行单个工具：先校验参数，再捕获一切异常，永远返回结构化结果而不是抛出。"""
    started = time.perf_counter()

    def cost() -> int:
        return int((time.perf_counter() - started) * 1000)

    cleaned, err = validate_args(name, args)
    if err:
        log.warning("工具 %s 参数校验失败：%s（原始参数 %s）", name, err, args)
        return ToolResult(tool=name, args=args, ok=False, error=f"参数校验失败：{err}",
                          latency_ms=cost(), step=step)

    try:
        output = _HANDLERS[name](**cleaned)
    except Exception as exc:  # 工具内部异常不向上抛，回灌给模型让它改参数
        log.warning("工具 %s 执行失败：%s", name, exc)
        return ToolResult(tool=name, args=cleaned, ok=False, error=f"{type(exc).__name__}: {exc}",
                          latency_ms=cost(), step=step)

    log.info("工具 %s 执行成功，参数 %s", name, cleaned)
    return ToolResult(tool=name, args=cleaned, ok=True, output=str(output)[:4000],
                      latency_ms=cost(), step=step)


# ---------------- 调用闭环 ----------------

async def answer_with_tools(client, messages: list[dict], max_steps: int = 4,
                           on_trace=None) -> dict:
    """多步工具调用循环。`on_trace(ToolResult)` 负责落库 / 写日志，UI 与评测都靠它。"""
    trace: list[dict] = []
    cache: dict[str, ToolResult] = {}
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
    tool_ok = tool_total = 0

    for step in range(max_steps):
        result = await client.chat(messages, tools=TOOL_SPECS)
        usage_total["prompt_tokens"] += result.usage.prompt_tokens
        usage_total["completion_tokens"] += result.usage.completion_tokens

        if not result.tool_calls:
            return {
                "content": result.content, "trace": trace, "usage": usage_total,
                "steps": step, "tool_ok": tool_ok, "tool_total": tool_total,
            }

        messages.append({
            "role": "assistant",
            "content": result.content or None,
            "tool_calls": result.tool_calls,
        })

        for call in result.tool_calls:
            fn = call.get("function", {})
            name = fn.get("name", "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
                log.warning("工具 %s 的参数不是合法 JSON：%s", name, fn.get("arguments"))

            key = f"{name}::{json.dumps(args, ensure_ascii=False, sort_keys=True)}"
            if key in cache:  # 防模型原地打转
                prev = cache[key]
                outcome = ToolResult(tool=name, args=args, ok=prev.ok, output=prev.output,
                                     error=prev.error, duplicate=True, step=step)
            else:
                outcome = run_tool(name, args, step=step)
                cache[key] = outcome

            tool_total += 1
            if outcome.ok:
                tool_ok += 1

            payload = outcome.output if outcome.ok else f"【工具执行失败】{outcome.error}"
            if outcome.duplicate:
                payload = f"【重复调用，已复用上次结果，勿再调用】\n{payload}"

            trace.append({
                "step": step, "tool": outcome.tool, "args": outcome.args,
                "ok": outcome.ok, "output": (outcome.output or outcome.error)[:500],
                "error": outcome.error, "latency_ms": outcome.latency_ms,
                "duplicate": outcome.duplicate,
            })
            if on_trace:
                on_trace(outcome)

            messages.append({
                "role": "tool",
                "tool_call_id": call.get("id"),
                "content": payload,
            })

    # 步数用完：强制收口，避免死循环（不再给工具）
    log.warning("工具调用达到最大步数 %s，强制生成最终回答", max_steps)
    final = await client.chat(messages)
    usage_total["prompt_tokens"] += final.usage.prompt_tokens
    usage_total["completion_tokens"] += final.usage.completion_tokens
    return {
        "content": final.content or "（工具调用达到上限，已根据现有信息作答）",
        "trace": trace, "usage": usage_total,
        "steps": max_steps, "tool_ok": tool_ok, "tool_total": tool_total,
        "max_steps_reached": True,
    }
