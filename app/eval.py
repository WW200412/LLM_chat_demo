"""轻量评测：回答有没有引用文档、工具调用成不成功率。

两种模式：
- 离线（默认，`python -m app.eval`）：只跑检索 + 工具 + 记忆，不花模型钱、可进 CI；
- 在线（`python -m app.eval --live`）：真跑 /chat，统计「引用率」和「工具成功率」，
  数字就是这个项目 README 里贴的那一份。

指标定义（写清楚，别含糊）：
- `hit@3`：标准答案文档是否出现在检索 Top3 里；
- `keyword覆盖率`：命中块里是否出现该问题的关键数字/词；
- `citation格式`：每条命中是否都带《文档》第 N 段出处；
- `工具成功率`：跑固定用例（含故意传错参数），成功/总数；
- `引用率`（live）：回答里出现《…》第 N 段 或 [1] 这类引用的比例。
"""
import json
import re
import sys
from pathlib import Path

from app import memory_store, rag, store
from app.config import PROJECT_ROOT
from app.tools import run_tool

GOLDEN_PATH = PROJECT_ROOT / "eval" / "golden_qa.json"

# 故意混入非法参数，验证「参数校验」这层真的拦得住
TOOL_CASES = [
    ("count_words", {"text": "别买了，先看这个。这条视频能帮你省 200 块。"}, True),
    ("count_words", {"text": ""}, False),                                  # 空文本
    ("count_words", {}, False),                                            # 缺必填
    ("count_words", {"text": "测试", "extra": 1}, False),                   # 多余字段
    ("make_outline", {"topic": "平价通勤穿搭", "duration": 30, "style": "种草"}, True),
    ("make_outline", {"topic": "穿搭", "duration": 45, "style": "种草"}, False),   # 枚举外
    ("make_outline", {"topic": "穿搭", "duration": "30", "style": "vlog"}, True),  # 字符串数字宽容
    ("read_local_doc", {"filename": "文案模板.md"}, True),
    ("read_local_doc", {"filename": "../.env"}, False),                     # 目录穿越
    ("read_local_doc", {"filename": "不存在.md"}, False),
    ("search_knowledge_base", {"query": "字幕字号", "top_k": 9}, False),     # 超出上限
    ("get_current_time", {}, True),
]

MEMORY_CASES = [
    ("我喜欢快节奏卡点的剪辑风格", "帮我剪一个卡点视频", "卡点"),
    ("我习惯先给结论再解释", "按我的习惯写一段", "结论"),
]


def _load_golden() -> list[dict]:
    if not GOLDEN_PATH.exists():
        return []
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def run_offline() -> dict:
    golden = _load_golden()
    hit, kw_hit, cited = 0, 0, 0
    details = []
    for item in golden:
        hits = rag.search(item["question"], top_k=3)
        doc_hit = any(h["doc_name"] == item["expect_doc"] for h in hits)
        joined = "".join(h["content"] for h in hits if h["doc_name"] == item["expect_doc"])
        kw_ok = doc_hit and all(str(k) in joined for k in item.get("expect_keywords", []))
        citation_ok = bool(hits) and all(h.get("citation") for h in hits)
        hit += int(doc_hit)
        kw_hit += int(kw_ok)
        cited += int(citation_ok)
        details.append({
            "id": item["id"], "hit@3": doc_hit, "keywords": kw_ok,
            "citation": citation_ok,
            "top1": hits[0]["citation"] if hits else "无命中",
        })

    tool_ok = 0
    tool_details = []
    for name, args, expect_ok in TOOL_CASES:
        result = run_tool(name, args)
        passed = result.ok == expect_ok
        tool_ok += int(passed)
        tool_details.append({"tool": name, "args": args, "ok": result.ok,
                             "expect_ok": expect_ok, "passed": passed,
                             "error": result.error})

    mem_ok = 0
    mem_details = []
    for text, probe, expect_key in MEMORY_CASES:
        memory_store.add(text, kind="preference")   # 评测前先自建这两条记忆（已存在会去重）
        hits = memory_store.recall(probe, top_k=3)
        passed = any(expect_key in h["content"] for h in hits)
        mem_ok += int(passed)
        mem_details.append({"memory": text, "probe": probe, "passed": passed,
                            "top": hits[0]["content"] if hits else "无召回"})

    n = max(len(golden), 1)
    return {
        "docs": len(rag.list_docs()),
        "chunks": sum(d["chunks"] for d in rag.list_docs()),
        "golden_total": len(golden),
        "hit@3": round(hit / n, 4),
        "keyword_coverage": round(kw_hit / n, 4),
        "citation_format": round(cited / n, 4),
        "tool_cases": len(TOOL_CASES),
        "tool_success_rate": round(tool_ok / len(TOOL_CASES), 4),
        "memory_cases": len(MEMORY_CASES),
        "memory_recall_rate": round(mem_ok / max(len(MEMORY_CASES), 1), 4),
        "tool_stats": store.tool_stats(),
        "details": {"rag": details, "tools": tool_details, "memory": mem_details},
    }


CITATION_RE = re.compile(r"《[^》]{1,40}》第\s*\d+\s*段|\[\d+\]")


def run_live(base_url: str = "http://127.0.0.1:8000", limit: int | None = None) -> dict:
    """真跑接口，统计引用率 + 工具成功率（要花一点点模型钱）。"""
    import httpx

    golden = _load_golden()
    if limit:
        golden = golden[:limit]
    cited, tool_ok, tool_total = 0, 0, 0
    rows = []
    with httpx.Client(timeout=120) as client:
        for item in golden:
            resp = client.post(f"{base_url}/chat", json={
                "message": item["question"],
                "use_rag": True,
                "use_tools": True,
                "role": "创作助手",
            })
            if resp.status_code != 200:
                rows.append({"id": item["id"], "error": f"HTTP {resp.status_code}"})
                continue
            data = resp.json()
            answer = data.get("content", "")
            has_citation = bool(CITATION_RE.search(answer))
            cited += int(has_citation)
            for step in data.get("trace", []):
                tool_total += 1
                tool_ok += int(bool(step.get("ok")))
            rows.append({
                "id": item["id"], "citation": has_citation,
                "has_doc_citation": bool(re.search(r"《[^》]{1,40}》第\s*\d+\s*段", answer)),
                "tools": len(data.get("trace", [])),
                "latency_ms": data.get("latency_ms"),
            })
    n = max(len(golden), 1)
    return {
        "mode": "live",
        "questions": len(golden),
        "citation_rate": round(cited / n, 4),
        "tool_success_rate": round(tool_ok / tool_total, 4) if tool_total else None,
        "tool_calls": tool_total,
        "rows": rows,
    }


def _print_table(report: dict) -> None:
    print("| 指标 | 数值 |")
    print("| --- | --- |")
    for key, value in report.items():
        if key == "details" or key in ("rows", "tool_stats"):
            continue
        print(f"| {key} | {value} |")


if __name__ == "__main__":
    if "--live" in sys.argv:
        result = run_live(limit=None if "--all" in sys.argv else 8)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"},
                         ensure_ascii=False, indent=2))
        for row in result["rows"]:
            print(row)
    else:
        offline = run_offline()
        _print_table(offline)
