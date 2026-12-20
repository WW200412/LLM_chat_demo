"""请求级链路追踪：一个请求一个 trace_id，事件按行写 JSONL，可回查。

为什么不用 OpenTelemetry：本地单机 demo，一个 trace_id + JSONL 已经能定位
「检索没命中 / 工具参数错 / 模型超时」三类问题，成本几乎为零，还能被评测脚本复用。
"""
import json
import threading
import uuid
from contextvars import ContextVar
from datetime import datetime

from app.config import PROJECT_ROOT
from app.logger import get_logger

log = get_logger("trace")

LOG_DIR = PROJECT_ROOT / "data" / "logs"
_WRITE_LOCK = threading.Lock()
_current: ContextVar["Trace | None"] = ContextVar("current_trace", default=None)


class Trace:
    def __init__(self, trace_id: str | None = None, endpoint: str = ""):
        self.id = trace_id or uuid.uuid4().hex[:12]
        self.endpoint = endpoint
        self.started = datetime.now()
        self.events: list[dict] = []

    def add(self, kind: str, **data) -> None:
        self.events.append({
            "ts": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "kind": kind,
            **data,
        })

    def as_dict(self) -> dict:
        return {
            "trace_id": self.id,
            "endpoint": self.endpoint,
            "started_at": self.started.strftime("%Y-%m-%d %H:%M:%S"),
            "events": self.events,
        }

    def dump(self) -> str:
        """追加写一行到 data/logs/trace-YYYYMMDD.jsonl，返回文件路径。"""
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        path = LOG_DIR / f"trace-{self.started:%Y%m%d}.jsonl"
        line = json.dumps(self.as_dict(), ensure_ascii=False)
        with _WRITE_LOCK:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return str(path)


def start(endpoint: str = "") -> Trace:
    trace = Trace(endpoint=endpoint)
    _current.set(trace)
    trace.add("request.start", endpoint=endpoint)
    return trace


def current() -> Trace | None:
    return _current.get()


def add(kind: str, **data) -> None:
    trace = _current.get()
    if trace is not None:
        trace.add(kind, **data)


def finish(trace: Trace | None = None) -> str | None:
    trace = trace or _current.get()
    if trace is None:
        return None
    trace.add("request.end")
    try:
        return trace.dump()
    finally:
        _current.set(None)


def load(trace_id: str) -> dict | None:
    """按 trace_id 从当天的 JSONL 里找一条完整链路。"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(LOG_DIR.glob("trace-*.jsonl"), reverse=True):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item.get("trace_id") == trace_id:
                    return item
    return None
