from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class AgentEvent(BaseModel):
    """Agent 运行过程中发生的一件事。"""

    run_id: str
    event_type: str
    step: int
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )
    data: dict[str, Any] = Field(default_factory=dict)


EventHandler = Callable[[AgentEvent], None]


class EventEmitter:
    """将同一个事件交给多个处理函数。"""

    def __init__(self, handlers: list[EventHandler] | None = None):
        self.handlers = list(handlers or [])

    def emit(
        self,
        run_id: str,
        event_type: str,
        step: int,
        data: dict[str, Any] | None = None,
    ) -> None:
        event = AgentEvent(
            run_id=run_id,
            event_type=event_type,
            step=step,
            data=data or {},
        )

        for handler in self.handlers:
            handler(event)


def print_event(event: AgentEvent) -> None:
    """在终端展示运行进度。"""

    if event.event_type == "run_started":
        print(f"任务开始，run_id={event.run_id}")

    elif event.event_type == "model_started":
        print(f"\n[第 {event.step} 步] 请求模型")

    elif event.event_type == "model_finished":
        print()
        print(
            "模型响应完成，"
            f"工具请求数：{event.data['tool_call_count']}"
        )

    elif event.event_type == "token_delta":
        print(event.data["text"], end="", flush=True)

    elif event.event_type == "tool_started":
        print(f"开始调用工具：{event.data['tool_name']}")

    elif event.event_type == "tool_finished":
        print(f"工具执行完成：{event.data['tool_name']}")

    elif event.event_type == "tool_failed":
        print(f"工具执行失败：{event.data['tool_name']}")

    elif event.event_type == "run_finished":
        print(f"\n任务结束，状态：{event.data['status']}")

    elif event.event_type == "run_failed":
        print("\n任务执行失败")

    elif event.event_type == "model_retry":
        print(
            f"模型请求失败，"
            f"{event.data['delay_seconds']} 秒后重试。"
        )


class JsonlEventLogger:
    """将事件逐行写入 JSONL 文件。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, event: AgentEvent) -> None:
        if event.event_type == "token_delta":
            return

        record = event.model_dump_json(
            exclude={"data": {"answer", "text", "message", "error"}}
        )
        with self.path.open("a", encoding="utf-8") as file:
            file.write(record + "\n")