import asyncio
import os
from uuid import uuid4

from dotenv import load_dotenv

from agent_harness.config import Settings
from agent_harness.core.events import (
    EventEmitter,
    JsonlEventLogger,
    print_event,
)
from agent_harness.core.loop import build_agent_graph
from agent_harness.core.state import create_initial_state
from agent_harness.core.types import Message
from agent_harness.models.litellm_adapter import LiteLLMClient
from agent_harness.tools.calculator import AddTool
from agent_harness.tools.registry import ToolRegistry


async def main():
    load_dotenv()

    settings = Settings()
    api_key = os.getenv("DASHSCOPE_API_KEY")

    if not api_key:
        raise RuntimeError("请先设置 DASHSCOPE_API_KEY")

    model = LiteLLMClient(
        model=settings.model,
        api_key=api_key,
        api_base=settings.api_base,
    )

    registry = ToolRegistry()
    registry.register(AddTool())

    run_id = str(uuid4())

    emitter = EventEmitter(
        handlers=[
            print_event,
            JsonlEventLogger("logs/agent.jsonl"),
        ]
    )

    graph = build_agent_graph(
        model=model,
        registry=registry,
        max_steps=6,
        max_tool_calls=10,
        run_id=run_id,
        emitter=emitter,
    )

    state = create_initial_state(
        "先计算 123 加 456，再把结果加上 789。"
    )

    # 在状态进入图之前添加系统消息
    state["messages"].insert(
        0,
        Message(
            role="system",
            content="你是一个助手。遇到加法计算时，请使用 add 工具。",
        ),
    )

    emitter.emit(
        run_id=run_id,
        event_type="run_started",
        step=0,
    )

    try:
        result = await graph.ainvoke(
            state,
            config={"recursion_limit": 50},
        )
    except Exception:
        emitter.emit(
            run_id=run_id,
            event_type="run_failed",
            step=0,
        )
        raise

    if result["status"] == "failed":
        emitter.emit(
            run_id=run_id,
            event_type="run_failed",
            step=result["step_count"],
            data={"status": result["status"]},
        )
    else:
        emitter.emit(
            run_id=run_id,
            event_type="run_finished",
            step=result["step_count"],
            data={"status": result["status"]},
        )

    print("\n运行状态：", result["status"])

    if result["status"] != "completed":
        print("结束原因：", result["error"])

    print("模型请求次数：", result["step_count"])
    print("工具调用次数：", result["tool_call_count"])
    print("输入 Token：", result["input_tokens"])
    print("输出 Token：", result["output_tokens"])


if __name__ == "__main__":
    asyncio.run(main())