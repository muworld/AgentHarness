import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
from uuid import uuid4

from agent_harness.config import Settings
from agent_harness.core.events import AgentEvent, EventEmitter
from agent_harness.core.loop import build_agent_graph
from agent_harness.core.state import create_initial_state
from agent_harness.core.types import RunResult
from agent_harness.models.base import BaseModelClient
from agent_harness.tools.registry import ToolRegistry


class Agent:
    """组装模型、工具和状态图，管理一次 Agent 运行。"""

    def __init__(
        self,
        config: Settings,
        model: BaseModelClient,
        tools: ToolRegistry,
    ) -> None:
        self.config = config
        self.model = model
        self.tools = tools

    async def run(self, question: str) -> RunResult:
        """运行一次独立任务，并返回最终结果。"""

        run_id = str(uuid4())
        emitter = EventEmitter()

        state = create_initial_state(question)

        graph = build_agent_graph(
            model=self.model,
            registry=self.tools,
            max_steps=self.config.max_steps,
            max_tool_calls=self.config.max_tool_calls,
            max_retries=self.config.max_retries,
            model_timeout=self.config.model_timeout,
            run_id=run_id,
            emitter=emitter,
        )

        try:
            result = await asyncio.wait_for(
                graph.ainvoke(
                    state,
                    config={"recursion_limit": 100},
                ),
                timeout=self.config.timeout,
            )

        except TimeoutError:
            return RunResult(
                run_id=run_id,
                status="failed",
                error=f"任务超时：超过 {self.config.timeout} 秒。",
            )

        return RunResult(
            run_id=run_id,
            status=result["status"],
            answer=result["final_answer"],
            error=result["error"],
            model_calls=result["step_count"],
            tool_calls=result["tool_call_count"],
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
        )

    async def stream(
        self,
        question: str,
    ) -> AsyncIterator[AgentEvent]:
        """运行一次独立任务，逐条返回运行事件。"""

        run_id = str(uuid4())

        queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()

        def receive_event(event: AgentEvent) -> None:
            """接收图中产生的事件，放入队列。"""

            queue.put_nowait(event)

        emitter = EventEmitter(handlers=[receive_event])

        state = create_initial_state(question)

        graph = build_agent_graph(
            model=self.model,
            registry=self.tools,
            max_steps=self.config.max_steps,
            max_tool_calls=self.config.max_tool_calls,
            max_retries=self.config.max_retries,
            model_timeout=self.config.model_timeout,
            run_id=run_id,
            emitter=emitter,
        )

        async def run_graph() -> None:
            """在后台运行图，并发送任务结束事件。"""

            emitter.emit(
                run_id=run_id,
                event_type="run_started",
                step=0,
            )

            try:
                result = await asyncio.wait_for(
                    graph.ainvoke(
                        state,
                        config={"recursion_limit": 100},
                    ),
                    timeout=self.config.timeout,
                )

            except TimeoutError:
                emitter.emit(
                    run_id=run_id,
                    event_type="run_failed",
                    step=0,
                    data={
                        "reason": "timeout",
                        "message": (
                            f"任务超时：超过 "
                            f"{self.config.timeout} 秒。"
                        ),
                    },
                )

            # 将后台图任务的异常转成结束事件，供流式调用方处理。
            except Exception as exc:  # noqa: BLE001
                emitter.emit(
                    run_id=run_id,
                    event_type="run_failed",
                    step=0,
                    data={
                        "reason": "exception",
                        "error_type": type(exc).__name__,
                    },
                )

            else:
                if result["status"] == "failed":
                    emitter.emit(
                        run_id=run_id,
                        event_type="run_failed",
                        step=result["step_count"],
                        data={
                            "reason": "agent_failed",
                            "status": result["status"],
                            "message": result["error"],
                        },
                    )
                else:
                    emitter.emit(
                        run_id=run_id,
                        event_type="run_finished",
                        step=result["step_count"],
                        data={
                            "status": result["status"],
                            "answer": result["final_answer"],
                            "error": result["error"],
                            "model_calls": result["step_count"],
                            "tool_calls": result["tool_call_count"],
                            "input_tokens": result["input_tokens"],
                            "output_tokens": result["output_tokens"],
                        },
                    )

            finally:
                # None 作为结束信号，不会作为事件返回。
                queue.put_nowait(None)

        task = asyncio.create_task(run_graph())

        try:
            while True:
                event = await queue.get()

                if event is None:
                    break

                yield event

        finally:
            # 调用方提前停止或取消时，取消后台图任务。
            if not task.done():
                task.cancel()

            with suppress(asyncio.CancelledError):
                await task
