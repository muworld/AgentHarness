import asyncio
import re

from langgraph.graph import END, START, StateGraph

from agent_harness.core.context import ContextError, ContextManager
from agent_harness.core.events import EventEmitter
from agent_harness.core.executor import ToolExecutor
from agent_harness.core.state import AgentState
from agent_harness.core.types import Message
from agent_harness.models.base import BaseModelClient
from agent_harness.models.errors import (
    describe_model_error,
    is_retryable,
)
from agent_harness.tools.registry import ToolRegistry


def build_agent_graph(
    model: BaseModelClient,
    registry: ToolRegistry,
    max_steps: int = 6,
    max_tool_calls: int = 10,
    max_retries: int = 2,
    model_timeout: float = 30.0,
    run_id: str = "local-run",
    emitter: EventEmitter | None = None,
):
    """构建一个带预算检查和错误处理的 Agent 状态图。"""

    if max_steps < 1:
        raise ValueError("max_steps 必须大于 0")

    if max_tool_calls < 0:
        raise ValueError("max_tool_calls 不能小于 0")

    if max_retries < 0:
        raise ValueError("max_retries 不能小于 0")

    if model_timeout <= 0:
        raise ValueError("model_timeout 必须大于 0")

    executor = ToolExecutor(registry)
    context_manager = ContextManager(max_tool_chars=1000)
    event_emitter = emitter or EventEmitter()

    # --------------------------------------------------
    # 节点 1：检查模型请求预算
    # --------------------------------------------------

    def check_budget(state: AgentState) -> dict:
        """检查是否还能再次请求模型。"""

        if state["status"] == "budget_exceeded":
            return {}

        if state["step_count"] >= max_steps:
            return {
                "status": "budget_exceeded",
                "error": f"达到最大模型请求次数：{max_steps}",
            }

        return {}

    def route_budget(state: AgentState) -> str:
        """根据预算检查结果决定下一步。"""

        if state["status"] == "budget_exceeded":
            return "stop"

        return "continue"

    # --------------------------------------------------
    # 节点 2：整理本轮模型输入
    # --------------------------------------------------

    def build_context(state: AgentState) -> dict:
        """整理消息，供下一次模型请求使用。"""

        try:
            model_messages = context_manager.build(state)
        except ContextError as exc:
            return {"pending_error": str(exc)}

        return {
            "model_messages": model_messages,
            "pending_error": None,
        }

    def route_context(state: AgentState) -> str:
        return "error" if state["pending_error"] is not None else "model"

    # --------------------------------------------------
    # 节点 3：调用模型
    # --------------------------------------------------

    async def call_model(state: AgentState) -> dict:
        """请求模型，并对超时和限流进行有限重试。"""

        attempts_used = 0
        last_error: Exception | None = None

        while attempts_used <= max_retries:
            # 每一次实际请求，包括重试，都消耗模型请求预算。
            step = state["step_count"] + attempts_used + 1

            if step > max_steps:
                return {
                    "step_count": state["step_count"] + attempts_used,
                    "status": "budget_exceeded",
                    "pending_error": (
                        f"达到最大模型请求次数：{max_steps}"
                    ),
                }

            attempts_used += 1

            event_emitter.emit(
                run_id=run_id,
                event_type="model_started",
                step=step,
            )

            # 用于判断本次尝试是否已经展示过流式文本。
            received_text = False

            def on_text(text: str, *, attempt_step: int = step) -> None:
                nonlocal received_text

                received_text = True

                event_emitter.emit(
                    run_id=run_id,
                    event_type="token_delta",
                    step=attempt_step,
                    data={"text": text},
                )

            try:
                response = await asyncio.wait_for(
                    model.generate_stream(
                        messages=state["model_messages"],
                        tools=registry.get_schemas(),
                        on_text=on_text,
                    ),
                    timeout=model_timeout,
                )

            # 统一处理各模型客户端的异常，由错误分类决定是否重试。
            except Exception as exc:  # noqa: BLE001
                last_error = exc

                # 如果部分文本已经展示，直接结束。
                # 自动重试可能让用户看到重复或互相矛盾的内容。
                if received_text:
                    break

                if not is_retryable(exc):
                    break

                if attempts_used > max_retries:
                    break

                if step >= max_steps:
                    break

                # 简单的指数退避：第 1 次等待 1 秒，第 2 次等待 2 秒。
                delay = 2 ** (attempts_used - 1)

                event_emitter.emit(
                    run_id=run_id,
                    event_type="model_retry",
                    step=step,
                    data={
                        "delay_seconds": delay,
                        "error_type": type(exc).__name__,
                    },
                )

                await asyncio.sleep(delay)
                continue

            event_emitter.emit(
                run_id=run_id,
                event_type="model_finished",
                step=step,
                data={
                    "tool_call_count": len(response.tool_calls),
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                },
            )

            assistant_message = Message(
                role="assistant",
                content=response.content,
                tool_calls=response.tool_calls,
            )

            return {
                "messages": [assistant_message],
                "step_count": step,
                "input_tokens": (
                    state["input_tokens"] + response.input_tokens
                ),
                "output_tokens": (
                    state["output_tokens"] + response.output_tokens
                ),
                "pending_error": None,
            }

        assert last_error is not None

        return {
            "step_count": state["step_count"] + attempts_used,
            "pending_error": describe_model_error(last_error),
        }

    def route_model(state: AgentState) -> str:
        """根据模型返回结果决定下一步。"""


        if state["status"] == "budget_exceeded":
            return "model_limit"

        if state["pending_error"] is not None:
            return "error"

        assistant_message = state["messages"][-1]

        if assistant_message.tool_calls:
            # 最后一次请求后必须留出机会接收工具结果。
            # 已无剩余模型请求时，直接结束，避免执行后无法继续。
            if state["step_count"] >= max_steps:
                return "model_limit"

            return "tools"

        return "finish"

    # --------------------------------------------------
    # 节点 4：执行工具
    # --------------------------------------------------

    async def execute_tools(state: AgentState) -> dict:
        """检查整批调用额度，然后逐个执行工具。"""

        assistant_message = state["messages"][-1]
        calls = assistant_message.tool_calls

        remaining_calls = max_tool_calls - state["tool_call_count"]

        # 整批请求超过额度时，一个工具也不执行。
        if len(calls) > remaining_calls:
            return {
                "status": "budget_exceeded",
                "error": (
                    "工具调用次数超限，"
                    f"剩余额度：{remaining_calls}，"
                    f"本次请求：{len(calls)}"
                ),
            }

        tool_messages = []
        sources = state["sources"].copy()

        for call in calls:
            event_emitter.emit(
                run_id=run_id,
                event_type="tool_started",
                step=state["step_count"],
                data={
                    "tool_name": call.name,
                    "call_id": call.id,
                },
            )

            result = await executor.execute(call)

            event_emitter.emit(
                run_id=run_id,
                event_type="tool_failed" if result.is_error else "tool_finished",
                step=state["step_count"],
                data={
                    "tool_name": call.name,
                    "call_id": call.id,
                },
            )

            content = result.content

            if not result.is_error and result.source_path is not None:
                source_id = next(
                    (key for key, path in sources.items() if path == result.source_path),
                    None,
                )
                if source_id is None:
                    source_id = f"S{len(sources) + 1}"
                    sources[source_id] = result.source_path

                content = f"[{source_id}] {result.source_path}\n{content}"

            tool_messages.append(
                Message(
                    role="tool",
                    content=content,
                    tool_call_id=result.call_id,
                )
            )

        return {
            "messages": tool_messages,
            "tool_call_count": (
                state["tool_call_count"] + len(tool_messages)
            ),
            "sources": sources,
        }

    # --------------------------------------------------
    # 节点 5：保存最终回答
    # --------------------------------------------------

    def finalize(state: AgentState) -> dict:
        answer = state["messages"][-1].content
        if not answer or not answer.strip():
            return {"status": "failed", "error": "模型未返回回答"}

        cited_ids = list(dict.fromkeys(re.findall(r"\[(S\d+)\]", answer)))
        unknown = [source_id for source_id in cited_ids
                if source_id not in state["sources"]]

        if unknown:
            return {
                "status": "failed",
                "error": "引用了未登记的来源：" + "、".join(unknown),
            }

        if cited_ids:
            references = "\n".join(
                f"[{source_id}] {state['sources'][source_id]}"
                for source_id in cited_ids
            )
            answer = f"{answer}\n\n来源\n{references}"

        return {"status": "completed", "final_answer": answer, "error": None}

    # --------------------------------------------------
    # 节点 6：记录模型错误
    # --------------------------------------------------

    def handle_error(state: AgentState) -> dict:
        """将待处理错误写入最终状态。"""

        return {
            "status": "failed",
            "error": state["pending_error"],
        }

    # --------------------------------------------------
    # 节点 7：最后一次模型请求仍要求调用工具
    # --------------------------------------------------

    def stop_at_model_limit(state: AgentState) -> dict:
        """没有剩余模型请求时停止。"""

        return {
            "status": "budget_exceeded",
            "error": f"达到最大模型请求次数：{max_steps}",
        }

    # --------------------------------------------------
    # 构建状态图
    # --------------------------------------------------

    graph = StateGraph(AgentState)

    graph.add_node("check_budget", check_budget)
    graph.add_node("context", build_context)
    graph.add_node("model", call_model)
    graph.add_node("tools", execute_tools)
    graph.add_node("finalize", finalize)
    graph.add_node("error", handle_error)
    graph.add_node("model_limit", stop_at_model_limit)

    # 开始后先检查预算。
    graph.add_edge(START, "check_budget")

    graph.add_conditional_edges(
        "check_budget",
        route_budget,
        {
            "continue": "context",
            "stop": END,
        },
    )

    # 上下文准备完成后调用模型。
    graph.add_conditional_edges(
        "context", route_context, {"model": "model", "error": "error"}
    )

    graph.add_conditional_edges(
        "model",
        route_model,
        {
            "tools": "tools",
            "finish": "finalize",
            "error": "error",
            "model_limit": "model_limit",
        },
    )

    # 工具执行后再次检查预算。
    # 如果工具额度超限，check_budget 会将任务路由至结束。
    graph.add_edge("tools", "check_budget")

    graph.add_edge("finalize", END)
    graph.add_edge("error", END)
    graph.add_edge("model_limit", END)

    return graph.compile()
