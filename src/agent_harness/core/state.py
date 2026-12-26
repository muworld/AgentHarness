import operator
from typing import Annotated, Literal, TypedDict

from agent_harness.core.types import Message


class AgentState(TypedDict):
    """一次 Agent 运行过程中的状态。"""

    messages: Annotated[list[Message], operator.add]

    model_messages: list[Message]
    pending_error: str | None

    step_count: int
    tool_call_count: int

    input_tokens: int
    output_tokens: int

    status: Literal[
        "running",
        "completed",
        "failed",
        "budget_exceeded",
    ]

    error: str | None
    final_answer: str | None
    sources: dict[str, str]


def create_initial_state(user_input: str) -> AgentState:
    """为一次新的任务创建初始状态。"""

    return {
        "messages": [
            Message(role="user", content=user_input),
        ],
        "model_messages": [],
        "pending_error": None,
        "step_count": 0,
        "tool_call_count": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "status": "running",
        "error": None,
        "final_answer": None,
        "sources": {},
    }