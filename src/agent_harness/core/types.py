from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """模型发起的一次工具调用。"""

    id: str
    name: str
    args: dict[str, Any]


class Message(BaseModel):
    """用户、助手或工具产生的一条消息。"""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None


class ToolDefinition(BaseModel):
    """提供给模型的工具说明。"""

    name: str
    description: str
    parameters: dict[str, Any]


class ModelResponse(BaseModel):
    """模型的一次完整响应。"""

    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str | None = None


class ToolResult(BaseModel):
    """一次工具调用的结果。"""

    call_id: str
    content: str
    is_error: bool = False
    source_path: str | None = None

class RunResult(BaseModel):
    """一次 Agent 任务的最终结果。"""

    run_id: str
    status: str
    answer: str | None = None
    error: str | None = None

    model_calls: int = 0
    tool_calls: int = 0

    input_tokens: int = 0
    output_tokens: int = 0

class ReadDocument(BaseModel):
    path: str
    content: str