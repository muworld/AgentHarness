from typing import Any, Protocol

from pydantic import BaseModel

from agent_harness.core.types import ReadDocument


class BaseTool(Protocol):
    """工具注册表和执行器所需要的接口。"""

    name: str
    description: str
    args_schema: type[BaseModel]

    async def execute(self, **kwargs: Any) -> str | ReadDocument: ...