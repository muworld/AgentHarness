from pydantic import BaseModel


class AddArgs(BaseModel):
    """add 工具需要的参数。"""

    a: float
    b: float


class AddTool:
    """计算两个数的和。"""

    name = "add"
    description = "计算两个数字的和"
    args_schema = AddArgs

    async def execute(self, a: float, b: float) -> str:
        return str(a + b)