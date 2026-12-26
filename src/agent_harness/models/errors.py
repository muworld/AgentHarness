import asyncio

from litellm import AuthenticationError, RateLimitError, Timeout


def is_retryable(exc: Exception) -> bool:
    """判断模型错误是否允许重试。"""

    return isinstance(
        exc,
        (
            asyncio.TimeoutError,
            Timeout,
            RateLimitError,
        ),
    )


def describe_model_error(exc: Exception) -> str:
    """生成可以展示给用户的错误说明。"""

    if isinstance(exc, AuthenticationError):
        return "模型鉴权失败，请检查 API Key 和服务地址。"

    if isinstance(exc, (asyncio.TimeoutError, Timeout)):
        return "模型请求超时。"

    if isinstance(exc, RateLimitError):
        return "模型服务限流。"

    return f"模型请求失败：{type(exc).__name__}"