from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="AGENT_",
        extra="ignore",
    )

    model: str = "deepseek/deepseek-chat"
    api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    bailian_workspace_id: str = ""
    max_steps: int = 10
    max_tool_calls: int = 20
    timeout: int = 120
    log_level: str = "INFO"
    max_retries: int = 2
    model_timeout: float = 30.0
