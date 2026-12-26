from agent_harness.config import Settings


def test_default_settings(monkeypatch, tmp_path):
    for name in (
        "AGENT_MODEL",
        "AGENT_MAX_STEPS",
        "AGENT_MAX_TOOL_CALLS",
        "AGENT_TIMEOUT",
        "AGENT_LOG_LEVEL",
    ):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.chdir(tmp_path)
    settings = Settings()

    assert settings.model == "deepseek/deepseek-chat"
    assert settings.max_steps == 10
    assert settings.max_tool_calls == 20
    assert settings.timeout == 120
    assert settings.log_level == "INFO"
