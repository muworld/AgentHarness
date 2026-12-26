import subprocess
from functools import partial
from io import StringIO
from types import SimpleNamespace

import httpx
import pytest
from rich.console import Console
from typer.testing import CliRunner

from agent_harness.cli.main import app
from agent_harness.cli.model_picker import select_free_model
from agent_harness.config import Settings
from agent_harness.core.types import ModelResponse
from agent_harness.models import bailian
from agent_harness.models.scripted import ScriptedModelClient


@pytest.fixture
def interactive_console(monkeypatch):
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setattr(
        "agent_harness.cli.main.Console", partial(Console, force_terminal=True, legacy_windows=False),
    )
    monkeypatch.setattr(
        "agent_harness.cli.main.sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True)),
    )

    def set_keys(*keys):
        sequence = iter(keys)
        monkeypatch.setattr("agent_harness.cli.terminal_menu.typer.getchar", lambda: next(sequence))

    return set_keys


def test_bare_harness_runs_menu_commands_and_returns(monkeypatch, interactive_console):
    monkeypatch.setattr(bailian.shutil, "which", lambda _: None)
    interactive_console("\xe0P", "\xe0P", "\r", "\xe0P", "\xe0P", "\r", "\x1b")
    result = CliRunner().invoke(app, [])

    assert result.exit_code == 0, result.output
    for command in ("chat", "run", "tools", "models", "quota", "exit"):
        assert f"  {command}" in result.output
    assert "浏览百炼模型" in result.output
    assert "Esc 退出" in result.output
    assert "add" in result.output
    assert "未找到百炼官方 CLI" in result.output


def test_bare_harness_prompts_for_single_task(monkeypatch, interactive_console):
    model = ScriptedModelClient([ModelResponse(content="离线回答")])
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-test")
    monkeypatch.setenv("AGENT_MODEL", "bailian/qwen-plus")
    monkeypatch.setattr("agent_harness.cli.main.LiteLLMClient", lambda **kwargs: model)
    interactive_console("\x1b[B\r", "\x1b")
    result = CliRunner().invoke(app, [], input="--version 是什么？\n")

    assert result.exit_code == 0, result.output
    assert "离线回答" in result.output
    assert model.calls[0]["messages"][-1].content == "--version 是什么？"


@pytest.fixture
def configured_bailian(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-test")
    monkeypatch.setenv("AGENT_BAILIAN_WORKSPACE_ID", "workspace-test")
    monkeypatch.setenv("AGENT_API_BASE", "https://dashscope.example/compatible-mode/v1")
    monkeypatch.setattr(bailian, "free_quota_balances", dict)


def test_escaping_model_picker_returns_to_main_menu(
    monkeypatch, tmp_path, configured_bailian, interactive_console
):
    monkeypatch.setattr(bailian, "list_models", lambda *_: [bailian.CatalogModel(model="qwen-plus")])
    monkeypatch.setattr(bailian, "free_quota_balances", lambda: {
        "qwen-plus": bailian.ModelQuota(model="qwen-plus", remaining=100),
    })
    interactive_console("\x1b[B\x1b[B\x1b[B\r", "\x1b", "\x1b[A\r", "\x1b")

    result = CliRunner().invoke(app, [])

    assert result.exit_code == 0, result.output
    assert "选择默认模型" in result.output
    assert "add" in result.output
    assert not (tmp_path / ".env").exists()


def test_models_queries_all_pages(monkeypatch, configured_bailian):
    requests = []
    waits = []

    def handler(request):
        requests.append(request)
        page = int(request.url.params["page_no"])
        if page == 2 and len(requests) == 2:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(200, json={
            "success": True,
            "output": {
                "page_no": page,
                "page_size": 1,
                "total": 2,
                "models": [{"model": ["qwen-plus", "deepseek-v3"][page - 1]}],
            },
        })

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(bailian.httpx, "Client", lambda **kwargs: mock_client)
    monkeypatch.setattr(bailian, "sleep", waits.append)
    monkeypatch.setattr(bailian, "free_quota_balances", lambda: {
        model: bailian.ModelQuota(model=model, remaining=100)
        for model in ("qwen-plus", "deepseek-v3")
    })
    result = CliRunner().invoke(app, ["models"])

    assert result.exit_code == 0, result.output
    assert result.output.index("bailian/deepseek-v3") < result.output.index("bailian/qwen-plus")
    assert [request.url.params["page_no"] for request in requests] == ["1", "2", "2"]
    assert waits == [2]
    for request in requests:
        assert request.url.host == "workspace-test.cn-beijing.maas.aliyuncs.com"
        assert request.headers["Authorization"] == "Bearer offline-test"
        assert request.url.params["features"] == "function-calling"


@pytest.mark.parametrize("retry_after, expected_count, expected_waits, hint", [
    (None, 3, [1, 2], "请稍后重试"),
    ("30", 1, [], "请至少等待 30 秒"),
])
def test_models_reports_persistent_rate_limit(
    monkeypatch, configured_bailian, retry_after, expected_count, expected_waits, hint
):
    pages = []
    waits = []

    def handler(request):
        pages.append(request.url.params["page_no"])
        headers = {"Retry-After": retry_after} if retry_after else {}
        return httpx.Response(429, headers=headers)

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(bailian.httpx, "Client", lambda **kwargs: mock_client)
    monkeypatch.setattr(bailian, "sleep", waits.append)
    result = CliRunner().invoke(app, ["models"])

    assert result.exit_code == 1, result.output
    assert "HTTP 429" in result.output
    assert hint in result.output
    assert "API Key" not in result.output
    assert pages == ["1"] * expected_count
    assert waits == expected_waits


def test_models_selects_and_saves_default_with_balances(monkeypatch, tmp_path, configured_bailian):
    dotenv = tmp_path / ".env"
    dotenv.write_text("AGENT_MODEL=bailian/qwen-plus\nAGENT_MAX_STEPS=7\n", encoding="utf-8")
    monkeypatch.setenv("AGENT_MODEL", "bailian/qwen-plus")
    monkeypatch.setattr("agent_harness.cli.main.load_dotenv", lambda: None)
    monkeypatch.setattr("agent_harness.cli.main.Console", partial(Console, force_terminal=True))
    monkeypatch.setattr(
        "agent_harness.cli.main.sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True)),
    )
    monkeypatch.setattr(bailian, "list_models", lambda *_: [
        bailian.CatalogModel(model="qwen-plus"),
        bailian.CatalogModel(model="deepseek-v3"),
        bailian.CatalogModel(model="glm-5"),
        bailian.CatalogModel(model="qwen3-max"),
    ])
    monkeypatch.setattr(bailian, "free_quota_balances", lambda: {
        "qwen-plus": bailian.ModelQuota(model="qwen-plus", remaining=0),
        "deepseek-v3": bailian.ModelQuota(model="deepseek-v3", remaining=1500),
        "glm-5": bailian.ModelQuota(model="glm-5", remaining=1000),
        "decision-model": bailian.ModelQuota(model="decision-model", remaining=3000),
    })

    def pick(console, options, current):
        assert current == "bailian/qwen-plus"
        assert options == [("bailian/deepseek-v3", 1500), ("bailian/glm-5", 1000)]
        return options[0][0]

    monkeypatch.setattr("agent_harness.cli.main.select_free_model", pick)
    result = CliRunner().invoke(app, ["models", "--select"])

    assert result.exit_code == 0, result.output
    assert "当前默认模型：bailian/qwen-plus" in result.output
    assert Settings().model == "bailian/deepseek-v3"
    monkeypatch.delenv("AGENT_MODEL")
    assert Settings().model == "bailian/deepseek-v3"
    assert "AGENT_MAX_STEPS=7" in dotenv.read_text(encoding="utf-8")


@pytest.mark.parametrize("keys, expected", [
    (["\xe0P", "\xe0P", "\xe0H", "\r"], "bailian/second"),
    (["\x1b[B\x1b[B\x1b[A\n"], "bailian/second"),
    (["\x1b[B", "\x1b"], None),
])
def test_model_picker_moves_and_confirms_with_terminal_keys(monkeypatch, keys, expected):
    sequence = iter(keys)
    monkeypatch.setattr("agent_harness.cli.terminal_menu.typer.getchar", lambda: next(sequence))
    console = Console(file=StringIO(), force_terminal=True, width=70, height=14)
    options = [("bailian/first", 300), ("bailian/second", 200), ("bailian/third", 100)]

    assert select_free_model(console, options, "bailian/first") == expected


def test_models_reports_missing_quota_login(monkeypatch, tmp_path, configured_bailian):
    monkeypatch.setattr(bailian, "list_models", lambda *_: [bailian.CatalogModel(model="qwen-plus")])

    def unavailable():
        raise bailian.BailianError("百炼控制台尚未登录。")

    monkeypatch.setattr(bailian, "free_quota_balances", unavailable)
    result = CliRunner().invoke(app, ["models", "--list"])

    assert result.exit_code == 1, result.output
    assert "百炼控制台尚未登录" in result.output
    assert "bailian/qwen-plus" not in result.output
    assert not (tmp_path / ".env").exists()


def test_free_quota_balances_reads_official_json_once(monkeypatch):
    monkeypatch.setattr(bailian.shutil, "which", lambda _: "bl.exe")

    def run(args, **kwargs):
        assert args == [
            "bl.exe", "benefit", "free-tier", "--all", "--output", "json",
        ]
        return subprocess.CompletedProcess(
            args, 0, stdout='{"items":[{"model":"qwen-plus","remaining":50,"total":100}]}',
        )

    monkeypatch.setattr(bailian.subprocess, "run", run)
    balances = bailian.free_quota_balances()

    assert balances["qwen-plus"].remaining == 50


@pytest.mark.parametrize("args, user_input", [
    (["chat", "--pick-model"], "0\n1\nexit\n"),
    (["run", "测试", "--model", "bailian/deepseek-v3"], None),
])
def test_selected_model_uses_bailian_credentials(
    monkeypatch, configured_bailian, args, user_input
):
    calls = []

    def make_client(**kwargs):
        calls.append(kwargs)
        return ScriptedModelClient([ModelResponse(content="离线回答")])

    monkeypatch.setattr(
        bailian, "list_models", lambda *_: [bailian.CatalogModel(model="deepseek-v3")],
    )
    monkeypatch.setattr("agent_harness.cli.main.LiteLLMClient", make_client)
    result = CliRunner().invoke(app, args, input=user_input)

    assert result.exit_code == 0, result.output
    assert calls == [{
        "model": "openai/deepseek-v3",
        "api_key": "offline-test",
        "api_base": "https://dashscope.example/compatible-mode/v1",
    }]


def test_quota_delegates_to_read_only_official_command(monkeypatch):
    monkeypatch.setattr(bailian.shutil, "which", lambda _: "bl.exe")

    def run(args, **kwargs):
        assert args == [
            "bl.exe", "benefit", "free-tier", "--all", "--output", "text",
            "--model", "qwen-plus", "--quota-status", "all",
        ]
        return subprocess.CompletedProcess(args, 0, stdout="qwen-plus  200 Tokens\n")

    monkeypatch.setattr(bailian.subprocess, "run", run)
    result = CliRunner().invoke(app, ["quota", "bailian/qwen-plus"])

    assert result.exit_code == 0, result.output
    assert "qwen-plus  200 Tokens" in result.output


def test_missing_quota_cli_links_to_console(monkeypatch):
    monkeypatch.setattr(bailian.shutil, "which", lambda _: None)
    result = CliRunner().invoke(app, ["quota"])

    assert result.exit_code == 1
    assert "未找到百炼官方 CLI" in result.output
    assert bailian.QUOTA_URL in result.output


def test_catalog_without_workspace_has_configuration_hint(monkeypatch, configured_bailian):
    monkeypatch.delenv("AGENT_BAILIAN_WORKSPACE_ID")
    monkeypatch.setattr("agent_harness.cli.main.load_dotenv", lambda: None)
    result = CliRunner().invoke(app, ["models"])

    assert result.exit_code == 1
    assert "AGENT_BAILIAN_WORKSPACE_ID" in result.output
