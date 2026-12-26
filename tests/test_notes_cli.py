import json
from pathlib import Path
from shutil import copyfile

from typer.testing import CliRunner

from agent_harness.cli.main import app
from agent_harness.core.types import ModelResponse, ToolCall
from agent_harness.models.scripted import ScriptedModelClient

NOTES = Path(__file__).parent / "fixtures" / "notes"
QUESTION = "项目现在用什么数据库，为什么？"


def make_model(paths: list[str], answer: str) -> ScriptedModelClient:
    return ScriptedModelClient([
        ModelResponse(tool_calls=[
            ToolCall(id="search", name="search_text", args={"query": "数据库"}),
        ]),
        ModelResponse(tool_calls=[
            ToolCall(id=f"read-{index}", name="read_file", args={"path": path})
            for index, path in enumerate(paths)
        ]),
        ModelResponse(content=answer),
    ])


def configure_model(monkeypatch, tmp_path, model):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_MODEL", "openai/qwen4-max")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-test")
    monkeypatch.setattr("agent_harness.cli.main.load_dotenv", lambda: None)
    monkeypatch.setattr(
        "agent_harness.cli.main.LiteLLMClient", lambda **kwargs: model
    )


def test_notes_run_registers_each_read(monkeypatch, tmp_path):
    answer = "目前使用 SQLite，方便单机部署。[S1] PostgreSQL 是未来计划。[S2]"
    model = make_model(["current.md", "plan.md"], answer)
    configure_model(monkeypatch, tmp_path, model)

    result = CliRunner().invoke(app, ["run", QUESTION, "--notes-dir", str(NOTES)])

    assert result.exit_code == 0, result.output
    assert answer in result.output
    assert "[S1] current.md" in result.output
    assert "[S2] plan.md" in result.output
    search_result = model.calls[1]["messages"][-1]
    hits = json.loads(search_result.content)
    assert {hit["path"] for hit in hits} == {"current.md", "plan.md"}


def test_only_plan_reports_insufficient_evidence(monkeypatch, tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    copyfile(NOTES / "plan.md", notes / "plan.md")
    answer = "现有笔记只描述了未来计划，无法确认当前数据库。"
    model = make_model(["plan.md"], answer)
    configure_model(monkeypatch, tmp_path, model)

    result = CliRunner().invoke(app, ["run", QUESTION, "--notes-dir", str(notes)])

    assert result.exit_code == 0, result.output
    assert answer in result.output
    assert "current.md" not in model.calls[1]["messages"][-1].content


def test_notes_chat_withholds_invalid_answer(monkeypatch, tmp_path):
    draft = "这段未通过校验的正文不应显示。[S9]"
    configure_model(monkeypatch, tmp_path, make_model(["current.md"], draft))

    result = CliRunner().invoke(
        app, ["chat", "--notes-dir", str(NOTES)], input=f"{QUESTION}\nexit\n"
    )

    assert result.exit_code == 0, result.output
    assert "开始调用工具：read_file" in result.output
    assert "引用了未登记的来源：S9" in result.output
    assert draft not in result.output
    log = (tmp_path / "logs" / "agent.jsonl").read_text(encoding="utf-8")
    assert draft not in log


def test_notes_chat_prints_validated_answer_once(monkeypatch, tmp_path):
    answer = "目前使用 SQLite，方便单机部署。[S1]"
    configure_model(monkeypatch, tmp_path, make_model(["current.md"], answer))

    result = CliRunner().invoke(
        app, ["chat", "--notes-dir", str(NOTES)], input=f"{QUESTION}\nexit\n"
    )

    assert result.exit_code == 0, result.output
    assert result.output.count(answer) == 1
    assert result.output.index("任务结束") < result.output.index(answer)
    assert "[S1] current.md" in result.output
    log = (tmp_path / "logs" / "agent.jsonl").read_text(encoding="utf-8")
    assert answer not in log
