from types import SimpleNamespace

import pytest

from agent_harness.core.types import Message, ModelResponse
from agent_harness.models.litellm_adapter import LiteLLMClient
from agent_harness.models.scripted import ScriptedModelClient


@pytest.mark.asyncio
async def test_scripted_model_returns_response():
    model = ScriptedModelClient(
        responses=[
            ModelResponse(content="你好！"),
        ]
    )

    messages = [
        Message(role="user", content="你好"),
    ]

    response = await model.generate(messages)

    assert response.content == "你好！"
    assert len(model.calls) == 1
    assert model.calls[0]["messages"][0].content == "你好"

@pytest.mark.asyncio
async def test_litellm_client_converts_response(monkeypatch):
    captured_request = {}

    async def fake_acompletion(**kwargs):
        captured_request.update(kwargs)

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="你好！",
                        tool_calls=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=3,
            ),
        )

    monkeypatch.setattr(
        "agent_harness.models.litellm_adapter.acompletion",
        fake_acompletion,
    )

    model = LiteLLMClient(model="example/model")

    response = await model.generate(
        [Message(role="user", content="你好")]
    )

    assert captured_request["model"] == "example/model"
    assert captured_request["messages"] == [
        {"role": "user", "content": "你好"}
    ]
    assert response.content == "你好！"
    assert response.input_tokens == 10
    assert response.output_tokens == 3