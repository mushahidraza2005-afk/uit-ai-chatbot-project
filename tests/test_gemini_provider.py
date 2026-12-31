import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.llm import LLMService


@pytest.mark.parametrize("model", ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"])
def test_gemini_uses_new_key_format_temperature_and_structured_history(
    monkeypatch: Any,
    model: str,
) -> None:
    captured: dict[str, Any] = {}

    class FakeGemini:
        def __init__(self, **kwargs: Any) -> None:
            captured["configuration"] = kwargs

        def invoke(self, messages: list[Any]) -> Any:
            captured["messages"] = messages
            return SimpleNamespace(
                content="A grounded response.",
                usage_metadata={"input_tokens": 91, "output_tokens": 8},
            )

    monkeypatch.setattr("langchain_google_genai.ChatGoogleGenerativeAI", FakeGemini)
    service = LLMService()
    monkeypatch.setattr(service.settings, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(service.settings, "GEMINI_MODEL", model)
    monkeypatch.setattr(service.settings, "GEMINI_API_KEY", "  AQ.test-placeholder-key  ")

    result = service.generate(
        "Use only verified sources.",
        "What about the fees?\nVerified source: current fee schedule.",
        "Fallback response.",
        temperature=0.2,
        history=[
            {"role": "user", "content": "How do I apply?"},
            {"role": "assistant", "content": "Submit an application online."},
        ],
    )

    messages = captured["messages"]
    assert [message.type for message in messages] == ["system", "human", "ai", "human"]
    assert messages[1].content == "How do I apply?"
    assert messages[2].content == "Submit an application online."
    assert messages[3].content.startswith("What about the fees?")
    assert captured["configuration"]["google_api_key"] == "AQ.test-placeholder-key"
    assert captured["configuration"]["temperature"] == 1.0
    assert captured["configuration"]["thinking_config"] == {"thinking_level": "MINIMAL"}
    assert captured["configuration"]["timeout"] == 45
    assert captured["configuration"]["max_retries"] == 1
    assert result.content == "A grounded response."
    assert result.prompt_tokens == 91
    assert result.completion_tokens == 8
