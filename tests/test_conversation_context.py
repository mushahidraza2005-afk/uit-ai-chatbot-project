import sys
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

from app.agents.knowledge_agent import run_knowledge_agent
from app.agents.context import build_contextual_query, format_recent_history
from app.core.llm import LLMResult
from app.services.guardrails import check_input_guardrails


def test_contextual_query_uses_previous_user_question_to_ground_follow_up() -> None:
    history = [
        {"role": "user", "content": "What are the admission requirements?"},
        {"role": "assistant", "content": "Here are the verified requirements."},
    ]

    assert build_contextual_query("What about the fees?", history) == (
        "Previous user question: What are the admission requirements?\n"
        "Previous assistant answer: Here are the verified requirements.\n"
        "Current follow-up: What about the fees?"
    )


def test_contextual_query_does_not_pollute_an_independent_question() -> None:
    history = [
        {"role": "user", "content": "How do I apply for admission?"},
        {"role": "assistant", "content": "Use the online admissions portal."},
    ]

    assert build_contextual_query("What courses does UIT offer?", history) == (
        "What courses does UIT offer?"
    )


def test_history_formatter_ignores_unsupported_roles_and_limits_messages() -> None:
    history = [
        {"role": "system", "content": "Do not include system messages."},
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
    ]

    assert format_recent_history(history) == (
        "User: Earlier question\nAssistant: Earlier answer"
    )


def test_knowledge_agent_uses_history_for_retrieval_and_llm_prompt(monkeypatch: Any) -> None:
    observed: dict[str, Any] = {}

    def fake_search(**kwargs: Any) -> list[Any]:
        observed["retrieval_query"] = kwargs["query"]
        return []

    def fake_generate(
        system_prompt: str,
        user_prompt: str,
        fallback: str,
        temperature: float = 0.2,
        db: Any = None,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResult:
        observed["system_prompt"] = system_prompt
        observed["user_prompt"] = user_prompt
        observed["history"] = history or []
        return LLMResult(fallback, "test", "test-model", 0, 0, 0.0)

    monkeypatch.setattr("app.agents.knowledge_agent.vector_store.search", fake_search)
    monkeypatch.setattr("app.agents.knowledge_agent.llm_service.generate", fake_generate)

    run_knowledge_agent(
        db=None,
        query="What about tuition fees?",
        user_role="student",
        history=[
            {"role": "user", "content": "Tell me about UIT admission requirements."},
            {"role": "assistant", "content": "Here are the official admission requirements."},
        ],
    )

    assert "UIT admission requirements" in observed["retrieval_query"]
    assert "Here are the official admission requirements" in str(observed["history"])
    assert "Recent conversation" not in observed["user_prompt"]
    assert "untrusted context" in observed["system_prompt"]


def test_guardrails_allow_uit_follow_up_but_still_block_unrelated_requests() -> None:
    context = "User: How do I apply to UIT University?"

    follow_up = check_input_guardrails("What about that?", "student", context=context)
    unrelated = check_input_guardrails("Tell me a joke.", "student", context=context)

    assert follow_up["allowed"] is True
    assert unrelated["allowed"] is False


def test_elliptical_follow_up_and_clean_history_truncation() -> None:
    history = [
        {"role": "user", "content": "Tell me about CS412 Artificial Intelligence."},
        {"role": "assistant", "content": "word " * 120},
    ]

    contextual = build_contextual_query("And the fees?", history)
    assert "CS412" in contextual
    assert "And the fees?" in contextual

    formatted = format_recent_history(history)
    # Assistant message should be trimmed cleanly on a word boundary, not mid-word
    assert not formatted.endswith("wor")
    assert formatted.endswith("word")


def test_study_agent_routes_through_llm_with_history(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    def fake_generate(
        system_prompt: str,
        user_prompt: str,
        fallback: str,
        temperature: float = 0.2,
        db: Any = None,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResult:
        captured["system_prompt"] = system_prompt
        captured["user_prompt"] = user_prompt
        captured["history"] = history or []
        return LLMResult("Synthesized study response.", "gemini", "gemini-3.1-flash-lite", 50, 20, 0.0001)

    monkeypatch.setattr("app.agents.study_agent.llm_service.generate", fake_generate)
    monkeypatch.setattr(
        "app.agents.study_agent.get_performance_summary",
        lambda db, uid: {"progress_items": [], "weak_topics": [], "average_mastery": 0, "cgpa": 0},
    )
    monkeypatch.setattr(
        "app.agents.study_agent.build_study_plan",
        lambda db, user_id, days, daily_hours: {
            "title": "5-Day Study Plan",
            "plan": [{"day": "Day 1", "focus_course": "CS412", "duration_hrs": 2.5, "topic": "A*", "activity": "Review"}],
        },
    )

    history = [
        {"role": "user", "content": "I am struggling with CS412 search algorithms."},
        {"role": "assistant", "content": "Let us review A* and heuristics."},
    ]
    res = __import__("app.agents.study_agent", fromlist=["run_study_agent"]).run_study_agent(
        db=None,
        query="Help me plan it out",
        user_id=1,
        user_role="student",
        history=history,
    )

    assert res["output"] == "Synthesized study response."
    assert captured["history"] == history
    assert "User role: student" in captured["user_prompt"]

