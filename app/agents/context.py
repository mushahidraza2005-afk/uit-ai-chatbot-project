from __future__ import annotations

import re
from typing import Dict, List

MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_MESSAGE_CHARS = 400
FOLLOW_UP_REFERENCES = re.compile(
    r"\b(?:it|its|they|them|their|this|that|these|those|there|same|one|ones|"
    r"former|latter|above|previous|earlier|more|else|again|instead)\b|"
    r"\b(?:what|how) about\b|"
    r"^\s*(?:and|also|or|but|how much|tell me more|more details|prerequisites?|deadlines?|fees?)\b",
    re.IGNORECASE,
)


def _truncate_cleanly(text: str, limit: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    window = cleaned[:limit]
    boundary = max(window.rfind("\n"), window.rfind(". "), window.rfind(" "))
    if boundary >= limit // 2:
        return window[:boundary].rstrip()
    return window.rstrip()


def is_follow_up_query(query: str) -> bool:
    return bool(FOLLOW_UP_REFERENCES.search((query or "").strip()))


def normalize_conversation_history(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    normalized = []
    for message in history[-MAX_HISTORY_MESSAGES:]:
        role = message.get("role")
        content = message.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            continue
        normalized.append({
            "role": role,
            "content": _truncate_cleanly(content, MAX_HISTORY_MESSAGE_CHARS),
        })
    return normalized


def format_recent_history(history: List[Dict[str, str]]) -> str:
    return "\n".join(
        f"{message['role'].title()}: {message['content']}"
        for message in normalize_conversation_history(history)
    )


def build_contextual_query(query: str, history: List[Dict[str, str]]) -> str:
    normalized_query = query.strip()
    if not FOLLOW_UP_REFERENCES.search(normalized_query):
        return normalized_query

    recent = normalize_conversation_history(history)
    previous_user_question = next(
        (
            message["content"]
            for message in reversed(recent)
            if message["role"] == "user"
        ),
        "",
    )
    if not previous_user_question:
        return normalized_query

    previous_answer = next(
        (
            message["content"]
            for message in reversed(recent)
            if message["role"] == "assistant"
        ),
        "",
    )
    context = f"Previous user question: {previous_user_question}\n"
    if previous_answer:
        context += f"Previous assistant answer: {previous_answer}\n"
    return f"{context}Current follow-up: {normalized_query}"
