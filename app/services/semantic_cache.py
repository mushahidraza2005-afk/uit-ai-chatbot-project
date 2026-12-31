"""Role-scoped Semantic Caching for reducing LLM latency and token cost."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.llm import cosine_similarity, llm_service
from app.db.models import SemanticCache


def _scope_for_user(role: str, user_id: int, intent_hint: str = "") -> str:
    # Personal schedule/progress queries must be scoped per-user to prevent cross-user leakage
    if intent_hint in ("scheduling", "study_coach"):
        return f"{role}:{user_id}"
    return f"{role}:global"


def lookup_cache(
    db: Session,
    query: str,
    role: str,
    user_id: int,
    intent_hint: str = "",
) -> Optional[Dict[str, Any]]:
    settings = get_settings()
    if not settings.SEMANTIC_CACHE_ENABLED:
        return None

    now = datetime.now(timezone.utc)
    scopes = [f"{role}:{user_id}", f"{role}:global"]
    if intent_hint in ("scheduling", "study_coach"):
        scopes = [f"{role}:{user_id}"]

    entries = (
        db.query(SemanticCache)
        .filter(SemanticCache.user_scope.in_(scopes), SemanticCache.expires_at > now)
        .order_by(SemanticCache.created_at.desc())
        .limit(120)
        .all()
    )
    if not entries:
        return None

    q_emb = llm_service.embed(query)
    best_entry: Optional[SemanticCache] = None
    best_sim = 0.0
    for entry in entries:
        sim = cosine_similarity(q_emb, entry.query_embedding_json or [])
        if sim > best_sim:
            best_sim = sim
            best_entry = entry

    if best_entry and best_sim >= settings.SEMANTIC_CACHE_THRESHOLD:
        best_entry.hit_count += 1
        db.commit()
        return {
            "response_text": best_entry.response_text,
            "agents_used": best_entry.agents_used_json or [],
            "agent_trace": best_entry.agent_trace_json or {},
            "citations": best_entry.citations_json or [],
            "similarity": round(best_sim, 4),
            "cache_entry_id": best_entry.id,
        }
    return None


def store_cache(
    db: Session,
    *,
    query: str,
    role: str,
    user_id: int,
    intent: str,
    response_text: str,
    agents_used: List[str],
    agent_trace: Dict[str, Any],
    citations: List[Dict[str, Any]],
) -> None:
    settings = get_settings()
    if not settings.SEMANTIC_CACHE_ENABLED or not response_text:
        return
    # Avoid caching error or auth-denial responses
    if "access denied" in response_text.lower() or intent == "denied":
        return

    scope = _scope_for_user(role, user_id, intent)
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=settings.SEMANTIC_CACHE_TTL_SECONDS)
    entry = SemanticCache(
        query_text=query.strip(),
        query_embedding_json=llm_service.embed(query),
        user_scope=scope,
        intent=intent,
        response_text=response_text,
        agents_used_json=agents_used,
        agent_trace_json=agent_trace,
        citations_json=citations,
        hit_count=0,
        expires_at=expires_at,
    )
    db.add(entry)
    db.commit()


def cache_stats(db: Session) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    rows = db.query(SemanticCache).all()
    active = [r for r in rows if (r.expires_at.replace(tzinfo=timezone.utc) if r.expires_at.tzinfo is None else r.expires_at) > now]
    total_hits = sum(r.hit_count for r in rows)
    return {
        "total_entries": len(rows),
        "active_entries": len(active),
        "total_hits": total_hits,
    }


def clear_cache(db: Session) -> int:
    count = db.query(SemanticCache).delete()
    db.commit()
    return int(count)

# UIT-only cache entries are validated by the orchestrator before use.
