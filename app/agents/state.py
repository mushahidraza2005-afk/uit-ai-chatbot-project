"""Shared TypedDict state passed through the LangGraph multi-agent orchestrator."""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict


class CompanionState(TypedDict, total=False):
    request_id: str
    query: str
    contextual_query: str
    user_id: int
    user_role: str
    user_name: str
    user_context: Dict[str, Any]
    history: List[Dict[str, str]]
    optimization_mode: str  # "optimized" | "baseline"
    intent: str
    selected_agents: List[str]
    rbac_blocked: bool
    guardrail_blocked: bool
    guardrail_report: Dict[str, Any]
    sql_evidence: Dict[str, Any]
    rag_hits: List[Dict[str, Any]]
    cache_hit: bool
    cache_similarity: float
    agent_outputs: Dict[str, str]
    tool_trace: List[Dict[str, Any]]
    citations: List[Dict[str, Any]]
    follow_up_questions: List[str]
    active_provider: str
    active_model: str
    agent_mode: str
    rag_chunks_retrieved: int
    final_response: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    routing_reason: str
