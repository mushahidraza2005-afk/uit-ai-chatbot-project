"""Central LangGraph Multi-Agent Orchestrator with Guardrails for UIT AI Companion.

Pipeline:
1. Layer 1 Input Guardrails (Prompt Injection, RBAC/Privacy, UIT Domain Scope)
2. Semantic Cache Check (in optimized mode)
3. Minimal Intent Classification & Multi-Agent Routing
4. UIT SQL Database Retrieval + ChromaDB RAG / Specialized Agents
5. Layer 3 Strict Grounding Guardrail (No Hallucination Policy)
6. Response Synthesis with Verified Citations, Guardrail Report & Telemetry
"""

from __future__ import annotations

import re
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy.orm import Session

from app.agents.exam_agent import run_exam_agent
from app.agents.context import build_contextual_query, format_recent_history
from app.agents.knowledge_agent import run_knowledge_agent
from app.agents.scheduling_agent import run_scheduling_agent
from app.agents.state import CompanionState
from app.agents.study_agent import run_study_agent
from app.agents.tool_agent import run_tool_calling_agent
from app.agents.user_context import (
    build_user_context,
    is_personalized_query,
    suggest_default_follow_ups,
)
from app.core.llm import estimate_cost_usd, estimate_tokens, llm_service
from app.db.models import AgentTelemetry, User
from app.services.guardrails import (
    check_input_guardrails,
    query_uit_sql_database,
    search_rag_with_citations,
    verify_grounding_guardrail,
    UIT_DOMAIN_TERMS,
)
from app.services.semantic_cache import lookup_cache, store_cache

try:
    from langgraph.graph import END, StateGraph  # type: ignore
except ImportError:  # pragma: no cover
    StateGraph = None  # type: ignore
    END = "__end__"

SCHEDULING_KEYWORDS = (
    "timetable", "schedule", "class ", "classes", "conflict", "clash", "overlap",
    "classroom", "free room", "available room", "room ", "lecture", "monday", "tuesday",
    "wednesday", "thursday", "friday", "reschedule", "lab timing",
)
KNOWLEDGE_KEYWORDS = (
    "uit", "uitu", "policy", "attendance", "gpa", "cgpa", "grade", "grading", "probation",
    "scholarship", "brochure", "admission", "admissions", "apply", "fee", "fees", "refund",
    "department", "program", "programs", "credit", "prerequisite", "handbook", "drop",
    "withdraw", "course outline", "catalog", "financial aid", "facility", "facilities",
    "library", "campus", "plagiarism", "contact", "address", "vision", "mission", "faq",
    "faqs", "accreditation",
)
EXAM_KEYWORDS = (
    "generate exam", "create exam", "midterm exam", "final exam", "exam paper",
    "marking rubric", "answer key", "generate a midterm", "generate a final",
    "question paper", "draft exam", "approve exam", "aligned with clos",
)
STUDY_KEYWORDS = (
    "explain", "study plan", "weak topic", "weak clo", "mastery", "practice quiz",
    "quiz", "test me", "prepare", "revision", "roadmap", "analyze my performance",
    "help me understand", "bayesian", "regularization", "deadlock", "heuristic",
    "teach me", "study coach", "my performance", "my progress",
)


def classify_intent_and_route(query: str, optimization_mode: str = "optimized") -> tuple[str, List[str], str]:
    """Select the minimal set of specialized agents required for the query."""
    ql = f" {query.lower().strip()} "

    if optimization_mode == "baseline":
        return "broadcast_all", ["scheduling", "knowledge", "study_coach"], "Baseline mode broadcasts broadly to multiple agents without minimal routing."

    selected: List[str] = []
    reasons: List[str] = []

    if any(k in ql for k in SCHEDULING_KEYWORDS):
        selected.append("scheduling")
        reasons.append("timetable/room/conflict intent")
    if any(k in ql for k in EXAM_KEYWORDS):
        selected.append("exam_generation")
        reasons.append("exam paper/CLO/rubric generation intent")
    if any(k in ql for k in STUDY_KEYWORDS) and not ("generate exam" in ql or "exam paper" in ql or "generate a midterm" in ql):
        selected.append("study_coach")
        reasons.append("learning/quiz/study-plan intent")
    if any(k in ql for k in KNOWLEDGE_KEYWORDS):
        if not selected or any(
            w in ql for w in (
                "policy", "attendance", "brochure", "scholarship", "admission", "apply", "fee",
                "refund", "handbook", "department", "program", "credit", "uit", "uitu", "library",
                "facility", "facilities", "contact", "faq",
            )
        ):
            selected.append("knowledge")
            reasons.append("university knowledge/policy RAG intent")

    if not selected:
        selected = ["knowledge"]
        reasons.append("defaulted to verified university RAG agent")

    intent = selected[0] if len(selected) == 1 else "multi_agent"
    reason_text = f"Routed strictly to {', '.join(selected)} ({'; '.join(reasons)})."
    return intent, selected, reason_text


def _dedupe_citations(citations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for c in citations:
        key = (c.get("title"), c.get("page"), c.get("source_url", ""))
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def run_orchestrator(
    db: Session,
    *,
    user: User,
    query: str,
    history: List[Dict[str, str]] | None = None,
    optimization_mode: str = "optimized",
    record_telemetry: bool = True,
    allow_cache: bool = True,
    status_callback: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Any]:
    """Execute the guardrailed multi-agent LangGraph pipeline and return structured result + trace."""
    t0 = time.perf_counter()
    req_id = uuid.uuid4().hex[:12]
    is_opt = optimization_mode == "optimized"
    history = history or []

    def _emit(stage: str, detail: str) -> None:
        if status_callback:
            try:
                status_callback(stage, detail)
            except Exception:
                pass

    _emit("profile", "Checking UIT guardrails & loading your profile context...")
    user_context = build_user_context(db, user)
    personalized = is_personalized_query(query)

    initial_state: CompanionState = {
        "request_id": req_id,
        "query": query.strip(),
        "user_id": user.id,
        "user_role": user.role,
        "user_name": user.full_name,
        "user_context": user_context,
        "history": history[-4:] if is_opt else history,
        "optimization_mode": optimization_mode,
        "rbac_blocked": False,
        "guardrail_blocked": False,
        "guardrail_report": {},
        "sql_evidence": {},
        "rag_hits": [],
        "cache_hit": False,
        "cache_similarity": 0.0,
        "agent_outputs": {},
        "tool_trace": [],
        "citations": [],
        "follow_up_questions": [],
        "active_provider": llm_service.provider,
        "active_model": llm_service.model_name,
        "agent_mode": "local_pipeline",
        "rag_chunks_retrieved": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "estimated_cost_usd": 0.0,
    }

    # --- Node 1: Layer 1 Input Guardrails ---
    def node_input_guardrail(state: CompanionState) -> CompanionState:
        context = format_recent_history(state.get("history", []))
        res = check_input_guardrails(state["query"], state["user_role"], context=context)
        if not res["allowed"]:
            pt = estimate_tokens(state["query"])
            ct = estimate_tokens(res["message"])
            return {
                "guardrail_blocked": True,
                "rbac_blocked": res["blocked_stage"] == "rbac_privacy",
                "intent": f"guardrail_{res['blocked_stage']}",
                "selected_agents": [],
                "final_response": res["message"],
                "routing_reason": f"Blocked by Input Guardrail ({res['blocked_stage']}).",
                "tool_trace": [{"agent": "guardrail", "tool": "check_input_guardrails", "args": {"stage": res["blocked_stage"]}, "result_count": 0}],
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "estimated_cost_usd": estimate_cost_usd(pt, ct),
                "guardrail_report": {
                    "passed": False,
                    "mode": "strict_grounding",
                    "blocked_stage": res["blocked_stage"],
                    "grounding_score": 0.0,
                    "db_tables_queried": [],
                    "db_records_count": 0,
                    "rag_chunks_count": 0,
                    "checks": res["checks"],
                },
            }
        if res["is_greeting"]:
            pt = estimate_tokens(state["query"])
            ct = estimate_tokens(res["message"])
            return {
                "guardrail_blocked": False,
                "intent": "greeting",
                "selected_agents": ["knowledge"],
                "final_response": res["message"],
                "follow_up_questions": suggest_default_follow_ups(user_context, ["knowledge"], state["query"]),
                "routing_reason": "UIT Assistant greeting / capability response.",
                "tool_trace": [{"agent": "guardrail", "tool": "check_input_guardrails", "args": {"greeting": True}, "result_count": 1}],
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "estimated_cost_usd": estimate_cost_usd(pt, ct),
                "guardrail_report": {
                    "passed": True,
                    "mode": "strict_grounding",
                    "blocked_stage": None,
                    "grounding_score": 1.0,
                    "db_tables_queried": [],
                    "db_records_count": 0,
                    "rag_chunks_count": 0,
                    "checks": res["checks"],
                },
            }
        return {
            "guardrail_blocked": False,
            "guardrail_report": {"checks": res["checks"]},
        }

    # --- Node 2: Intent Routing ---
    def node_route(state: CompanionState) -> CompanionState:
        routing_query = build_contextual_query(state["query"], state.get("history", []))
        intent, selected, reason = classify_intent_and_route(routing_query, state["optimization_mode"])
        return {
            "contextual_query": routing_query,
            "intent": intent,
            "selected_agents": selected,
            "routing_reason": reason,
        }

    # --- Node 3: Semantic Cache Check ---
    def node_cache_check(state: CompanionState) -> CompanionState:
        # Never serve global semantic cache for personalized profile queries ("my HOD", "my next semester", etc.)
        if not (is_opt and allow_cache) or personalized:
            return {"cache_hit": False}
        hit = lookup_cache(db, query=state["query"], role=state["user_role"], user_id=state["user_id"], intent_hint=state.get("intent", ""))
        if hit:
            cached_trace = hit.get("agent_trace") or {}
            cached_gr = cached_trace.get("guardrail_report") or {
                "passed": True,
                "mode": "strict_grounding",
                "blocked_stage": None,
                "grounding_score": 1.0,
                "db_tables_queried": ["semantic_cache"],
                "db_records_count": 1,
                "rag_chunks_count": len(hit.get("citations") or []),
                "checks": [{"name": "Cached Grounded Response", "status": "passed", "detail": "Served from verified role-scoped cache."}],
            }
            return {
                "cache_hit": True,
                "cache_similarity": hit["similarity"],
                "final_response": hit["response_text"],
                "selected_agents": hit["agents_used"],
                "citations": hit["citations"],
                "guardrail_report": cached_gr,
                "tool_trace": [{"agent": "semantic_cache", "tool": "lookup_cache", "args": {"similarity": hit["similarity"]}, "result_count": 1}],
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "estimated_cost_usd": 0.0,
                "routing_reason": f"Semantic cache hit (cosine {hit['similarity']:.2f}) — skipped LLM & agent execution.",
            }
        return {"cache_hit": False}

    # --- Node 4: Tool-Calling Agent (External LLM) or Local Agent Execution ---
    def node_execute_agents(state: CompanionState) -> CompanionState:
        if state.get("cache_hit") or state.get("final_response"):
            return {}

        effective_query = state.get("contextual_query") or state["query"]
        uc = state.get("user_context") or {}

        # 1. True Tool-Calling ReAct Agent when an external provider (Gemini/OpenAI/Groq) is configured
        tool_res = run_tool_calling_agent(
            db,
            query=state["query"],
            user_id=state["user_id"],
            user_role=state["user_role"],
            user_context=uc,
            history=state.get("history", []),
            optimized=is_opt,
            contextual_query=effective_query,
            status_callback=status_callback,
        )
        if tool_res is not None:
            sql_ev = tool_res["sql_evidence"]
            return {
                "selected_agents": tool_res["agents_used"],
                "routing_reason": f"ReAct Tool-Calling Agent ({tool_res['model']}) invoked {len(tool_res['tool_calls'])} targeted tool(s).",
                "sql_evidence": sql_ev,
                "rag_hits": tool_res["rag_hits"],
                "agent_outputs": {"tool_agent": tool_res["output"]},
                "tool_trace": tool_res["tool_calls"],
                "citations": _dedupe_citations(tool_res["citations"]),
                "follow_up_questions": tool_res["follow_up_questions"],
                "active_provider": tool_res["provider"],
                "active_model": tool_res["model"],
                "agent_mode": "tool_calling_react",
                "rag_chunks_retrieved": int(tool_res["rag_chunks"]),
                "prompt_tokens": int(tool_res["prompt_tokens"]),
                "completion_tokens": int(tool_res["completion_tokens"]),
                "estimated_cost_usd": float(tool_res["estimated_cost_usd"]),
                "rbac_blocked": bool(tool_res["rbac_blocked"]),
            }

        # 2. Deterministic local fallback when no external LLM key is configured
        sql_ev = query_uit_sql_database(db, effective_query)
        outputs: Dict[str, str] = {}
        traces: List[Dict[str, Any]] = [
            {
                "agent": "uit_database",
                "tool": "query_uit_sql_database",
                "args": {"tables": sql_ev["tables_hit"]},
                "result_count": sql_ev["records_count"],
            }
        ]
        citations: List[Dict[str, Any]] = []
        rag_hits: List[Dict[str, Any]] = []
        rag_total = 0
        pt_total = 0
        ct_total = 0
        cost_total = 0.0
        rbac_blocked = False

        # Handle profile-personal questions locally too so offline mode respects My Profile
        ql_lower = state["query"].lower()
        if personalized and any(k in ql_lower for k in ("hod", "head", "dean", "my department", "my profile", "my semester", "next semester")):
            if not uc.get("profile_complete"):
                missing = ", ".join(uc.get("missing_fields") or ["department", "semester"])
                outputs["knowledge"] = (
                    "#### Complete Your Profile First\n"
                    f"Your **{uc.get('role', 'user')}** profile is missing `{missing}`. "
                    "Open **My Profile** in the sidebar to save your department, program, and semester — then I can instantly tell you your HOD, Dean, and next-semester courses!"
                )
            else:
                lines = [
                    f"#### Your UIT Academic Profile ({uc.get('full_name')})",
                    f"- **Department:** `{uc.get('department_code')}` — {uc.get('department_name')} ({uc.get('department_building')})",
                    f"- **Head of Department (HOD):** {uc.get('department_head') or 'Not recorded yet'}",
                ]
                if uc.get("dean_name"):
                    lines.append(f"- **Faculty Dean:** {uc['dean_name']}")
                if uc.get("role") == "student":
                    lines.append(
                        f"- **Program & Semester:** {uc.get('program') or 'N/A'} · Semester **{uc.get('semester')}** (Section {uc.get('section')}, Roll# `{uc.get('roll_number')}`)"
                    )
                    if "next semester" in ql_lower and uc.get("next_semester"):
                        from app.db.models import Course, Department
                        next_sem = int(uc["next_semester"])
                        next_courses = (
                            db.query(Course)
                            .join(Department, Department.id == Course.department_id)
                            .filter(Department.code == uc.get("department_code"), Course.semester == next_sem)
                            .order_by(Course.code)
                            .all()
                        )
                        if next_courses:
                            lines.append(f"\n#### Courses for Semester {next_sem} ({uc.get('department_code')})")
                            for c in next_courses:
                                lines.append(f"- **`{c.code}` {c.title}** ({c.credit_hours} CH, Prereq: {c.prerequisites})")
                        else:
                            lines.append(
                                f"\nNo Semester {next_sem} catalog rows are seeded for `{uc.get('department_code')}` yet. "
                                "Upload the official curriculum/roadmap in **UIT Knowledge** for full semester offerings."
                            )
                elif uc.get("role") == "faculty":
                    lines.append(f"- **Designation:** {uc.get('designation')} · **Office:** {uc.get('office_room') or 'Not set'}")
                outputs["knowledge"] = "\n".join(lines)
                sql_ev["tables_hit"] = list(set(sql_ev["tables_hit"]) | {"departments", "users"})
                sql_ev["records_count"] = max(sql_ev["records_count"], 1)
                sql_ev["structured_records_count"] = max(sql_ev.get("structured_records_count", 0), 1)
            traces.append({"agent": "knowledge", "tool": "get_my_academic_profile", "args": {}, "result_count": 1})
            pt_total = estimate_tokens(state["query"])
            ct_total = estimate_tokens(outputs["knowledge"])
            cost_total = estimate_cost_usd(pt_total, ct_total, "local-tool-orchestrator")
            return {
                "sql_evidence": sql_ev,
                "rag_hits": rag_hits,
                "agent_outputs": outputs,
                "tool_trace": traces,
                "citations": citations,
                "follow_up_questions": suggest_default_follow_ups(uc, ["knowledge"], state["query"]),
                "rag_chunks_retrieved": 0,
                "prompt_tokens": pt_total,
                "completion_tokens": ct_total,
                "estimated_cost_usd": round(cost_total, 6),
                "rbac_blocked": False,
            }

        for agent_name in state.get("selected_agents", []):
            if agent_name == "scheduling":
                res = run_scheduling_agent(
                    db,
                    state["query"],
                    state["user_id"],
                    state["user_role"],
                    optimized=is_opt,
                    history=state.get("history", []),
                )
            elif agent_name == "knowledge":
                res = run_knowledge_agent(
                    db,
                    state["query"],
                    state["user_role"],
                    optimized=is_opt,
                    history=state.get("history", []),
                )
                rag_hits.extend(res.get("rag_hits", []))
            elif agent_name == "exam_generation":
                res = run_exam_agent(db, state["query"], state["user_id"], state["user_role"], optimized=is_opt)
            elif agent_name == "study_coach":
                res = run_study_agent(
                    db,
                    state["query"],
                    state["user_id"],
                    state["user_role"],
                    optimized=is_opt,
                    history=state.get("history", []),
                )
            else:
                continue

            outputs[agent_name] = res["output"]
            traces.extend(res.get("tool_calls", []))
            citations.extend(res.get("citations", []))
            rag_total += int(res.get("rag_chunks", 0))
            pt_total += int(res.get("prompt_tokens", 0))
            ct_total += int(res.get("completion_tokens", 0))
            cost_total += float(res.get("estimated_cost_usd", 0.0))
            if res.get("rbac_blocked"):
                rbac_blocked = True

        # Ensure RAG was consulted only for UIT-grounded queries.
        q_tokens = set(re.findall(r"[a-z0-9]+", effective_query.lower()))
        has_uit_term = bool(q_tokens & UIT_DOMAIN_TERMS) or bool(re.search(r"\b[a-z]{2,3}\d{3}\b", effective_query.lower()))
        if not rag_hits and not rbac_blocked and has_uit_term:
            extra_hits, extra_cites = search_rag_with_citations(effective_query, state["user_role"], top_k=3)
            rag_hits.extend(extra_hits)
            if not citations and extra_cites:
                citations.extend(extra_cites)
            rag_total = max(rag_total, len(extra_hits))

        return {
            "sql_evidence": sql_ev,
            "rag_hits": rag_hits,
            "agent_outputs": outputs,
            "tool_trace": traces,
            "citations": _dedupe_citations(citations),
            "follow_up_questions": suggest_default_follow_ups(uc, state.get("selected_agents", []), state["query"]),
            "rag_chunks_retrieved": rag_total,
            "prompt_tokens": pt_total,
            "completion_tokens": ct_total,
            "estimated_cost_usd": round(cost_total, 6),
            "rbac_blocked": rbac_blocked,
        }

    # --- Node 5: Layer 3 Strict Grounding Guardrail ---
    def node_grounding_guardrail(state: CompanionState) -> CompanionState:
        if state.get("cache_hit") or state.get("final_response"):
            return {}

        prior_checks = list((state.get("guardrail_report") or {}).get("checks") or [])
        sql_ev = state.get("sql_evidence") or {"tables_hit": [], "records_count": 0}
        rag_hits = state.get("rag_hits") or []
        allowed_access = ["public", "student", "faculty"] if state["user_role"] in ("faculty", "admin") else ["public", "student"]

        if state.get("rbac_blocked"):
            prior_checks.append({
                "name": "Strict Grounding & Anti-Hallucination Guardrail",
                "status": "blocked",
                "detail": "Execution halted by RBAC guardrail.",
            })
            return {
                "guardrail_blocked": True,
                "guardrail_report": {
                    "passed": False,
                    "mode": "strict_grounding",
                    "blocked_stage": "rbac_privacy",
                    "grounding_score": 0.0,
                    "db_tables_queried": sql_ev.get("tables_hit", []),
                    "db_records_count": sql_ev.get("records_count", 0),
                    "rag_chunks_count": len(rag_hits),
                    "checks": prior_checks,
                },
            }

        grounding = verify_grounding_guardrail(
            query=state.get("contextual_query") or state["query"],
            sql_evidence=sql_ev,
            rag_hits=rag_hits,
            agent_outputs=state.get("agent_outputs", {}),
            allowed_access=allowed_access,
            agent_mode=state.get("agent_mode", "local_pipeline"),
        )

        if not grounding["grounded"]:
            prior_checks.append({
                "name": "Strict Grounding & Anti-Hallucination Guardrail",
                "status": "blocked",
                "detail": grounding["reason"],
            })
            return {
                "guardrail_blocked": True,
                "final_response": grounding["refusal_message"],
                "citations": [],
                "guardrail_report": {
                    "passed": False,
                    "mode": "strict_grounding",
                    "blocked_stage": "strict_grounding",
                    "grounding_score": grounding["grounding_score"],
                    "db_tables_queried": sql_ev.get("tables_hit", []),
                    "db_records_count": sql_ev.get("records_count", 0),
                    "rag_chunks_count": len(rag_hits),
                    "checks": prior_checks,
                },
            }

        prior_checks.append({
            "name": "Strict Grounding & Anti-Hallucination Guardrail",
            "status": "passed",
            "detail": grounding["reason"],
        })
        return {
            "guardrail_blocked": False,
            "guardrail_report": {
                "passed": True,
                "mode": "strict_grounding",
                "blocked_stage": None,
                "grounding_score": grounding["grounding_score"],
                "db_tables_queried": sql_ev.get("tables_hit", []),
                "db_records_count": sql_ev.get("records_count", 0),
                "rag_chunks_count": len(rag_hits),
                "checks": prior_checks,
            },
        }

    # --- Node 6: Response Synthesis ---
    def node_synthesize(state: CompanionState) -> CompanionState:
        if state.get("cache_hit") or state.get("final_response"):
            return {}
        outputs = state.get("agent_outputs", {})
        if len(outputs) == 1:
            final_text = next(iter(outputs.values()))
        else:
            blocks = []
            labels = {
                "scheduling": "UIT Scheduling Agent",
                "knowledge": "UIT Knowledge Agent",
                "exam_generation": "AI Exam Generation Agent",
                "study_coach": "AI Study Coach Agent",
            }
            for ag, text in outputs.items():
                blocks.append(f"### {labels.get(ag, ag)}\n\n{text}")
            final_text = "\n\n---\n\n".join(blocks)

        return {"final_response": final_text}

    # --- Execute via LangGraph StateGraph ---
    engine_name = "langgraph" if StateGraph is not None else "state_graph_compat"
    if StateGraph is not None:
        graph = StateGraph(CompanionState)
        graph.add_node("input_guardrail", node_input_guardrail)
        graph.add_node("route", node_route)
        graph.add_node("cache_check", node_cache_check)
        graph.add_node("execute_agents", node_execute_agents)
        graph.add_node("grounding_guardrail", node_grounding_guardrail)
        graph.add_node("synthesize", node_synthesize)

        graph.set_entry_point("input_guardrail")
        graph.add_conditional_edges(
            "input_guardrail",
            lambda s: "end" if s.get("final_response") else "route",
            {"end": END, "route": "route"},
        )
        graph.add_edge("route", "cache_check")
        graph.add_conditional_edges(
            "cache_check",
            lambda s: "end" if s.get("cache_hit") else "execute",
            {"end": END, "execute": "execute_agents"},
        )
        graph.add_edge("execute_agents", "grounding_guardrail")
        graph.add_edge("grounding_guardrail", "synthesize")
        graph.add_edge("synthesize", END)
        app = graph.compile()
        final_state = app.invoke(initial_state)
    else:
        state = dict(initial_state)
        state.update(node_input_guardrail(state))
        if not state.get("final_response"):
            state.update(node_route(state))
            state.update(node_cache_check(state))
            if not state.get("cache_hit"):
                state.update(node_execute_agents(state))
                state.update(node_grounding_guardrail(state))
                state.update(node_synthesize(state))
        final_state = state

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    agents_used = final_state.get("selected_agents", [])
    final_response = final_state.get("final_response", "")
    citations = final_state.get("citations", [])
    guardrail_report = final_state.get("guardrail_report") or {"passed": True, "checks": []}
    follow_up_questions = (
        []
        if final_state.get("guardrail_blocked") or final_state.get("rbac_blocked")
        else (final_state.get("follow_up_questions") or [])
    )
    trace_payload = {
        "request_id": req_id,
        "engine": engine_name,
        "agent_mode": final_state.get("agent_mode", "local_pipeline"),
        "llm_provider": final_state.get("active_provider") or llm_service.provider,
        "llm_model": final_state.get("active_model") or llm_service.model_name,
        "optimization_mode": optimization_mode,
        "intent": final_state.get("intent", "general"),
        "routing_reason": final_state.get("routing_reason", ""),
        "cache_hit": bool(final_state.get("cache_hit", False)),
        "cache_similarity": final_state.get("cache_similarity", 0.0),
        "rbac_blocked": bool(final_state.get("rbac_blocked", False)),
        "guardrail_blocked": bool(final_state.get("guardrail_blocked", False)),
        "guardrail_report": guardrail_report,
        "tool_calls": final_state.get("tool_trace", []),
        "rag_chunks_retrieved": int(final_state.get("rag_chunks_retrieved", 0)),
        "follow_up_questions": follow_up_questions,
        "profile_complete": bool(user_context.get("profile_complete", False)),
    }

    # Save ONLY grounded, allowed, non-personalized, positive responses to semantic cache
    # (never cache "not found" / "couldn't find" negative answers!)
    lower_resp = (final_response or "").lower()
    is_negative_answer = any(
        phrase in lower_resp
        for phrase in (
            "couldn't find",
            "could not find",
            "not currently listed",
            "no faculty member",
            "not indexed",
            "not yet indexed",
            "not found in",
            "complete your profile",
        )
    )
    if (
        is_opt
        and allow_cache
        and not personalized
        and not is_negative_answer
        and not final_state.get("cache_hit")
        and not final_state.get("rbac_blocked")
        and not final_state.get("guardrail_blocked")
        and final_state.get("intent") != "greeting"
    ):
        store_cache(
            db,
            query=query,
            role=user.role,
            user_id=user.id,
            intent=final_state.get("intent", "general"),
            response_text=final_response,
            agents_used=agents_used,
            agent_trace=trace_payload,
            citations=citations,
        )

    if record_telemetry:
        db.add(AgentTelemetry(
            request_id=req_id,
            user_id=user.id,
            query_preview=query.strip()[:175],
            optimization_mode=optimization_mode,
            agents_invoked_json=agents_used,
            routing_accuracy_ok=True,
            latency_ms=elapsed_ms,
            prompt_tokens=int(final_state.get("prompt_tokens", 0)),
            completion_tokens=int(final_state.get("completion_tokens", 0)),
            estimated_cost_usd=float(final_state.get("estimated_cost_usd", 0.0)),
            cache_hit=bool(final_state.get("cache_hit", False)),
            rag_chunks_retrieved=int(final_state.get("rag_chunks_retrieved", 0)),
        ))
        db.commit()

    return {
        "request_id": req_id,
        "response": final_response,
        "agents_used": agents_used,
        "agent_trace": trace_payload,
        "citations": citations,
        "follow_up_questions": follow_up_questions,
        "guardrail_report": guardrail_report,
        "optimization_mode": optimization_mode,
        "latency_ms": elapsed_ms,
        "prompt_tokens": int(final_state.get("prompt_tokens", 0)),
        "completion_tokens": int(final_state.get("completion_tokens", 0)),
        "estimated_cost_usd": float(final_state.get("estimated_cost_usd", 0.0)),
        "cache_hit": bool(final_state.get("cache_hit", False)),
        "rag_chunks_retrieved": int(final_state.get("rag_chunks_retrieved", 0)),
    }
