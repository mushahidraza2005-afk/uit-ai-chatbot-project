"""Fast Folder-Navigating ReAct Agent Engine for UIT AI Companion.

Performance & architecture highlights:
- Uses a compact 3-tool Folder-Navigator toolbelt (~400 schema tokens vs ~1,700)
  plus a tiny role-scoped `<knowledge_folders>` tree in the system prompt so the
  agent jumps directly to the right folder/file in 1 tool call.
- Reuses cached `ChatGoogleGenerativeAI` / `ChatOpenAI` clients across requests
  (avoiding cold TLS/client init overhead) and sets `thinking_level: MINIMAL` on
  Gemini 3+/4+ models (dropping warm response latency from ~15s to <1s!).
- Extracts clickable follow-up questions cleanly and preserves provider failover.
"""

from __future__ import annotations

import hashlib
import logging
import re
from threading import Lock
from typing import Any, Callable, Dict, List, Optional, Tuple

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from sqlalchemy.orm import Session

from app.agents.context import normalize_conversation_history
from app.agents.tools import ToolExecutionContext, build_agent_tools
from app.agents.user_context import format_user_context_prompt, suggest_default_follow_ups
from app.core.config import get_settings
from app.core.llm import LLMProvidersUnavailable, estimate_cost_usd, estimate_tokens
from app.db.models import LLMProviderConfig
from app.services.knowledge_tree import get_folder_map_prompt, resolve_direct_folder_context

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 3
FOLLOW_UP_SECTION_RE = re.compile(
    r"(?:\n|^)\s*(?:#{1,4}\s*)?(?:\*\*)?FOLLOW_UP_QUESTIONS(?:\*\*)?\s*:?\s*\n(.*)\Z",
    re.IGNORECASE | re.DOTALL,
)

_MODEL_CACHE_LOCK = Lock()
_MODEL_CACHE: Dict[Tuple[str, str, str, float, int], Any] = {}


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return ""


def parse_follow_up_questions(raw_text: str) -> Tuple[str, List[str]]:
    """Separate optional FOLLOW_UP_QUESTIONS block from the main markdown answer."""
    text = (raw_text or "").strip()
    match = FOLLOW_UP_SECTION_RE.search(text)
    if not match:
        return text, []

    main_answer = text[: match.start()].rstrip()
    block = match.group(1)
    questions: List[str] = []
    for line in block.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"').strip("'")
        if len(cleaned) >= 8:
            questions.append(cleaned)
        if len(questions) >= 3:
            break
    return main_answer or text, questions


def _build_agent_system_prompt(user_context: Dict[str, Any], optimized: bool) -> str:
    role = user_context.get("role", "student")
    profile_block = format_user_context_prompt(user_context)
    folder_map = get_folder_map_prompt(role)
    role_rule = (
        "RBAC: User is a STUDENT. Never reveal Faculty Portal workflows, instructor grading, exam answer keys, or other students' records."
        if role == "student"
        else f"RBAC: User is {role.upper()} with authorized academic & portal access."
    )
    concise_rule = (
        "Be fast, concise, and clear (short bullets/bold key facts)."
        if optimized
        else "Give a thorough, well-structured answer citing your folder sources."
    )
    return (
        "You are UIT AI, an agentic assistant exclusively for UIT University (uitu.edu.pk).\n\n"
        f"<user_profile>\n{profile_block}\n</user_profile>\n\n"
        f"<knowledge_folders>\n{folder_map}\n</knowledge_folders>\n\n"
        "How to work (autonomous, fast & accurate):\n"
        "1. Navigate <knowledge_folders> with `browse_knowledge(path)` for known folders/files or `search_knowledge(folder, query)` for local UIT folders.\n"
        "2. CRITICAL: If `search_knowledge` returns `exact_match_found: false` OR the returned results do NOT directly answer the user's exact person/topic (e.g. different faculty with a similar surname), DO NOT give up and do NOT repeat local search — IMMEDIATELY call `search_uit_web(query)` to look up live public UIT info (including official uitu.edu.pk profiles & LinkedIn)!\n"
        "3. Personal questions ('my HOD', 'my dean', 'my department', 'next semester courses') use <user_profile>. If profile fields are missing, tell the user to complete **My Profile** in the sidebar.\n"
        "4. For capability/help questions ('what can you help with'), answer directly without calling tools.\n"
        "5. Never fabricate facts. Only say information is unavailable if BOTH local folders AND `search_uit_web` found no relevant record.\n"
        f"6. {role_rule}\n"
        f"7. {concise_rule} Treat history only as context for follow-ups.\n"
        "8. End every helpful answer with 2-3 short next questions:\n"
        "FOLLOW_UP_QUESTIONS:\n"
        "- Question 1?\n"
        "- Question 2?\n"
    )


def _evict_cached_model(provider: str, model: str, api_key: str) -> None:
    key_hash = hashlib.sha256((api_key or "").strip().encode("utf-8")).hexdigest()[:16]
    with _MODEL_CACHE_LOCK:
        for k in [ck for ck in _MODEL_CACHE if ck[0] == provider and ck[1] == model and ck[2] == key_hash]:
            _MODEL_CACHE.pop(k, None)


def _create_chat_model(provider: str, model: str, api_key: str, temperature: float, max_output_tokens: int = 512) -> Any:
    api_key = (api_key or "").strip()
    if not api_key:
        raise RuntimeError(f"{provider} API key is empty.")

    key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    cache_key = (provider, model, key_hash, round(temperature, 2), max_output_tokens)
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI  # type: ignore

        ml = model.lower()
        is_gen3_plus = ml.startswith(("gemini-3", "gemini-4"))
        kwargs: Dict[str, Any] = {
            "model": model,
            "google_api_key": api_key,
            "max_output_tokens": max_output_tokens,
            "timeout": 25,
            "max_retries": 0,
        }
        # gemini-3.5-flash-lite uses fixed sampling defaults; omit temperature to avoid warnings
        if not ml.startswith("gemini-3.5"):
            kwargs["temperature"] = 1.0 if is_gen3_plus else temperature
        if is_gen3_plus:
            # MINIMAL thinking drops Flash-Lite latency from ~15s to <1-2s!
            kwargs["thinking_config"] = {"thinking_level": "MINIMAL"}
        instance = ChatGoogleGenerativeAI(**kwargs)
    elif provider in ("openai", "groq"):
        from langchain_openai import ChatOpenAI  # type: ignore

        kwargs = {
            "model": model,
            "api_key": api_key,
            "temperature": temperature,
            "max_tokens": max_output_tokens,
            "timeout": 35,
            "max_retries": 1,
        }
        if provider == "groq":
            kwargs["base_url"] = "https://api.groq.com/openai/v1"
        instance = ChatOpenAI(**kwargs)
    else:
        raise RuntimeError(f"Unsupported LLM provider for tool agent: {provider}.")

    with _MODEL_CACHE_LOCK:
        if len(_MODEL_CACHE) > 16:
            _MODEL_CACHE.clear()
        _MODEL_CACHE[cache_key] = instance
    return instance


def resolve_external_providers(db: Optional[Session]) -> Tuple[List[Dict[str, str]], bool]:
    """Return ordered list of external providers to try and whether admin DB config exists."""
    settings = get_settings()
    if db is not None:
        has_admin_config = db.query(LLMProviderConfig.id).first() is not None
        if has_admin_config:
            from app.services.provider_secrets import decrypt_provider_key

            enabled_rows = (
                db.query(LLMProviderConfig)
                .filter(LLMProviderConfig.enabled.is_(True))
                .order_by(LLMProviderConfig.priority, LLMProviderConfig.id)
                .all()
            )
            if not enabled_rows:
                raise LLMProvidersUnavailable("No configured AI provider is currently enabled.")
            return [
                {
                    "name": row.name,
                    "provider": row.provider,
                    "model": row.model,
                    "api_key": decrypt_provider_key(row.encrypted_api_key).strip(),
                }
                for row in enabled_rows
            ], True

    provider = settings.resolved_llm_provider
    if provider == "local":
        return [], False

    api_key = (
        settings.resolved_gemini_api_key
        if provider == "gemini"
        else settings.GROQ_API_KEY
        if provider == "groq"
        else settings.OPENAI_API_KEY
        if provider == "openai"
        else ""
    ).strip()
    if not api_key:
        raise RuntimeError(f"{provider} is selected but its API key is not configured.")

    model = (
        settings.GEMINI_MODEL
        if provider == "gemini"
        else settings.GROQ_MODEL
        if provider == "groq"
        else settings.OPENAI_MODEL
    )
    return [{"name": f"env:{provider}", "provider": provider, "model": model, "api_key": api_key}], False


def _preload_direct_folder_context(
    db: Session,
    *,
    query: str,
    ctx: ToolExecutionContext,
) -> str:
    """Resolve exact matching folder file(s) in <5ms so common queries complete in 1 LLM call."""
    preloaded = resolve_direct_folder_context(
        db,
        query=query,
        user_id=ctx.user_id,
        user_role=ctx.user_role,
        user_context=ctx.user_context,
    )
    if not preloaded:
        return ""

    blocks: List[str] = []
    for item in preloaded:
        path = item.get("path", "")
        ctx.emit("folder", f"Exploring folder: {path}")
        for t in item.get("tables_hit") or []:
            ctx.sql_tables_hit.add(t)
        for code in item.get("matched_course_codes") or []:
            ctx.matched_course_codes.add(code)
        cites = item.get("citations") or []
        ctx.citations.extend(cites)
        rec_count = int(item.get("records_count", 1))
        ctx.sql_records_count += rec_count
        agent_tag = "scheduling" if "timetable" in path.lower() else "knowledge"
        ctx.record_tool(agent_tag, "browse_knowledge", {"path": path, "fast_route": True}, rec_count)

        if item.get("content"):
            blocks.append(f"[{path}]\n{item['content'][:1800]}")
        else:
            slim = {k: v for k, v in item.items() if k not in ("citations", "tables_hit", "records_count", "matched_course_codes")}
            import json
            blocks.append(f"[{path}]\n{json.dumps(slim, ensure_ascii=False)[:1800]}")

    return "\n\n".join(blocks)


def _run_react_loop(
    *,
    chat_model: Any,
    provider: str,
    model_name: str,
    query: str,
    history: List[Dict[str, str]],
    ctx: ToolExecutionContext,
    preloaded_context: str = "",
) -> Dict[str, Any]:
    tools = build_agent_tools(ctx)
    tool_map = {t.name: t for t in tools}
    bound_model = chat_model.bind_tools(tools)

    system_prompt = _build_agent_system_prompt(ctx.user_context, ctx.optimized)
    messages: List[BaseMessage] = [SystemMessage(content=system_prompt)]
    for item in normalize_conversation_history(history):
        if item["role"] == "assistant":
            messages.append(AIMessage(content=item["content"]))
        else:
            messages.append(HumanMessage(content=item["content"]))
    if preloaded_context:
        messages.append(
            HumanMessage(
                content=(
                    f"{query}\n\n"
                    f"<preloaded_folder_context>\n{preloaded_context}\n</preloaded_folder_context>\n"
                    "Answer directly from <preloaded_folder_context> if sufficient (do NOT re-read the same file). "
                    "Only call a tool if you need another folder."
                )
            )
        )
    else:
        messages.append(HumanMessage(content=query))

    total_prompt_tokens = 0
    total_completion_tokens = 0
    final_raw_text = ""

    for round_idx in range(MAX_TOOL_ROUNDS + 1):
        # When preloaded context is already provided on round 0 and no extra tools are needed,
        # Gemini still has tools bound if it wants another folder, or answers immediately in 1 call!
        ctx.emit(
            "llm",
            f"Synthesizing grounded answer ({model_name})..." if round_idx > 0 or preloaded_context else f"Planning folder lookup ({model_name})...",
        )
        active_model = bound_model if round_idx < MAX_TOOL_ROUNDS else chat_model
        ai_msg = active_model.invoke(messages)

        usage = getattr(ai_msg, "usage_metadata", None) or {}
        if usage:
            total_prompt_tokens += int(usage.get("input_tokens") or 0)
            total_completion_tokens += int(usage.get("output_tokens") or 0)

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls or round_idx >= MAX_TOOL_ROUNDS:
            final_raw_text = _extract_text(getattr(ai_msg, "content", "")).strip()
            break

        messages.append(ai_msg)
        for tc in tool_calls[:4]:
            t_name = tc.get("name", "")
            t_args = tc.get("args") or {}
            t_id = tc.get("id") or f"call_{round_idx}_{t_name}"
            tool_fn = tool_map.get(t_name)
            if tool_fn is None:
                tool_output = f'{{"error": "Unknown tool {t_name}"}}'
            else:
                try:
                    tool_output = str(tool_fn.invoke(t_args))
                except Exception as exc:
                    logger.warning("Tool %s raised %s: %s", t_name, type(exc).__name__, exc)
                    tool_output = f'{{"error": "Tool execution failed: {type(exc).__name__}"}}'
            messages.append(ToolMessage(content=tool_output, tool_call_id=t_id, name=t_name))

    if not final_raw_text:
        raise RuntimeError(f"{provider} tool agent returned an empty completion.")

    answer_text, follow_ups = parse_follow_up_questions(final_raw_text)
    if not follow_ups:
        follow_ups = suggest_default_follow_ups(
            ctx.user_context,
            sorted(ctx.agents_invoked) or ["knowledge"],
            query,
        )

    if total_prompt_tokens == 0:
        total_prompt_tokens = estimate_tokens(system_prompt + "\n" + query)
    if total_completion_tokens == 0:
        total_completion_tokens = estimate_tokens(answer_text)

    return {
        "output": answer_text,
        "follow_up_questions": follow_ups,
        "provider": provider,
        "model": model_name,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "estimated_cost_usd": estimate_cost_usd(total_prompt_tokens, total_completion_tokens, model_name),
        "agents_used": sorted(ctx.agents_invoked) or ["knowledge"],
        "tool_calls": ctx.tool_calls,
        "citations": ctx.citations,
        "rag_hits": ctx.rag_hits,
        "rag_chunks": len(ctx.rag_hits),
        "sql_evidence": {
            "tables_hit": sorted(ctx.sql_tables_hit),
            "records_count": ctx.sql_records_count,
            "structured_records_count": ctx.sql_records_count,
            "matched_course_codes": sorted(ctx.matched_course_codes),
            "scraped_sql_hits": 1 if "scraped_pages" in ctx.sql_tables_hit else 0,
            "records_preview": [],
        },
        "rbac_blocked": ctx.rbac_blocked,
    }


def run_tool_calling_agent(
    db: Session,
    *,
    query: str,
    user_id: int,
    user_role: str,
    user_context: Dict[str, Any],
    history: List[Dict[str, str]],
    optimized: bool = True,
    contextual_query: str = "",
    status_callback: Optional[Callable[[str, str], None]] = None,
) -> Optional[Dict[str, Any]]:
    """Run the native tool-calling agent across explicitly configured providers (no hidden multi-Gemini retries)."""
    providers, has_admin_config = resolve_external_providers(db)
    if not providers:
        return None

    failures: List[str] = []
    routing_text = contextual_query or query

    for item in providers:
        ctx = ToolExecutionContext(
            db=db,
            user_id=user_id,
            user_role=user_role,
            user_context=user_context,
            optimized=optimized,
            status_callback=status_callback,
        )
        preloaded = _preload_direct_folder_context(db, query=routing_text, ctx=ctx)
        for attempt in range(2):
            try:
                chat_model = _create_chat_model(
                    item["provider"],
                    item["model"],
                    item["api_key"],
                    temperature=0.2,
                    max_output_tokens=512 if optimized else 1024,
                )
                return _run_react_loop(
                    chat_model=chat_model,
                    provider=item["provider"],
                    model_name=item["model"],
                    query=query,
                    history=history,
                    ctx=ctx,
                    preloaded_context=preloaded,
                )
            except Exception as exc:
                exc_name = type(exc).__name__
                # Stale keep-alive socket on cached client -> evict and retry once immediately
                if attempt == 0 and exc_name in ("RemoteProtocolError", "ConnectError", "WriteError", "ReadError"):
                    ctx.emit("retry", f"Reconnecting to {item['model']}...")
                    logger.warning("Transient transport error (%s) on %s; evicting cached client and retrying once.", exc_name, item["name"])
                    _evict_cached_model(item["provider"], item["model"], item["api_key"])
                    continue
                logger.warning(
                    "Tool agent provider %s (%s) failed: %s: %s",
                    item["name"],
                    item["provider"],
                    exc_name,
                    exc,
                )
                failures.append(f"{item['name']} ({item['model']}): {exc_name}")
                break

    if has_admin_config:
        raise LLMProvidersUnavailable("AI provider error: " + "; ".join(failures))
    raise RuntimeError("AI provider error: " + "; ".join(failures))
