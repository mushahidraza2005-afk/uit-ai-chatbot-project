"""Multi-Agent Chat & Conversation History REST API."""

from __future__ import annotations

import json
import queue
import threading
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agents.orchestrator import run_orchestrator
from app.core.llm import LLMProvidersUnavailable
from app.core.security import get_current_user
from app.db.models import Conversation, Message, User
from app.db.session import SessionLocal, get_db

router = APIRouter(prefix="/api/chat", tags=["Chat & Conversations"])


class ChatSendRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: Optional[int] = None
    optimization_mode: str = "optimized"  # optimized | baseline


class FeedbackRequest(BaseModel):
    feedback: int  # 1 (thumbs up) | -1 (thumbs down)


def _serialize_message(m: Message) -> dict:
    return {
        "id": m.id,
        "conversation_id": m.conversation_id,
        "role": m.role,
        "content": m.content,
        "agents_used": m.agents_used_json or [],
        "agent_trace": m.agent_trace_json or {},
        "citations": m.citations_json or [],
        "optimization_mode": m.optimization_mode,
        "latency_ms": m.latency_ms,
        "prompt_tokens": m.prompt_tokens,
        "completion_tokens": m.completion_tokens,
        "estimated_cost_usd": m.estimated_cost_usd,
        "cache_hit": m.cache_hit,
        "feedback": m.feedback,
        "created_at": m.created_at.isoformat() if m.created_at else "",
    }


@router.get("/conversations")
def list_conversations(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = (
        db.query(Conversation)
        .filter(Conversation.user_id == current_user.id)
        .order_by(Conversation.updated_at.desc())
        .all()
    )
    return [
        {
            "id": c.id,
            "title": c.title,
            "message_count": len(c.messages),
            "updated_at": c.updated_at.isoformat() if c.updated_at else "",
        }
        for c in rows
    ]


@router.get("/conversations/{conversation_id}")
def get_conversation(
    conversation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv = (
        db.query(Conversation)
        .filter(Conversation.id == conversation_id, Conversation.user_id == current_user.id)
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {
        "id": conv.id,
        "title": conv.title,
        "messages": [_serialize_message(m) for m in conv.messages],
    }


@router.delete("/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv = (
        db.query(Conversation)
        .filter(Conversation.id == conversation_id, Conversation.user_id == current_user.id)
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    db.delete(conv)
    db.commit()
    return {"deleted": True, "id": conversation_id}


@router.post("/send")
def send_message(
    payload: ChatSendRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    mode = "baseline" if payload.optimization_mode == "baseline" else "optimized"
    conv: Optional[Conversation] = None
    if payload.conversation_id:
        conv = (
            db.query(Conversation)
            .filter(Conversation.id == payload.conversation_id, Conversation.user_id == current_user.id)
            .first()
        )
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
    else:
        title = payload.message.strip()[:56] + ("..." if len(payload.message.strip()) > 56 else "")
        conv = Conversation(user_id=current_user.id, title=title)
        db.add(conv)
        db.flush()

    # Build recent context history
    recent: List[dict] = [
        {"role": m.role, "content": m.content[:400]}
        for m in (conv.messages[-6:] if conv.messages else [])
    ]

    user_msg = Message(
        conversation_id=conv.id,
        role="user",
        content=payload.message.strip(),
        optimization_mode=mode,
    )
    db.add(user_msg)
    db.commit()

    try:
        result = run_orchestrator(
            db=db,
            user=current_user,
            query=payload.message.strip(),
            history=recent,
            optimization_mode=mode,
            record_telemetry=True,
            allow_cache=(mode == "optimized" and not recent),
        )
    except LLMProvidersUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    ai_msg = Message(
        conversation_id=conv.id,
        role="assistant",
        content=result["response"],
        agents_used_json=result["agents_used"],
        agent_trace_json=result["agent_trace"],
        citations_json=result["citations"],
        optimization_mode=mode,
        latency_ms=result["latency_ms"],
        prompt_tokens=result["prompt_tokens"],
        completion_tokens=result["completion_tokens"],
        estimated_cost_usd=result["estimated_cost_usd"],
        cache_hit=result["cache_hit"],
    )
    conv.updated_at = datetime.now(timezone.utc)
    db.add(ai_msg)
    db.commit()
    db.refresh(ai_msg)

    return {
        "conversation_id": conv.id,
        "conversation_title": conv.title,
        "user_message": _serialize_message(user_msg),
        "assistant_message": _serialize_message(ai_msg),
    }


@router.post("/stream")
def stream_message(
    payload: ChatSendRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Stream live agent status events (folder navigation, web search, synthesis) via SSE."""
    mode = "baseline" if payload.optimization_mode == "baseline" else "optimized"
    conv: Optional[Conversation] = None
    if payload.conversation_id:
        conv = (
            db.query(Conversation)
            .filter(Conversation.id == payload.conversation_id, Conversation.user_id == current_user.id)
            .first()
        )
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
    else:
        title = payload.message.strip()[:56] + ("..." if len(payload.message.strip()) > 56 else "")
        conv = Conversation(user_id=current_user.id, title=title)
        db.add(conv)
        db.flush()

    recent: List[dict] = [
        {"role": m.role, "content": m.content[:400]}
        for m in (conv.messages[-6:] if conv.messages else [])
    ]

    user_msg = Message(
        conversation_id=conv.id,
        role="user",
        content=payload.message.strip(),
        optimization_mode=mode,
    )
    db.add(user_msg)
    db.commit()
    db.refresh(user_msg)

    conv_id = conv.id
    conv_title = conv.title
    user_id = current_user.id
    serialized_user_msg = _serialize_message(user_msg)
    query_text = payload.message.strip()

    ev_queue: "queue.Queue[Optional[dict]]" = queue.Queue()
    recorded_steps: List[dict] = []

    def emit_status(stage: str, detail: str) -> None:
        step = {"stage": stage, "detail": detail}
        recorded_steps.append(step)
        ev_queue.put({"type": "status", **step})

    def worker() -> None:
        worker_db = SessionLocal()
        try:
            worker_user = worker_db.get(User, user_id)
            if not worker_user:
                ev_queue.put({"type": "error", "detail": "Authenticated user not found."})
                return
            result = run_orchestrator(
                db=worker_db,
                user=worker_user,
                query=query_text,
                history=recent,
                optimization_mode=mode,
                record_telemetry=True,
                allow_cache=(mode == "optimized" and not recent),
                status_callback=emit_status,
            )
            trace = dict(result["agent_trace"] or {})
            trace["activity_steps"] = recorded_steps

            ai_msg = Message(
                conversation_id=conv_id,
                role="assistant",
                content=result["response"],
                agents_used_json=result["agents_used"],
                agent_trace_json=trace,
                citations_json=result["citations"],
                optimization_mode=mode,
                latency_ms=result["latency_ms"],
                prompt_tokens=result["prompt_tokens"],
                completion_tokens=result["completion_tokens"],
                estimated_cost_usd=result["estimated_cost_usd"],
                cache_hit=result["cache_hit"],
            )
            conv_row = worker_db.get(Conversation, conv_id)
            if conv_row:
                conv_row.updated_at = datetime.now(timezone.utc)
            worker_db.add(ai_msg)
            worker_db.commit()
            worker_db.refresh(ai_msg)

            ev_queue.put({
                "type": "done",
                "conversation_id": conv_id,
                "conversation_title": conv_title,
                "user_message": serialized_user_msg,
                "assistant_message": _serialize_message(ai_msg),
            })
        except (LLMProvidersUnavailable, RuntimeError) as exc:
            ev_queue.put({"type": "error", "detail": str(exc), "activity_steps": recorded_steps})
        except Exception as exc:
            ev_queue.put({"type": "error", "detail": f"Unexpected agent error: {type(exc).__name__}", "activity_steps": recorded_steps})
        finally:
            worker_db.close()
            ev_queue.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def event_stream():
        while True:
            item = ev_queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/messages/{message_id}/feedback")
def submit_feedback(
    message_id: int,
    payload: FeedbackRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    msg = db.get(Message, message_id)
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found.")
    conv = db.get(Conversation, msg.conversation_id)
    if not conv or conv.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized to rate this message.")
    msg.feedback = 1 if payload.feedback >= 0 else -1
    db.commit()
    return {"message_id": msg.id, "feedback": msg.feedback}
