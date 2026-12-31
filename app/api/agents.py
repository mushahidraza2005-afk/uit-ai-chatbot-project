"""Agent status, metadata, and isolated direct-agent invocation APIs."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.agents.exam_agent import run_exam_agent
from app.agents.knowledge_agent import run_knowledge_agent
from app.agents.scheduling_agent import run_scheduling_agent
from app.agents.study_agent import run_study_agent
from app.core.llm import llm_service
from app.core.security import get_current_user
from app.db.models import User
from app.db.session import get_db
from app.services.vector_store import vector_store

router = APIRouter(prefix="/api/agents", tags=["Agents"])


class DirectAgentRequest(BaseModel):
    query: str
    optimization_mode: str = "optimized"


@router.get("/status")
def agent_status(current_user: User = Depends(get_current_user)):
    return {
        "orchestrator": {"status": "online", "llm_provider": llm_service.provider, "model": llm_service.model_name},
        "vector_store": {"backend": vector_store.backend, "indexed_chunks": vector_store.count()},
        "agents": [
            {"id": "scheduling", "name": "UIT Scheduling Agent", "status": "ready", "access": "all", "description": "Timetables, conflicts, classroom lookup, schedule optimization"},
            {"id": "knowledge", "name": "UIT Knowledge Agent", "status": "ready", "access": "all", "description": "RAG search across brochures, handbooks, policies, and courses"},
            {"id": "exam_generation", "name": "AI Exam Generation Agent", "status": "ready" if current_user.role in ("faculty", "admin") else "restricted", "access": "faculty/admin", "description": "CLO/PLO-aligned exam papers, answer keys, rubrics & HITL approval"},
            {"id": "study_coach", "name": "AI Study Coach Agent", "status": "ready", "access": "all", "description": "Topic explanations, practice quizzes, weak areas & study plans"},
        ],
    }


@router.post("/invoke/{agent_id}")
def invoke_single_agent(
    agent_id: str,
    payload: DirectAgentRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    is_opt = payload.optimization_mode != "baseline"
    if agent_id == "scheduling":
        return run_scheduling_agent(db, payload.query, current_user.id, current_user.role, optimized=is_opt)
    if agent_id == "knowledge":
        return run_knowledge_agent(db, payload.query, current_user.role, optimized=is_opt)
    if agent_id == "exam_generation":
        return run_exam_agent(db, payload.query, current_user.id, current_user.role, optimized=is_opt)
    if agent_id == "study_coach":
        return run_study_agent(db, payload.query, current_user.id, current_user.role, optimized=is_opt)
    raise HTTPException(status_code=404, detail=f"Unknown agent '{agent_id}'.")
