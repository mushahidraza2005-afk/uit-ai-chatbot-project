"""Dashboard overview summary endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.llm import llm_service
from app.core.security import get_current_user
from app.db.models import AgentTelemetry, Conversation, Course, Document, Exam, User
from app.db.session import get_db
from app.services.optimization_service import get_telemetry_summary
from app.services.scheduling_service import detect_conflicts, get_all_timetables, get_faculty_timetable, get_student_timetable
from app.services.study_service import get_performance_summary
from app.services.vector_store import vector_store

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("/summary")
def dashboard_summary(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if current_user.role == "student":
        schedule = get_student_timetable(db, current_user.id)
    elif current_user.role == "faculty":
        schedule = get_faculty_timetable(db, current_user.id)
    else:
        schedule = get_all_timetables(db)

    conflicts = detect_conflicts(db, schedule if schedule else get_all_timetables(db))
    study = get_performance_summary(db, current_user.id)
    pending_exams = db.query(Exam).filter(Exam.status == "pending_review").count()
    total_docs = db.query(Document).count()
    total_courses = db.query(Course).count()
    conv_count = db.query(Conversation).filter(Conversation.user_id == current_user.id).count()
    telemetry = get_telemetry_summary(db)

    recent_activity = (
        db.query(AgentTelemetry)
        .order_by(AgentTelemetry.created_at.desc())
        .limit(6)
        .all()
    )

    return {
        "user": {
            "full_name": current_user.full_name,
            "role": current_user.role,
        },
        "kpis": {
            "weekly_classes": len(schedule),
            "conflicts_detected": len(conflicts),
            "average_mastery": study["average_mastery"],
            "weak_topics_count": len(study["weak_topics"]),
            "indexed_documents": total_docs,
            "indexed_chunks": vector_store.count(),
            "pending_exam_approvals": pending_exams if current_user.role in ("faculty", "admin") else 0,
            "total_courses": total_courses,
            "conversations": conv_count,
            "cache_hit_rate": telemetry["optimized"]["cache_hit_rate"],
            "total_ai_requests": telemetry["total_requests"],
        },
        "system": {
            "llm_provider": llm_service.provider,
            "llm_model": llm_service.model_name,
            "vector_backend": vector_store.backend,
            "external_llm_active": llm_service.is_external_llm_configured(),
        },
        "upcoming_classes": schedule[:5],
        "weak_topics": study["weak_topics"][:4],
        "conflicts_preview": conflicts[:3],
        "agent_distribution": telemetry["agent_distribution"],
        "recent_activity": [
            {
                "query": r.query_preview,
                "agents": r.agents_invoked_json or [],
                "mode": r.optimization_mode,
                "latency_ms": r.latency_ms,
                "cache_hit": r.cache_hit,
                "created_at": r.created_at.isoformat() if r.created_at else "",
            }
            for r in recent_activity
        ],
    }
