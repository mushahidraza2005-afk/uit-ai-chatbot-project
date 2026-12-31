"""Exam Generation & Human-in-the-Loop (HITL) Approval REST APIs."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.security import get_current_user, require_roles
from app.db.models import ApprovalLog, Exam, User
from app.db.session import get_db
from app.services.exam_service import generate_exam_draft, serialize_exam, transition_exam_approval

router = APIRouter(prefix="/api/exams", tags=["Exams & HITL Approval"])


class ExamGenerateRequest(BaseModel):
    course_id: int
    exam_type: str = "Midterm"  # Quiz | Midterm | Final
    difficulty: str = "Balanced"
    mcq_count: int = Field(default=5, ge=1, le=15)
    short_count: int = Field(default=3, ge=0, le=8)
    long_count: int = Field(default=1, ge=0, le=4)
    duration_minutes: int = Field(default=90, ge=15, le=240)
    custom_topic: str = ""


class ExamUpdateRequest(BaseModel):
    title: Optional[str] = None
    review_notes: Optional[str] = None
    questions: Optional[Dict[str, Any]] = None


class ExamApprovalRequest(BaseModel):
    action: str  # approve | finalize | reject | request_changes
    notes: str = ""


@router.get("")
def list_exams(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = db.query(Exam).order_by(Exam.created_at.desc())
    # Security: Students can ONLY see finalized exams and NEVER answer keys/rubrics!
    if current_user.role == "student":
        q = q.filter(Exam.status == "finalized")
        include_solutions = False
    else:
        include_solutions = True
    rows = q.all()
    return [serialize_exam(e, db, include_solutions=include_solutions) for e in rows]


@router.get("/{exam_id}")
def get_exam(exam_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    exam = db.get(Exam, exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found.")
    if current_user.role == "student" and exam.status != "finalized":
        raise HTTPException(status_code=403, detail="Draft and unapproved exams are restricted to faculty.")
    return serialize_exam(exam, db, include_solutions=(current_user.role in ("faculty", "admin")))


@router.post("/generate")
def generate_exam(
    payload: ExamGenerateRequest,
    current_user: User = Depends(require_roles("faculty", "admin")),
    db: Session = Depends(get_db),
):
    try:
        exam = generate_exam_draft(
            db,
            course_id=payload.course_id,
            creator_id=current_user.id,
            exam_type=payload.exam_type,
            difficulty=payload.difficulty,
            mcq_count=payload.mcq_count,
            short_count=payload.short_count,
            long_count=payload.long_count,
            duration_minutes=payload.duration_minutes,
            custom_topic=payload.custom_topic,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return serialize_exam(exam, db, include_solutions=True)


@router.patch("/{exam_id}")
def update_exam(
    exam_id: int,
    payload: ExamUpdateRequest,
    current_user: User = Depends(require_roles("faculty", "admin")),
    db: Session = Depends(get_db),
):
    exam = db.get(Exam, exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found.")
    if payload.title:
        exam.title = payload.title.strip()
    if payload.review_notes is not None:
        exam.review_notes = payload.review_notes
    if payload.questions is not None:
        exam.questions_json = payload.questions
    db.add(ApprovalLog(
        entity_type="exam",
        entity_id=exam.id,
        action="edited",
        actor_id=current_user.id,
        notes="Faculty edited exam draft details.",
    ))
    db.commit()
    db.refresh(exam)
    return serialize_exam(exam, db, include_solutions=True)


@router.post("/{exam_id}/approval")
def review_exam(
    exam_id: int,
    payload: ExamApprovalRequest,
    current_user: User = Depends(require_roles("faculty", "admin")),
    db: Session = Depends(get_db),
):
    exam = db.get(Exam, exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found.")
    try:
        updated = transition_exam_approval(
            db,
            exam=exam,
            actor=current_user,
            action=payload.action.lower().strip(),
            notes=payload.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return serialize_exam(updated, db, include_solutions=True)
