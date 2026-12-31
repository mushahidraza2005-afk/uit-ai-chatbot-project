"""Study Coach APIs: performance analytics, quizzes, grading, explanations & study plans."""

from __future__ import annotations

from typing import Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.models import User
from app.db.session import get_db
from app.services.study_service import (
    build_study_plan,
    explain_topic,
    generate_practice_quiz,
    get_performance_summary,
    list_study_plans,
    submit_quiz_attempt,
)

router = APIRouter(prefix="/api/study", tags=["Study Coach"])


class QuizGenerateRequest(BaseModel):
    course_id: int
    num_questions: int = Field(default=3, ge=1, le=6)


class QuizSubmitRequest(BaseModel):
    quiz_id: int
    answers: Dict[str, str]


class ExplainRequest(BaseModel):
    topic: str = Field(min_length=2, max_length=200)
    course_code: Optional[str] = None


class StudyPlanRequest(BaseModel):
    days: int = Field(default=5, ge=3, le=14)
    daily_hours: float = Field(default=2.5, ge=0.5, le=8.0)
    goal: str = ""


@router.get("/performance")
def performance(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return get_performance_summary(db, current_user.id)


@router.post("/quiz/generate")
def quiz_generate(
    payload: QuizGenerateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        return generate_practice_quiz(db, current_user.id, payload.course_id, payload.num_questions)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/quiz/submit")
def quiz_submit(
    payload: QuizSubmitRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        return submit_quiz_attempt(db, current_user.id, payload.quiz_id, payload.answers)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/explain")
def explain(
    payload: ExplainRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return explain_topic(db, topic=payload.topic, course_code=payload.course_code)


@router.post("/plans")
def create_plan(
    payload: StudyPlanRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return build_study_plan(db, user_id=current_user.id, days=payload.days, daily_hours=payload.daily_hours, goal=payload.goal)


@router.get("/plans")
def get_plans(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return list_study_plans(db, current_user.id)
