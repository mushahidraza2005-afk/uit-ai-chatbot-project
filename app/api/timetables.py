"""Timetable, classroom, conflict detection & schedule optimization APIs."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.models import User
from app.db.session import get_db
from app.services.scheduling_service import (
    detect_conflicts,
    find_available_rooms,
    get_all_timetables,
    get_faculty_timetable,
    get_student_timetable,
    list_classrooms,
    suggest_optimized_schedule,
)

router = APIRouter(prefix="/api/timetables", tags=["Scheduling & Timetables"])


@router.get("/my")
def my_timetable(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if current_user.role == "student":
        items = get_student_timetable(db, current_user.id)
    elif current_user.role == "faculty":
        items = get_faculty_timetable(db, current_user.id)
    else:
        items = get_all_timetables(db)
    return {"role": current_user.role, "count": len(items), "sessions": items}


@router.get("/all")
def all_timetables(
    day: Optional[str] = Query(default=None),
    course_code: Optional[str] = Query(default=None),
    section: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    items = get_all_timetables(db, day=day, course_code=course_code, section=section)
    return {"count": len(items), "sessions": items}


@router.get("/conflicts")
def get_conflicts(
    scope: str = Query(default="all"),  # all | my
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if scope == "my":
        items = (
            get_student_timetable(db, current_user.id)
            if current_user.role == "student"
            else get_faculty_timetable(db, current_user.id)
            if current_user.role == "faculty"
            else get_all_timetables(db)
        )
        conflicts = detect_conflicts(db, items)
    else:
        conflicts = detect_conflicts(db)
    return {"count": len(conflicts), "conflicts": conflicts}


@router.get("/classrooms")
def classrooms(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rooms = list_classrooms(db)
    return {"count": len(rooms), "classrooms": rooms}


@router.get("/rooms/available")
def available_rooms(
    day: str = Query(default="Wednesday"),
    start_time: str = Query(default="11:30"),
    end_time: str = Query(default="13:00"),
    room_type: Optional[str] = Query(default=None),
    min_capacity: int = Query(default=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    free = find_available_rooms(db, day=day, start_time=start_time, end_time=end_time, room_type=room_type, min_capacity=min_capacity)
    return {"day": day, "start_time": start_time, "end_time": end_time, "count": len(free), "rooms": free}


@router.get("/optimize")
def optimize_schedule(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    suggestions = suggest_optimized_schedule(db, user_role=current_user.role, user_id=current_user.id)
    return {"count": len(suggestions), "suggestions": suggestions}
