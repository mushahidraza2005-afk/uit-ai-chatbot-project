"""Scheduling service: timetable retrieval, conflict detection, room finder, and optimization."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.db.models import Classroom, Course, Enrollment, Faculty, Student, Timetable, User

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
STANDARD_SLOTS = [
    ("09:00", "10:30"),
    ("10:30", "12:00"),
    ("12:00", "13:30"),
    ("14:00", "15:30"),
    ("15:30", "17:00"),
]


def _to_minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _overlaps(start1: str, end1: str, start2: str, end2: str) -> bool:
    return _to_minutes(start1) < _to_minutes(end2) and _to_minutes(start2) < _to_minutes(end1)


def serialize_timetable_row(row: Timetable, db: Session) -> Dict[str, Any]:
    course = row.course or db.get(Course, row.course_id)
    classroom = row.classroom or db.get(Classroom, row.classroom_id)
    fac = row.faculty or db.get(Faculty, row.faculty_id)
    fac_user = db.get(User, fac.user_id) if fac else None
    return {
        "id": row.id,
        "course_id": row.course_id,
        "course_code": course.code if course else "",
        "course_title": course.title if course else "",
        "faculty_id": row.faculty_id,
        "faculty_name": fac_user.full_name if fac_user else "TBA",
        "classroom_id": row.classroom_id,
        "room_code": classroom.room_code if classroom else "",
        "building": classroom.building if classroom else "",
        "section": row.section,
        "semester": row.semester,
        "day_of_week": row.day_of_week,
        "start_time": row.start_time,
        "end_time": row.end_time,
        "session_type": row.session_type,
    }


def get_student_timetable(db: Session, user_id: int) -> List[Dict[str, Any]]:
    student = db.query(Student).filter(Student.user_id == user_id).first()
    if not student:
        return []
    enrollments = (
        db.query(Enrollment)
        .filter(Enrollment.student_id == student.id, Enrollment.status == "active")
        .all()
    )
    if not enrollments:
        return []
    course_ids = [e.course_id for e in enrollments]
    rows = (
        db.query(Timetable)
        .filter(
            Timetable.course_id.in_(course_ids),
            Timetable.section == student.section,
        )
        .all()
    )
    items = [serialize_timetable_row(r, db) for r in rows]
    items.sort(key=lambda x: (DAY_ORDER.index(x["day_of_week"]) if x["day_of_week"] in DAY_ORDER else 99, x["start_time"]))
    return items


def get_faculty_timetable(db: Session, user_id: int) -> List[Dict[str, Any]]:
    fac = db.query(Faculty).filter(Faculty.user_id == user_id).first()
    if not fac:
        return []
    rows = db.query(Timetable).filter(Timetable.faculty_id == fac.id).all()
    items = [serialize_timetable_row(r, db) for r in rows]
    items.sort(key=lambda x: (DAY_ORDER.index(x["day_of_week"]) if x["day_of_week"] in DAY_ORDER else 99, x["start_time"]))
    return items


def get_all_timetables(
    db: Session,
    day: Optional[str] = None,
    course_code: Optional[str] = None,
    section: Optional[str] = None,
) -> List[Dict[str, Any]]:
    q = db.query(Timetable)
    if day:
        q = q.filter(Timetable.day_of_week.ilike(day))
    if section:
        q = q.filter(Timetable.section.ilike(section))
    rows = q.all()
    items = [serialize_timetable_row(r, db) for r in rows]
    if course_code:
        cc = course_code.lower()
        items = [i for i in items if cc in i["course_code"].lower() or cc in i["course_title"].lower()]
    items.sort(key=lambda x: (DAY_ORDER.index(x["day_of_week"]) if x["day_of_week"] in DAY_ORDER else 99, x["start_time"]))
    return items


def detect_conflicts(db: Session, scope_items: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Detect classroom double-bookings, faculty overlaps, and section/student overlaps."""
    items = scope_items if scope_items is not None else get_all_timetables(db)
    conflicts: List[Dict[str, Any]] = []
    by_day: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_day[item["day_of_week"]].append(item)

    for day, slots in by_day.items():
        n = len(slots)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = slots[i], slots[j]
                if not _overlaps(a["start_time"], a["end_time"], b["start_time"], b["end_time"]):
                    continue
                if a["room_code"] == b["room_code"]:
                    conflicts.append({
                        "type": "room_double_booking",
                        "severity": "high",
                        "day": day,
                        "description": f"Room {a['room_code']} is double-booked on {day} for {a['course_code']} ({a['start_time']}-{a['end_time']}) and {b['course_code']} ({b['start_time']}-{b['end_time']}).",
                        "sessions": [a, b],
                    })
                elif a["faculty_id"] == b["faculty_id"]:
                    conflicts.append({
                        "type": "faculty_overlap",
                        "severity": "high",
                        "day": day,
                        "description": f"{a['faculty_name']} has overlapping classes on {day}: {a['course_code']} ({a['start_time']}-{a['end_time']}) and {b['course_code']} ({b['start_time']}-{b['end_time']}).",
                        "sessions": [a, b],
                    })
                elif a["section"] == b["section"]:
                    conflicts.append({
                        "type": "student_section_overlap",
                        "severity": "medium",
                        "day": day,
                        "description": f"Section {a['section']} has overlapping courses on {day}: {a['course_code']} ({a['start_time']}-{a['end_time']}, {a['room_code']}) and {b['course_code']} ({b['start_time']}-{b['end_time']}, {b['room_code']}).",
                        "sessions": [a, b],
                    })
    return conflicts


def find_available_rooms(
    db: Session,
    day: str,
    start_time: str,
    end_time: str,
    room_type: Optional[str] = None,
    min_capacity: int = 0,
) -> List[Dict[str, Any]]:
    rooms = db.query(Classroom).filter(Classroom.is_available.is_(True)).all()
    booked_rows = db.query(Timetable).filter(Timetable.day_of_week.ilike(day)).all()
    busy_room_ids = {
        r.classroom_id for r in booked_rows if _overlaps(start_time, end_time, r.start_time, r.end_time)
    }
    free: List[Dict[str, Any]] = []
    for rm in rooms:
        if rm.id in busy_room_ids:
            continue
        if room_type and rm.room_type.lower() != room_type.lower():
            continue
        if rm.capacity < min_capacity:
            continue
        free.append({
            "id": rm.id,
            "room_code": rm.room_code,
            "building": rm.building,
            "floor": rm.floor,
            "capacity": rm.capacity,
            "room_type": rm.room_type,
            "facilities": rm.facilities_json or [],
        })
    return free


def suggest_optimized_schedule(db: Session, user_role: str = "student", user_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """Propose conflict-free time/room reallocations for detected overlaps."""
    all_items = get_all_timetables(db)
    scope = (
        get_student_timetable(db, user_id)
        if user_role == "student" and user_id
        else get_faculty_timetable(db, user_id)
        if user_role == "faculty" and user_id
        else all_items
    )
    conflicts = detect_conflicts(db, scope if scope else all_items)
    if not conflicts:
        # Also run campus-wide scan so demo always surfaces real insights
        conflicts = detect_conflicts(db, all_items)

    suggestions: List[Dict[str, Any]] = []
    for idx, c in enumerate(conflicts, start=1):
        target = c["sessions"][1]
        preferred_type = "lab" if target["session_type"].lower() == "lab" else "lecture"
        placed = False

        # Try keeping same day first with free room
        for slot_start, slot_end in STANDARD_SLOTS:
            clash = any(
                s["day_of_week"] == target["day_of_week"]
                and s["id"] != target["id"]
                and _overlaps(slot_start, slot_end, s["start_time"], s["end_time"])
                and (s["section"] == target["section"] or s["faculty_id"] == target["faculty_id"])
                for s in all_items
            )
            if clash:
                continue
            free_rooms = find_available_rooms(db, target["day_of_week"], slot_start, slot_end, room_type=preferred_type)
            if free_rooms:
                chosen = free_rooms[0]
                suggestions.append({
                    "suggestion_id": f"OPT-{idx}",
                    "conflict_type": c["type"],
                    "move_course": f"{target['course_code']} ({target['course_title']})",
                    "section": target["section"],
                    "from": f"{target['day_of_week']} {target['start_time']}-{target['end_time']} in {target['room_code']}",
                    "to": f"{target['day_of_week']} {slot_start}-{slot_end} in {chosen['room_code']} ({chosen['building']})",
                    "reason": f"Eliminates {c['type'].replace('_', ' ')} while keeping the session on {target['day_of_week']} with capacity {chosen['capacity']}.",
                })
                placed = True
                break

        if not placed:
            for alt_day in DAY_ORDER[:5]:
                if alt_day == target["day_of_week"]:
                    continue
                for slot_start, slot_end in STANDARD_SLOTS:
                    free_rooms = find_available_rooms(db, alt_day, slot_start, slot_end, room_type=preferred_type)
                    if free_rooms:
                        chosen = free_rooms[0]
                        suggestions.append({
                            "suggestion_id": f"OPT-{idx}",
                            "conflict_type": c["type"],
                            "move_course": f"{target['course_code']} ({target['course_title']})",
                            "section": target["section"],
                            "from": f"{target['day_of_week']} {target['start_time']}-{target['end_time']} in {target['room_code']}",
                            "to": f"{alt_day} {slot_start}-{slot_end} in {chosen['room_code']} ({chosen['building']})",
                            "reason": f"Rebalances weekly load and resolves {c['type'].replace('_', ' ')} cleanly.",
                        })
                        placed = True
                        break
                if placed:
                    break
    return suggestions


def list_classrooms(db: Session) -> List[Dict[str, Any]]:
    rows = db.query(Classroom).order_by(Classroom.building, Classroom.room_code).all()
    return [
        {
            "id": r.id,
            "room_code": r.room_code,
            "building": r.building,
            "floor": r.floor,
            "capacity": r.capacity,
            "room_type": r.room_type,
            "facilities": r.facilities_json or [],
            "is_available": r.is_available,
        }
        for r in rows
    ]
