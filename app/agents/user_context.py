"""Structured user profile context loader and personalization utilities for UIT AI agents."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from sqlalchemy.orm import Session

from app.db.models import Course, Department, Enrollment, Faculty, Student, User

PERSONALIZED_QUERY_RE = re.compile(
    r"\b(?:my|our|me|i|myself)\b|\bnext\s+semester\b|\bthis\s+semester\b|"
    r"\bcurrent\s+semester\b|\bwho\s+is\s+(?:my|our)\b",
    re.IGNORECASE,
)


def is_personalized_query(query: str) -> bool:
    return bool(PERSONALIZED_QUERY_RE.search((query or "").strip()))


def build_user_context(db: Session, user: User) -> Dict[str, Any]:
    """Build a compact, verified context dictionary for the authenticated user."""
    ctx: Dict[str, Any] = {
        "user_id": user.id,
        "full_name": user.full_name,
        "email": user.email,
        "role": user.role,
        "profile_complete": user.role == "admin",
        "missing_fields": [],
    }

    if user.role == "student":
        st = db.query(Student).filter(Student.user_id == user.id).first()
        if not st:
            ctx["missing_fields"] = ["department", "program", "semester", "section", "roll_number"]
            return ctx
        dept = db.get(Department, st.department_id)
        programs = list(dept.programs_json or []) if dept else []
        program = (st.program or "").strip() or (programs[0] if programs else "")
        enrollments = (
            db.query(Course)
            .join(Enrollment, Enrollment.course_id == Course.id)
            .filter(Enrollment.student_id == st.id, Enrollment.status == "active")
            .order_by(Course.code)
            .all()
        )
        missing: List[str] = []
        if not dept:
            missing.append("department")
        if not st.semester:
            missing.append("semester")
        if not program:
            missing.append("program")
        ctx.update({
            "profile_complete": bool(dept and st.semester >= 1),
            "missing_fields": missing,
            "roll_number": st.roll_number,
            "department_id": dept.id if dept else None,
            "department_code": dept.code if dept else "",
            "department_name": dept.name if dept else "",
            "department_head": dept.head_name if dept else "",
            "dean_name": dept.dean_name if dept else "",
            "department_building": dept.building if dept else "",
            "program": program,
            "semester": st.semester,
            "next_semester": (st.semester + 1) if 1 <= st.semester < 8 else None,
            "section": st.section,
            "batch": st.batch,
            "cgpa": st.cgpa,
            "enrolled_courses": [f"{c.code} ({c.title})" for c in enrollments[:8]],
        })
        return ctx

    if user.role == "faculty":
        fac = db.query(Faculty).filter(Faculty.user_id == user.id).first()
        if not fac:
            ctx["missing_fields"] = ["department", "designation", "office_room", "specialization"]
            return ctx
        dept = db.get(Department, fac.department_id)
        missing = []
        if not dept:
            missing.append("department")
        if not (fac.designation or "").strip():
            missing.append("designation")
        ctx.update({
            "profile_complete": bool(dept and (fac.designation or "").strip()),
            "missing_fields": missing,
            "employee_id": fac.employee_id,
            "department_id": dept.id if dept else None,
            "department_code": dept.code if dept else "",
            "department_name": dept.name if dept else "",
            "department_head": dept.head_name if dept else "",
            "dean_name": dept.dean_name if dept else "",
            "department_building": dept.building if dept else "",
            "designation": fac.designation,
            "office_room": fac.office_room,
            "specialization": fac.specialization,
        })
        return ctx

    return ctx


def format_user_context_prompt(user_context: Dict[str, Any]) -> str:
    """Format a compact, token-efficient user profile block for the agent system prompt."""
    role = user_context.get("role", "student")
    lines = [
        f"Name: {user_context.get('full_name', 'Unknown')} | Role: {role}",
    ]
    if role == "student":
        if user_context.get("profile_complete"):
            dept_code = user_context.get("department_code", "")
            dept_name = user_context.get("department_name", "")
            hod = user_context.get("department_head") or "Not recorded"
            dean = user_context.get("dean_name") or "Use leadership lookup tool if asked"
            sem = user_context.get("semester")
            next_sem = user_context.get("next_semester")
            lines.append(
                f"Department: {dept_code} ({dept_name}) | Program: {user_context.get('program') or 'Not set'}"
            )
            lines.append(
                f"Semester: {sem} (Next semester: {next_sem if next_sem else 'Final/Graduating'}) | "
                f"Section: {user_context.get('section', '')} | Batch: {user_context.get('batch', '')} | "
                f"Roll#: {user_context.get('roll_number', '')}"
            )
            lines.append(f"Department HOD: {hod} | Faculty Dean: {dean}")
            enrolled = user_context.get("enrolled_courses") or []
            if enrolled:
                lines.append("Active Enrolled Courses: " + ", ".join(enrolled))
        else:
            missing = ", ".join(user_context.get("missing_fields") or ["department", "semester"])
            lines.append(
                f"Student profile is INCOMPLETE (missing: {missing}). "
                "If the user asks personal questions (e.g., 'my HOD', 'my department', 'next semester courses'), "
                "tell them to fill in My Profile in the sidebar and offer to answer once they share or save it."
            )
    elif role == "faculty":
        if user_context.get("profile_complete"):
            lines.append(
                f"Department: {user_context.get('department_code', '')} ({user_context.get('department_name', '')}) | "
                f"Designation: {user_context.get('designation', '')} | Office: {user_context.get('office_room') or 'Not set'}"
            )
            lines.append(
                f"Department HOD: {user_context.get('department_head') or 'Not recorded'} | "
                f"Specialization: {user_context.get('specialization') or 'Not set'}"
            )
        else:
            missing = ", ".join(user_context.get("missing_fields") or ["department", "designation"])
            lines.append(
                f"Faculty profile is INCOMPLETE (missing: {missing}). "
                "Prompt them to complete My Profile in the sidebar for personalized department/schedule answers."
            )
    else:
        lines.append("Scope: UIT University Administrator (full academic & portal access).")

    return "\n".join(lines)


def suggest_default_follow_ups(
    user_context: Dict[str, Any],
    agents_used: List[str],
    query: str,
) -> List[str]:
    """Deterministic role-aware follow-up suggestions for offline fallback or missing model suggestions."""
    role = user_context.get("role", "student")
    ql = (query or "").lower()
    suggestions: List[str] = []

    if not user_context.get("profile_complete") and role in ("student", "faculty"):
        suggestions.append("How do I complete my profile for personalized UIT answers?")

    if "scheduling" in agents_used or any(k in ql for k in ("timetable", "schedule", "room", "conflict")):
        suggestions.extend([
            "Check if I have any timetable conflicts this week",
            "Which classrooms or labs are free right now?",
        ])
    elif any(k in ql for k in ("hod", "dean", "department", "faculty")):
        if role == "student":
            suggestions.extend([
                "Which courses will I be offered in my next semester?",
                "Who are the faculty members in my department?",
            ])
        else:
            suggestions.extend([
                "Show my teaching timetable for this week",
                "List courses in my department",
            ])
    elif any(k in ql for k in ("fee", "tuition", "scholarship", "admission", "apply")):
        suggestions.extend([
            "What is the UIT fee refund policy?",
            "What scholarships or financial aid are available at UIT?",
        ])
    elif any(k in ql for k in ("portal", "attendance", "voucher", "transcript", "lms")):
        if role == "student":
            suggestions.extend([
                "Where can I view my attendance in the UIT Student Portal?",
                "How do I download my fee voucher on the Student Portal?",
            ])
        else:
            suggestions.extend([
                "How do I manage courses and grading on the Faculty Portal?",
                "Show my weekly teaching schedule",
            ])
    else:
        if role == "student":
            suggestions.extend([
                "Who is my department HOD?",
                "Which courses will I be offered next semester?",
                "What are the UIT attendance and grading policies?",
            ])
        else:
            suggestions.extend([
                "Show my weekly timetable and detect any conflicts",
                "Generate a CLO-aligned midterm exam draft",
                "What are the UIT academic policies?",
            ])

    # Deduplicate while preserving order and cap at 3
    seen = set()
    out: List[str] = []
    for item in suggestions:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
        if len(out) == 3:
            break
    return out
