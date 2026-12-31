"""Agent 3: AI Exam Generation Agent (CLO/PLO-aligned with HITL Faculty Approval)."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from sqlalchemy.orm import Session

from app.core.llm import estimate_cost_usd, estimate_tokens
from app.db.models import CLO, Course
from app.services.exam_service import generate_exam_draft


def run_exam_agent(
    db: Session,
    query: str,
    user_id: int,
    user_role: str,
    optimized: bool = True,
) -> Dict[str, Any]:
    tool_calls: List[Dict[str, Any]] = []

    # RBAC Enforcement Gate inside the agent too (defense in depth)
    if user_role not in ("faculty", "admin"):
        msg = (
            "#### Access Restricted — Human Approval & RBAC Gate\n"
            "Official examination paper generation, answer keys, and marking rubrics are restricted to **Faculty** and **Admin** accounts.\n\n"
            "If you are preparing for exams, ask the **Study Coach Agent** to generate a **practice quiz** or explain weak CLOs!"
        )
        pt, ct = estimate_tokens(query), estimate_tokens(msg)
        return {
            "agent": "exam_generation",
            "output": msg,
            "tool_calls": [{"agent": "exam_generation", "tool": "rbac_check", "args": {"role": user_role}, "result_count": 0}],
            "citations": [],
            "rag_chunks": 0,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "estimated_cost_usd": estimate_cost_usd(pt, ct),
            "rbac_blocked": True,
        }

    # Resolve course from query (e.g., CS412, AI401, SE305)
    courses = db.query(Course).all()
    selected_course = None
    code_match = re.search(r"\b([A-Za-z]{2}\d{3})\b", query)
    if code_match:
        code = code_match.group(1).upper()
        selected_course = next((c for c in courses if c.code.upper() == code), None)
    if not selected_course:
        ql = query.lower()
        selected_course = next((c for c in courses if c.title.lower() in ql or c.code.lower() in ql), None)
    if not selected_course:
        selected_course = next((c for c in courses if c.code == "CS412"), courses[0] if courses else None)

    if not selected_course:
        msg = "No courses found in database to generate an exam."
        return {"agent": "exam_generation", "output": msg, "tool_calls": [], "citations": [], "rag_chunks": 0, "prompt_tokens": 20, "completion_tokens": 15, "estimated_cost_usd": 0.0}

    clos = db.query(CLO).filter(CLO.course_id == selected_course.id).all()
    tool_calls.append({"agent": "exam_generation", "tool": "get_course_clos_plos", "args": {"course_code": selected_course.code}, "result_count": len(clos)})

    ql = query.lower()
    exam_type = "Final" if "final" in ql else "Quiz" if "quiz" in ql else "Midterm"
    difficulty = "Challenging" if "hard" in ql or "challenging" in ql else "Foundational" if "easy" in ql else "Balanced"

    exam = generate_exam_draft(
        db,
        course_id=selected_course.id,
        creator_id=user_id,
        exam_type=exam_type,
        difficulty=difficulty,
        mcq_count=5,
        short_count=3,
        long_count=1,
        duration_minutes=90 if exam_type != "Quiz" else 30,
    )
    tool_calls.append({
        "agent": "exam_generation",
        "tool": "generate_exam_paper",
        "args": {"course": selected_course.code, "type": exam_type, "status": exam.status},
        "result_count": exam.total_marks,
    })

    cov = ", ".join(f"{k}: {v} marks" for k, v in (exam.clo_coverage_json or {}).items())
    output = (
        f"#### Draft Exam Created (Human Approval Required)\n"
        f"- **Title:** {exam.title}\n"
        f"- **Exam ID:** `#{exam.id}` | **Type:** {exam.exam_type} | **Total Marks:** {exam.total_marks} | **Duration:** {exam.duration_minutes} mins\n"
        f"- **Status:** `{exam.status}` *(cannot be finalized without faculty sign-off)*\n"
        f"- **CLO Coverage:** {cov}\n\n"
        f"Generated **5 MCQs**, **3 Short Questions**, **1 Long Question**, plus complete **Answer Key** and **Marking Rubric**.\n\n"
        f"Open **Exam Studio** in the sidebar to inspect, edit, and **Approve / Finalize** this draft."
    )
    pt = estimate_tokens(query) + (180 if optimized else 620)
    ct = estimate_tokens(output)
    return {
        "agent": "exam_generation",
        "output": output,
        "tool_calls": tool_calls,
        "citations": exam.source_refs_json or [],
        "rag_chunks": len(exam.source_refs_json or []),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "estimated_cost_usd": estimate_cost_usd(pt, ct),
    }
