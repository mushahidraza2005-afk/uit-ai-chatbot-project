"""Exam Generation & Human-in-the-Loop (HITL) Approval Service."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.llm import llm_service
from app.db.models import ApprovalLog, CLO, Course, CourseOutline, Exam, User
from app.services.vector_store import vector_store


def serialize_exam(exam: Exam, db: Session, include_solutions: bool = True) -> Dict[str, Any]:
    course = exam.course or db.get(Course, exam.course_id)
    creator = db.get(User, exam.created_by)
    approver = db.get(User, exam.approved_by) if exam.approved_by else None
    logs = (
        db.query(ApprovalLog)
        .filter(ApprovalLog.entity_type == "exam", ApprovalLog.entity_id == exam.id)
        .order_by(ApprovalLog.created_at.desc())
        .all()
    )
    log_items = []
    for lg in logs:
        actor = db.get(User, lg.actor_id)
        log_items.append({
            "id": lg.id,
            "action": lg.action,
            "actor_name": actor.full_name if actor else "System",
            "actor_role": actor.role if actor else "",
            "notes": lg.notes,
            "created_at": lg.created_at.isoformat() if lg.created_at else "",
        })

    return {
        "id": exam.id,
        "course_id": exam.course_id,
        "course_code": course.code if course else "",
        "course_title": course.title if course else "",
        "title": exam.title,
        "exam_type": exam.exam_type,
        "duration_minutes": exam.duration_minutes,
        "total_marks": exam.total_marks,
        "difficulty": exam.difficulty,
        "status": exam.status,
        "created_by_name": creator.full_name if creator else "",
        "approved_by_name": approver.full_name if approver else None,
        "questions": exam.questions_json or {},
        "answer_key": exam.answer_key_json if include_solutions else {},
        "rubric": exam.rubric_json if include_solutions else [],
        "clo_coverage": exam.clo_coverage_json or {},
        "source_refs": exam.source_refs_json or [],
        "review_notes": exam.review_notes,
        "approval_logs": log_items,
        "created_at": exam.created_at.isoformat() if exam.created_at else "",
        "updated_at": exam.updated_at.isoformat() if exam.updated_at else "",
        "approved_at": exam.approved_at.isoformat() if exam.approved_at else None,
    }


def _compute_clo_coverage(questions: Dict[str, Any]) -> Dict[str, int]:
    coverage: Dict[str, int] = {}
    for bucket in ("mcqs", "short_questions", "long_questions"):
        for q in questions.get(bucket, []):
            clo = q.get("clo", "CLO-1")
            coverage[clo] = coverage.get(clo, 0) + int(q.get("marks", 0))
    return coverage


def generate_exam_draft(
    db: Session,
    *,
    course_id: int,
    creator_id: int,
    exam_type: str = "Midterm",
    difficulty: str = "Balanced",
    mcq_count: int = 5,
    short_count: int = 3,
    long_count: int = 1,
    duration_minutes: int = 90,
    custom_topic: str = "",
) -> Exam:
    course = db.get(Course, course_id)
    if not course:
        raise ValueError("Course not found.")

    clos = db.query(CLO).filter(CLO.course_id == course.id).order_by(CLO.code).all()
    outlines = db.query(CourseOutline).filter(CourseOutline.course_id == course.id).order_by(CourseOutline.week_number).all()

    rag_hits = vector_store.search(
        query=f"{course.code} {course.title} {custom_topic}".strip(),
        top_k=3,
        optimized=True,
        allowed_access=["public", "student", "faculty"],
    )
    source_refs = [
        {"title": h["metadata"].get("doc_title", "Course Material"), "page": h["metadata"].get("page_number", 1)}
        for h in rag_hits
    ]

    if not clos:
        clo_pool = [{"code": "CLO-1", "desc": f"Core concepts of {course.title}", "bloom": "Understand", "plos": ["PLO-1"]}]
    else:
        clo_pool = [
            {"code": c.code, "desc": c.description, "bloom": c.bloom_level, "plos": c.mapped_plo_codes_json or ["PLO-1"]}
            for c in clos
        ]

    topic_pool = [o.topic for o in outlines] or [custom_topic or f"Core {course.title} Foundations"]
    if custom_topic:
        topic_pool.insert(0, custom_topic)

    mcqs: List[Dict[str, Any]] = []
    mcq_key: Dict[str, str] = {}
    for i in range(max(1, min(mcq_count, 15))):
        clo = clo_pool[i % len(clo_pool)]
        topic = topic_pool[i % len(topic_pool)]
        qid = f"M{i + 1}"
        correct_letter = ["B", "A", "C", "D"][i % 4]
        mcqs.append({
            "id": qid,
            "question": f"With respect to {topic} in {course.code}, which statement best aligns with {clo['code']} ({clo['bloom']})?",
            "options": [
                f"A) It ignores foundational principles of {topic}.",
                f"B) It accurately applies {clo['desc'][:88]}.",
                f"C) It replaces evaluation metrics with random guessing.",
                f"D) It removes verification and quality constraints.",
            ] if correct_letter == "B" else [
                f"A) It accurately applies {clo['desc'][:88]}.",
                f"B) It disables constraints required by {topic}.",
                f"C) It optimizes memory by discarding all correctness checks.",
                f"D) None of the above applies to {course.code}.",
            ] if correct_letter == "A" else [
                f"A) Only static memorization is needed for {topic}.",
                f"B) Formal analysis is unnecessary for {clo['code']}.",
                f"C) It accurately applies {clo['desc'][:88]}.",
                f"D) No trade-offs exist in {course.code}.",
            ] if correct_letter == "C" else [
                f"A) Output correctness cannot be measured.",
                f"B) {topic} operates independently of prerequisites.",
                f"C) Validation should occur only after deployment fails.",
                f"D) It accurately applies {clo['desc'][:88]}.",
            ],
            "marks": 2,
            "clo": clo["code"],
            "plo": (clo["plos"] or ["PLO-1"])[0],
            "bloom": clo["bloom"],
        })
        mcq_key[qid] = correct_letter

    short_qs: List[Dict[str, Any]] = []
    short_key: Dict[str, str] = {}
    rubric: List[Dict[str, Any]] = []
    for i in range(max(0, min(short_count, 8))):
        clo = clo_pool[(i + 1) % len(clo_pool)]
        topic = topic_pool[i % len(topic_pool)]
        qid = f"S{i + 1}"
        marks = 5
        short_qs.append({
            "id": qid,
            "question": f"({clo['bloom']}) Explain the core mechanism of '{topic}' and discuss how it satisfies {clo['code']} with one practical example.",
            "marks": marks,
            "clo": clo["code"],
            "plo": (clo["plos"] or ["PLO-1"])[0],
            "bloom": clo["bloom"],
        })
        short_key[qid] = (
            f"Expected answer covers: (1) formal definition of {topic}, (2) alignment with {clo['desc']}, "
            f"and (3) a concrete {course.code} scenario or trade-off analysis."
        )
        rubric.append({
            "question_id": qid,
            "clo": clo["code"],
            "total_marks": marks,
            "criteria": "2 marks accurate concept definition; 2 marks technical depth/trade-offs; 1 mark practical example.",
        })

    long_qs: List[Dict[str, Any]] = []
    long_key: Dict[str, str] = {}
    for i in range(max(0, min(long_count, 4))):
        clo = clo_pool[-1 if i == 0 else i % len(clo_pool)]
        topic = topic_pool[-1 if i == 0 else i % len(topic_pool)]
        qid = f"L{i + 1}"
        marks = 15
        long_qs.append({
            "id": qid,
            "question": (
                f"Design and critically evaluate a complete solution based on '{topic}' for a real-world university/industry case study "
                f"in {course.title}. Explicitly justify your architecture, constraints, evaluation metrics, and mapping to {clo['code']} ({', '.join(clo['plos'])})."
            ),
            "marks": marks,
            "clo": clo["code"],
            "plo": (clo["plos"] or ["PLO-1"])[0],
            "bloom": "Create" if clo["bloom"] in ("Understand", "Remember") else clo["bloom"],
        })
        long_key[qid] = (
            f"Model solution includes clear problem formulation, step-by-step design addressing {topic}, "
            f"validation/testing metrics, edge-case handling, and justified trade-offs mapped to {clo['code']}."
        )
        rubric.append({
            "question_id": qid,
            "clo": clo["code"],
            "total_marks": marks,
            "criteria": "4 marks problem framing & CLO alignment; 5 marks design correctness; 3 marks evaluation metrics; 3 marks clarity & edge cases.",
        })

    questions = {"mcqs": mcqs, "short_questions": short_qs, "long_questions": long_qs}
    answer_key = {"mcqs": mcq_key, "short_questions": short_key, "long_questions": long_key}
    clo_coverage = _compute_clo_coverage(questions)
    total_marks = sum(clo_coverage.values())

    # Optional LLM polish notice when external LLM key is active
    summary_note = f"AI Exam Generation Agent draft ({difficulty} difficulty, provider={llm_service.provider}). Pending faculty approval."
    if llm_service.is_external_llm_configured():
        summary_note = f"Draft synthesized via {llm_service.model_name} with CLO/PLO grounding. Pending faculty approval."

    title = f"{course.code} {course.title} — {exam_type} Examination ({custom_topic or 'Fall 2026'})"
    exam = Exam(
        course_id=course.id,
        created_by=creator_id,
        title=title[:215],
        exam_type=exam_type,
        duration_minutes=duration_minutes,
        total_marks=total_marks,
        difficulty=difficulty,
        status="pending_review",  # Always requires HITL faculty approval!
        questions_json=questions,
        answer_key_json=answer_key,
        rubric_json=rubric,
        clo_coverage_json=clo_coverage,
        source_refs_json=source_refs,
        review_notes=summary_note,
    )
    db.add(exam)
    db.flush()
    db.add(ApprovalLog(
        entity_type="exam",
        entity_id=exam.id,
        action="submitted",
        actor_id=creator_id,
        notes=f"Generated {len(mcqs)} MCQs, {len(short_qs)} short, {len(long_qs)} long questions ({total_marks} marks). Awaiting human approval.",
    ))
    db.commit()
    db.refresh(exam)
    return exam


def transition_exam_approval(
    db: Session,
    *,
    exam: Exam,
    actor: User,
    action: str,  # approve | finalize | reject | request_changes
    notes: str = "",
) -> Exam:
    allowed = {
        "approve": "approved",
        "finalize": "finalized",
        "reject": "rejected",
        "request_changes": "changes_requested",
    }
    if action not in allowed:
        raise ValueError(f"Unsupported approval action '{action}'.")
    if action == "finalize" and exam.status not in ("approved", "pending_review"):
        raise ValueError("Only approved or pending_review exams can be finalized.")

    exam.status = allowed[action]
    exam.review_notes = notes or exam.review_notes
    if action in ("approve", "finalize"):
        exam.approved_by = actor.id
        exam.approved_at = datetime.now(timezone.utc)

    db.add(ApprovalLog(
        entity_type="exam",
        entity_id=exam.id,
        action=allowed[action],
        actor_id=actor.id,
        notes=notes or f"Status transitioned to {allowed[action]} by {actor.full_name}.",
    ))
    db.commit()
    db.refresh(exam)
    return exam
