"""Study Coach service: analytics, weak-topic detection, quizzes, grading, and study plans."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.llm import llm_service
from app.db.models import CLO, Course, Enrollment, QuizAttempt, Student, StudentProgress, StudyPlan
from app.services.vector_store import vector_store

QUESTION_BANK: Dict[str, List[Dict[str, Any]]] = {
    "CS412": [
        {
            "topic": "Informed Search & A* Heuristics",
            "clo": "CLO-1",
            "question": "For A* graph search to guarantee optimality without re-expanding closed nodes, the heuristic must be:",
            "options": ["A) Random", "B) Consistent (monotonic)", "C) Strictly greater than h*(n)", "D) Unbounded"],
            "correct": "B",
            "explanation": "Consistency ensures h(n) <= c(n, a, n') + h(n'), guaranteeing optimal path costs upon first expansion.",
        },
        {
            "topic": "Bayesian Networks & MDPs",
            "clo": "CLO-2",
            "question": "What structure is used by a Bayesian Network to represent conditional dependencies?",
            "options": ["A) Cyclic undirected graph", "B) Directed Acyclic Graph (DAG)", "C) Binary Heap", "D) Hash Map"],
            "correct": "B",
            "explanation": "Bayesian Networks are DAGs where nodes are random variables and edges denote conditional dependence.",
        },
        {
            "topic": "RAG Chunking & Grounding",
            "clo": "CLO-3",
            "question": "Why does RAG attach document citations and page numbers to generated answers?",
            "options": ["A) To increase hallucination rate", "B) To enable verification and trust in institutional sources", "C) To disable vector indexing", "D) To remove RBAC checks"],
            "correct": "B",
            "explanation": "Citations ground LLM answers in retrieved university sources so users can audit accuracy.",
        },
        {
            "topic": "Bayesian Networks & MDPs",
            "clo": "CLO-2",
            "question": "In a Markov Decision Process (MDP), what does the discount factor gamma control?",
            "options": ["A) Learning rate of tokenizer", "B) Relative importance of future rewards vs immediate rewards", "C) Vector embedding dimension", "D) Database pool size"],
            "correct": "B",
            "explanation": "A gamma near 0 favors immediate rewards; near 1 values long-term cumulative rewards.",
        },
    ],
    "AI401": [
        {
            "topic": "Bias-Variance & Regularization",
            "clo": "CLO-1",
            "question": "Which regularization penalty can drive irrelevant feature coefficients strictly to zero?",
            "options": ["A) L2 (Ridge)", "B) L1 (Lasso)", "C) Dropout only", "D) Softmax"],
            "correct": "B",
            "explanation": "L1 (Lasso) adds |w| penalty whose diamond geometry creates sparse solutions.",
        },
        {
            "topic": "ROC-AUC & Evaluation Metrics",
            "clo": "CLO-2",
            "question": "On a 98%-negative imbalanced fraud dataset, which evaluation metric pair is most reliable?",
            "options": ["A) Raw accuracy only", "B) Precision, Recall, and F1-score", "C) Training MSE", "D) Epoch number"],
            "correct": "B",
            "explanation": "Accuracy gives 98% for always predicting negative; Precision/Recall/F1 reflect true minority detection.",
        },
        {
            "topic": "Bias-Variance & Regularization",
            "clo": "CLO-1",
            "question": "A model with 99% training accuracy and 62% validation accuracy suffers primarily from:",
            "options": ["A) High bias (underfitting)", "B) High variance (overfitting)", "C) Perfect generalization", "D) Zero noise"],
            "correct": "B",
            "explanation": "Large train-validation gap is the classic symptom of overfitting (high variance).",
        },
    ],
    "CS402": [
        {
            "topic": "Deadlock Avoidance (Banker's Algorithm)",
            "clo": "CLO-1",
            "question": "Which of the following is NOT one of Coffman's four necessary conditions for deadlock?",
            "options": ["A) Mutual Exclusion", "B) Hold and Wait", "C) Preemption allowed", "D) Circular Wait"],
            "correct": "C",
            "explanation": "No Preemption (not preemption allowed) is required for deadlock to occur.",
        },
        {
            "topic": "Deadlock Avoidance (Banker's Algorithm)",
            "clo": "CLO-1",
            "question": "Banker's Algorithm grants a resource request only when the resulting state is:",
            "options": ["A) Starved", "B) Safe (at least one completion sequence exists)", "C) Circular", "D) Deadlocked"],
            "correct": "B",
            "explanation": "A safe state guarantees all processes can eventually finish without deadlock.",
        },
    ],
    "CS308": [
        {
            "topic": "BCNF Normalization & Indexing",
            "clo": "CLO-1",
            "question": "A table is in Boyce-Codd Normal Form (BCNF) when, for every non-trivial FD X -> Y:",
            "options": ["A) Y is a foreign key", "B) X is a superkey", "C) The table has 2 columns", "D) Y is nullable"],
            "correct": "B",
            "explanation": "BCNF eliminates redundancy by requiring every determinant X to be a superkey.",
        },
        {
            "topic": "BCNF Normalization & Indexing",
            "clo": "CLO-2",
            "question": "Which data structure is most commonly used for range-query database indexes in PostgreSQL?",
            "options": ["A) Stack", "B) B+ Tree", "C) Circular queue", "D) Linked list"],
            "correct": "B",
            "explanation": "B+ trees maintain sorted leaf nodes for fast equality and range scans.",
        },
    ],
}


def get_student_profile(db: Session, user_id: int) -> Optional[Student]:
    return db.query(Student).filter(Student.user_id == user_id).first()


def get_performance_summary(db: Session, user_id: int) -> Dict[str, Any]:
    student = get_student_profile(db, user_id)
    if not student:
        # Provide safe empty structure for faculty/admin exploring view
        return {
            "student_roll": "N/A",
            "cgpa": 0.0,
            "average_mastery": 0.0,
            "weak_topics": [],
            "progress_items": [],
            "recent_quizzes": [],
        }
    rows = (
        db.query(StudentProgress)
        .filter(StudentProgress.student_id == student.id)
        .order_by(StudentProgress.mastery_score.asc())
        .all()
    )
    items = []
    for r in rows:
        course = r.course or db.get(Course, r.course_id)
        items.append({
            "id": r.id,
            "course_id": r.course_id,
            "course_code": course.code if course else "",
            "course_title": course.title if course else "",
            "topic": r.topic,
            "clo_code": r.clo_code,
            "mastery_score": round(r.mastery_score, 1),
            "attempts_count": r.attempts_count,
            "correct_count": r.correct_count,
            "weak_flag": r.weak_flag,
        })
    avg_mastery = round(sum(i["mastery_score"] for i in items) / len(items), 1) if items else 0.0
    weak = [i for i in items if i["weak_flag"] or i["mastery_score"] < 65.0]

    quizzes = (
        db.query(QuizAttempt)
        .filter(QuizAttempt.student_id == student.id)
        .order_by(QuizAttempt.created_at.desc())
        .limit(8)
        .all()
    )
    quiz_list = [
        {
            "id": q.id,
            "course_id": q.course_id,
            "topic": q.topic,
            "score": q.score,
            "total_marks": q.total_marks,
            "percentage": round(q.percentage, 1),
            "status": q.status,
            "weak_topics": q.weak_topics_json or [],
            "created_at": q.created_at.isoformat() if q.created_at else "",
        }
        for q in quizzes
    ]
    return {
        "student_roll": student.roll_number,
        "cgpa": student.cgpa,
        "average_mastery": avg_mastery,
        "weak_topics": weak,
        "progress_items": items,
        "recent_quizzes": quiz_list,
    }


def generate_practice_quiz(db: Session, user_id: int, course_id: int, num_questions: int = 3) -> Dict[str, Any]:
    course = db.get(Course, course_id)
    if not course:
        raise ValueError("Course not found.")
    bank = QUESTION_BANK.get(course.code)
    if not bank:
        clos = db.query(CLO).filter(CLO.course_id == course.id).all()
        clo_code = clos[0].code if clos else "CLO-1"
        bank = [
            {
                "topic": f"{course.title} Fundamentals",
                "clo": clo_code,
                "question": f"Which practice best demonstrates mastery of {course.code} ({course.title})?",
                "options": [
                    "A) Memorizing terms without solving problems",
                    "B) Applying principles to practical problems and verifying outcomes",
                    "C) Skipping prerequisite concepts",
                    "D) Ignoring evaluation criteria",
                ],
                "correct": "B",
                "explanation": "Mastery comes from applying concepts analytically and verifying results.",
            }
        ]
    selected = bank[: max(1, min(num_questions, len(bank)))]
    quiz_questions = [
        {
            "id": f"Q{idx + 1}",
            "topic": q["topic"],
            "clo": q["clo"],
            "question": q["question"],
            "options": q["options"],
            "correct": q["correct"],
            "explanation": q["explanation"],
        }
        for idx, q in enumerate(selected)
    ]

    student = get_student_profile(db, user_id)
    quiz_id = None
    if student:
        attempt = QuizAttempt(
            student_id=student.id,
            course_id=course.id,
            topic=f"{course.code} Practice Quiz",
            questions_json=quiz_questions,
            answers_json={},
            score=0.0,
            total_marks=float(len(quiz_questions)),
            percentage=0.0,
            weak_topics_json=[],
            status="active",
        )
        db.add(attempt)
        db.commit()
        db.refresh(attempt)
        quiz_id = attempt.id

    # Strip answers when sending to student UI before submission
    public_questions = [
        {"id": q["id"], "topic": q["topic"], "clo": q["clo"], "question": q["question"], "options": q["options"]}
        for q in quiz_questions
    ]
    return {
        "quiz_id": quiz_id,
        "course_id": course.id,
        "course_code": course.code,
        "course_title": course.title,
        "questions": public_questions,
    }


def submit_quiz_attempt(db: Session, user_id: int, quiz_id: int, answers: Dict[str, str]) -> Dict[str, Any]:
    student = get_student_profile(db, user_id)
    if not student:
        raise ValueError("Quiz submission is available for student accounts.")
    attempt = db.query(QuizAttempt).filter(QuizAttempt.id == quiz_id, QuizAttempt.student_id == student.id).first()
    if not attempt:
        raise ValueError("Quiz attempt not found.")

    questions = attempt.questions_json or []
    score = 0.0
    weak_topics: List[str] = []
    feedback: List[Dict[str, Any]] = []

    for q in questions:
        qid = q["id"]
        chosen = (answers.get(qid) or "").strip().upper()[:1]
        is_correct = chosen == q["correct"].upper()
        if is_correct:
            score += 1.0
        else:
            if q["topic"] not in weak_topics:
                weak_topics.append(q["topic"])
        feedback.append({
            "id": qid,
            "topic": q["topic"],
            "your_answer": chosen or "None",
            "correct_answer": q["correct"],
            "is_correct": is_correct,
            "explanation": q.get("explanation", ""),
        })

        # Update StudentProgress mastery score incrementally
        prog = (
            db.query(StudentProgress)
            .filter(
                StudentProgress.student_id == student.id,
                StudentProgress.course_id == attempt.course_id,
                StudentProgress.topic == q["topic"],
            )
            .first()
        )
        if not prog:
            prog = StudentProgress(
                student_id=student.id,
                course_id=attempt.course_id,
                topic=q["topic"],
                clo_code=q.get("clo", "CLO-1"),
                mastery_score=100.0 if is_correct else 40.0,
                attempts_count=1,
                correct_count=1 if is_correct else 0,
                weak_flag=not is_correct,
            )
            db.add(prog)
        else:
            prog.attempts_count += 1
            if is_correct:
                prog.correct_count += 1
                prog.mastery_score = min(100.0, prog.mastery_score + 8.0)
            else:
                prog.mastery_score = max(10.0, prog.mastery_score - 6.0)
            prog.weak_flag = prog.mastery_score < 65.0
            prog.last_studied_at = datetime.now(timezone.utc)

    total = max(float(len(questions)), 1.0)
    pct = round((score / total) * 100.0, 1)
    attempt.answers_json = answers
    attempt.score = score
    attempt.total_marks = total
    attempt.percentage = pct
    attempt.weak_topics_json = weak_topics
    attempt.status = "submitted"
    db.commit()

    return {
        "quiz_id": attempt.id,
        "score": score,
        "total_marks": total,
        "percentage": pct,
        "weak_topics": weak_topics,
        "feedback": feedback,
    }


def explain_topic(db: Session, topic: str, course_code: Optional[str] = None) -> Dict[str, Any]:
    hits = vector_store.search(
        query=f"{course_code or ''} {topic}".strip(),
        top_k=3,
        optimized=True,
        allowed_access=["public", "student"],
    )
    refs = [
        {"title": h["metadata"].get("doc_title", "Course Material"), "page": h["metadata"].get("page_number", 1), "score": h["score"]}
        for h in hits
    ]
    context_text = "\n\n".join(h["text"] for h in hits)
    fallback = (
        f"### Understanding: {topic}\n\n"
        + (f"**Grounded from UIT Course Material:**\n{context_text[:900]}\n\n" if context_text else "")
        + "**Key Study Breakdown:**\n"
        f"1. **Core Idea:** Break `{topic}` into inputs, core invariant/rule, and measurable outcome.\n"
        "2. **Common Exam Pitfall:** Distinguish formal definitions from intuition (e.g., admissible vs consistent heuristics, or L1 vs L2 penalties).\n"
        "3. **Quick Self-Check:** Try explaining the concept aloud in 3 sentences, then take a 3-question practice quiz in the Study Coach tab."
    )
    res = llm_service.generate(
        system_prompt="You are the UIT AI Study Coach. Explain clearly with intuition, concise bullets, and grounded citations.",
        user_prompt=f"Explain '{topic}' (course: {course_code or 'General'}). Context:\n{context_text}",
        fallback_response=fallback,
    )
    return {"topic": topic, "explanation": res.content, "citations": refs, "provider": res.provider}


def build_study_plan(db: Session, user_id: int, days: int = 5, daily_hours: float = 2.5, goal: str = "") -> Dict[str, Any]:
    student = get_student_profile(db, user_id)
    summary = get_performance_summary(db, user_id)
    focus_items = summary["weak_topics"] or summary["progress_items"]
    if not focus_items:
        focus_items = [{"course_code": "CS412", "topic": "Core Search & RAG Review", "mastery_score": 60.0, "clo_code": "CLO-1"}]

    schedule_days: List[Dict[str, Any]] = []
    for d in range(1, max(3, min(days, 14)) + 1):
        target = focus_items[(d - 1) % len(focus_items)]
        schedule_days.append({
            "day": f"Day {d}",
            "focus_course": target["course_code"],
            "topic": target["topic"],
            "clo": target.get("clo_code", "CLO-1"),
            "current_mastery": target["mastery_score"],
            "duration_hrs": round(daily_hours, 1),
            "activity": (
                f"Active recall on {target['topic']} ({round(daily_hours * 0.45, 1)}h), "
                f"worked examples ({round(daily_hours * 0.35, 1)}h), and targeted practice quiz ({round(daily_hours * 0.20, 1)}h)."
            ),
        })

    title = f"{days}-Day Personalized Study Plan ({datetime.now().strftime('%b %Y')})"
    plan_goal = goal or f"Target weak topics and lift mastery scores above 78%."

    plan_id = None
    if student:
        plan = StudyPlan(
            student_id=student.id,
            title=title,
            goal=plan_goal,
            days_count=days,
            daily_hours=daily_hours,
            plan_json=schedule_days,
            status="active",
        )
        db.add(plan)
        db.commit()
        db.refresh(plan)
        plan_id = plan.id

    return {
        "id": plan_id,
        "title": title,
        "goal": plan_goal,
        "days_count": days,
        "daily_hours": daily_hours,
        "plan": schedule_days,
    }


def list_study_plans(db: Session, user_id: int) -> List[Dict[str, Any]]:
    student = get_student_profile(db, user_id)
    if not student:
        return []
    rows = db.query(StudyPlan).filter(StudyPlan.student_id == student.id).order_by(StudyPlan.created_at.desc()).all()
    return [
        {
            "id": r.id,
            "title": r.title,
            "goal": r.goal,
            "days_count": r.days_count,
            "daily_hours": r.daily_hours,
            "plan": r.plan_json or [],
            "status": r.status,
            "created_at": r.created_at.isoformat() if r.created_at else "",
        }
        for r in rows
    ]
