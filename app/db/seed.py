"""Seed realistic UIT University data, CLOs/PLOs, timetables (with conflicts), and indexed documents."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict

from sqlalchemy.orm import Session

from app.core.security import hash_password
from app.db.models import (
    ApprovalLog,
    CLO,
    Classroom,
    Course,
    CourseOutline,
    Department,
    Enrollment,
    Exam,
    Faculty,
    PLO,
    QuizAttempt,
    Student,
    StudentProgress,
    StudyPlan,
    Timetable,
    User,
)
from app.services.document_processor import ingest_document_bytes

try:
    import pymupdf as fitz  # type: ignore
except ImportError:  # pragma: no cover
    try:
        import fitz  # type: ignore
    except ImportError:
        fitz = None  # type: ignore


def _build_doc_bytes(title: str, pages_text: list[str]) -> tuple[str, bytes]:
    """Generate a real multi-page PDF via PyMuPDF when installed, otherwise rich Markdown."""
    slug = title.lower().replace(" ", "_").replace("&", "and").replace("/", "_")
    if fitz is not None:
        doc = fitz.open()
        for idx, text in enumerate(pages_text, start=1):
            page = doc.new_page(width=612, height=792)
            header = f"UIT University Official Document — {title} (Page {idx}/{len(pages_text)})\n\n"
            page.insert_textbox(fitz.Rect(50, 50, 562, 742), header + text, fontsize=10.5, fontname="helv")
        data = doc.tobytes()
        doc.close()
        return f"{slug}.pdf", data

    md = "\n\n".join(f"# {title} — Section {i}\n\n{t}" for i, t in enumerate(pages_text, start=1))
    return f"{slug}.md", md.encode("utf-8")


def seed_database(db: Session) -> Dict[str, int]:
    """Idempotently populate the UIT AI Companion database."""
    if db.query(Department).first():
        return {"status": 0}

    # 1. Departments
    depts_data = [
        ("CS", "Department of Computer Science", "Dr. Salman Qureshi", "Academic Block A", "Focuses on algorithms, AI, systems engineering, databases, and cybersecurity.", ["BS Computer Science", "MS Computer Science", "PhD Computer Science"]),
        ("SE", "Department of Software Engineering", "Dr. Hina Mahmood", "Academic Block B", "Specializes in software architecture, DevOps, QA engineering, and agile systems.", ["BS Software Engineering", "MS Software Engineering"]),
        ("AI", "Department of Artificial Intelligence", "Dr. Kamran Siddiqui", "Innovation Center", "Centers on machine learning, NLP, computer vision, and agentic AI systems.", ["BS Artificial Intelligence", "MS Data Science & AI"]),
        ("EE", "Department of Electrical Engineering", "Dr. Tariq Nadeem", "Engineering Block C", "Covers digital systems, embedded hardware, power systems, and signal processing.", ["BE Electrical Engineering", "ME Electrical Engineering"]),
        ("MS", "Department of Management Sciences", "Prof. Nadia Farooq", "Business Wing D", "Blends technology management, analytics, entrepreneurship, and finance.", ["BBA", "MBA"]),
    ]
    depts: Dict[str, Department] = {}
    for code, name, head, bldg, desc, progs in depts_data:
        d = Department(code=code, name=name, head_name=head, building=bldg, description=desc, programs_json=progs)
        db.add(d)
        db.flush()
        depts[code] = d

    # 2. Users (Demo Student, Faculty, Admin + peers)
    student_user = User(
        email="student@uit.edu.pk",
        hashed_password=hash_password("UITStudent123!"),
        full_name="Ayesha Khan",
        role="student",
        avatar_initials="AK",
        theme_pref="dark",
    )
    student2_user = User(
        email="bilal.ahmed@uit.edu.pk",
        hashed_password=hash_password("UITStudent123!"),
        full_name="Bilal Ahmed",
        role="student",
        avatar_initials="BA",
        theme_pref="dark",
    )
    faculty_user = User(
        email="faculty@uit.edu.pk",
        hashed_password=hash_password("UITFaculty123!"),
        full_name="Dr. Tariq Mahmood",
        role="faculty",
        avatar_initials="TM",
        theme_pref="dark",
    )
    faculty2_user = User(
        email="sana.rizvi@uit.edu.pk",
        hashed_password=hash_password("UITFaculty123!"),
        full_name="Dr. Sana Rizvi",
        role="faculty",
        avatar_initials="SR",
        theme_pref="light",
    )
    faculty3_user = User(
        email="omar.siddiqui@uit.edu.pk",
        hashed_password=hash_password("UITFaculty123!"),
        full_name="Engr. Omar Siddiqui",
        role="faculty",
        avatar_initials="OS",
        theme_pref="dark",
    )
    admin_user = User(
        email="admin@uit.edu.pk",
        hashed_password=hash_password("UITAdmin123!"),
        full_name="Sarah Raza",
        role="admin",
        avatar_initials="SR",
        theme_pref="dark",
    )
    db.add_all([student_user, student2_user, faculty_user, faculty2_user, faculty3_user, admin_user])
    db.flush()

    # 3. Student & Faculty Profiles
    s1 = Student(user_id=student_user.id, roll_number="23B-042-CS", department_id=depts["CS"].id, semester=6, section="A", batch="Fall-2023", cgpa=3.58)
    s2 = Student(user_id=student2_user.id, roll_number="23B-019-SE", department_id=depts["SE"].id, semester=6, section="B", batch="Fall-2023", cgpa=3.34)
    db.add_all([s1, s2])

    f1 = Faculty(user_id=faculty_user.id, employee_id="FAC-1024", department_id=depts["CS"].id, designation="Associate Professor", office_room="AB-305", specialization="Artificial Intelligence & Multi-Agent Systems")
    f2 = Faculty(user_id=faculty2_user.id, employee_id="FAC-1088", department_id=depts["SE"].id, designation="Assistant Professor", office_room="SB-210", specialization="Software Architecture & Distributed Databases")
    f3 = Faculty(user_id=faculty3_user.id, employee_id="FAC-1132", department_id=depts["CS"].id, designation="Senior Lecturer", office_room="AB-118", specialization="Algorithms, Operating Systems & Networks")
    db.add_all([f1, f2, f3])
    db.flush()

    # 4. Courses
    courses_data = [
        ("CS301", "Data Structures & Algorithms", "CS", 4, 4, "CS201 Programming Fundamentals", "Trees, graphs, dynamic programming, greedy algorithms, hashing, and asymptotic complexity analysis."),
        ("CS308", "Database Systems", "CS", 3, 5, "CS301 Data Structures", "Relational algebra, SQL optimization, normalization, ACID transactions, indexing, and vector databases."),
        ("CS412", "Artificial Intelligence", "AI", 3, 6, "CS301 Data Structures, MT204 Probability", "Search strategies, knowledge representation, Bayesian inference, Markov decision processes, LLMs, and multi-agent systems."),
        ("SE305", "Software Design & Architecture", "SE", 3, 6, "SE201 Software Engineering", "Design patterns, clean architecture, microservices, API design, scalability, and quality attributes."),
        ("AI401", "Machine Learning", "AI", 3, 6, "MT204 Probability, MT201 Linear Algebra", "Supervised and unsupervised learning, regularization, neural networks, evaluation metrics, and bias-variance tradeoff."),
        ("CS402", "Operating Systems", "CS", 3, 6, "CS301 Data Structures", "Process scheduling, concurrency, deadlocks, virtual memory, paging, and distributed file systems."),
        ("EE201", "Digital Logic Design", "EE", 3, 3, "None", "Boolean algebra, combinational and sequential circuits, flip-flops, state machines, and Verilog basics."),
    ]
    courses: Dict[str, Course] = {}
    for code, title, dept_code, ch, sem, prereq, desc in courses_data:
        c = Course(code=code, title=title, department_id=depts[dept_code].id, credit_hours=ch, semester=sem, prerequisites=prereq, description=desc)
        db.add(c)
        db.flush()
        courses[code] = c

    # 5. Enrollments (Ayesha Khan in 5 active Fall-2026 courses)
    for c_code in ("CS412", "SE305", "AI401", "CS308", "CS402"):
        db.add(Enrollment(student_id=s1.id, course_id=courses[c_code].id, semester="Fall-2026", section="A", status="active"))
    for c_code in ("SE305", "CS308", "CS301"):
        db.add(Enrollment(student_id=s2.id, course_id=courses[c_code].id, semester="Fall-2026", section="B", status="active"))

    # 6. Classrooms
    rooms_data = [
        ("AB-101", "Academic Block A", 1, 60, "lecture", ["Projector", "Smart Board", "AC", "Audio System"]),
        ("AB-204", "Academic Block A", 2, 50, "lecture", ["Projector", "Whiteboard", "AC"]),
        ("CS-Lab-1", "Academic Block A", 3, 45, "lab", ["45 Workstations", "GPU Server Access", "Dual Projector", "High-Speed LAN"]),
        ("CS-Lab-2", "Innovation Center", 2, 40, "lab", ["40 Workstations", "Python/CUDA Env", "Smart Board"]),
        ("SB-302", "Academic Block B", 3, 55, "lecture", ["4K Display", "Conference Mic", "AC"]),
        ("EE-Lab-1", "Engineering Block C", 1, 35, "lab", ["Oscilloscopes", "FPGA Kits", "Logic Analyzers"]),
        ("AUD-1", "Central Wing", 1, 220, "auditorium", ["Stage Lighting", "Dual Projectors", "Recording System"]),
    ]
    rooms: Dict[str, Classroom] = {}
    for code, bldg, fl, cap, rtype, facs in rooms_data:
        r = Classroom(room_code=code, building=bldg, floor=fl, capacity=cap, room_type=rtype, facilities_json=facs, is_available=True)
        db.add(r)
        db.flush()
        rooms[code] = r

    # 7. Timetables (Includes 2 INTENTIONAL conflicts for conflict detection & optimization demos!)
    # Conflict 1 (Student Overlap): Monday 10:00-11:30 has BOTH CS412 (AB-204) and CS402 (SB-302) for Section A!
    # Conflict 2 (Room Double-Booking): Wednesday 11:30-13:00 has BOTH SE305 and CS308 in AB-101!
    tt_rows = [
        ("CS412", f1.id, "AB-204", "AI", "A", "Monday", "10:00", "11:30", "Lecture"),
        ("CS402", f3.id, "SB-302", "CS", "A", "Monday", "10:30", "12:00", "Lecture"),  # overlaps CS412 for student Ayesha!
        ("AI401", f1.id, "CS-Lab-2", "AI", "A", "Monday", "14:00", "16:00", "Lab"),
        ("SE305", f2.id, "SB-302", "SE", "A", "Tuesday", "09:00", "10:30", "Lecture"),
        ("CS308", f2.id, "AB-101", "CS", "A", "Tuesday", "11:00", "12:30", "Lecture"),
        ("CS412", f1.id, "CS-Lab-1", "AI", "A", "Wednesday", "09:00", "11:00", "Lab"),
        ("SE305", f2.id, "AB-101", "SE", "A", "Wednesday", "11:30", "13:00", "Lecture"),
        ("CS308", f3.id, "AB-101", "CS", "B", "Wednesday", "11:30", "13:00", "Lecture"),  # Room AB-101 double-booked!
        ("AI401", f1.id, "AB-204", "AI", "A", "Thursday", "10:00", "11:30", "Lecture"),
        ("CS402", f3.id, "AB-204", "CS", "A", "Thursday", "13:30", "15:00", "Lecture"),
        ("CS308", f2.id, "CS-Lab-1", "CS", "A", "Friday", "09:00", "11:00", "Lab"),
        ("CS301", f3.id, "AB-101", "CS", "B", "Thursday", "09:00", "10:30", "Lecture"),
        ("EE201", f3.id, "EE-Lab-1", "EE", "A", "Friday", "14:00", "16:00", "Lab"),
    ]
    for c_code, fac_id, room_code, dept_code, sec, day, st, et, stype in tt_rows:
        db.add(Timetable(
            course_id=courses[c_code].id,
            faculty_id=fac_id,
            classroom_id=rooms[room_code].id,
            department_id=depts[dept_code].id,
            section=sec,
            semester="Fall-2026",
            day_of_week=day,
            start_time=st,
            end_time=et,
            session_type=stype,
        ))

    # 8. PLOs & CLOs
    plos_data = [
        ("CS", "PLO-1", "Academic Knowledge", "Apply computing, mathematics, and algorithmic foundations to complex computing problems.", "Cognitive"),
        ("CS", "PLO-2", "Problem Analysis", "Identify, formulate, and analyze complex computing challenges using research literature.", "Cognitive"),
        ("CS", "PLO-3", "Design & Development", "Design and evaluate software/AI solutions meeting specified requirements and constraints.", "Psychomotor"),
        ("CS", "PLO-4", "Modern Tool Usage", "Select and apply modern engineering tools, frameworks, and cloud/AI infrastructure.", "Psychomotor"),
        ("AI", "PLO-1", "AI Foundations", "Apply probability, linear algebra, and search theory to intelligent system design.", "Cognitive"),
        ("AI", "PLO-2", "ML Modeling & Evaluation", "Build, validate, and optimize machine learning and multi-agent architectures ethically.", "Cognitive"),
        ("SE", "PLO-1", "Software Architecture", "Architect scalable, maintainable, secure software systems using industry standards.", "Cognitive"),
        ("SE", "PLO-2", "Quality & Governance", "Verify software correctness with automated testing, security controls, and human oversight.", "Affective"),
    ]
    for d_code, p_code, p_title, p_desc, dom in plos_data:
        db.add(PLO(department_id=depts[d_code].id, code=p_code, title=p_title, description=p_desc, domain=dom))

    clos_data = [
        ("CS412", "CLO-1", "Formulate real-world problems as state-space search and apply BFS, DFS, and A* heuristics.", "Apply", ["PLO-1"]),
        ("CS412", "CLO-2", "Analyze probabilistic reasoning using Bayes theorem, Bayesian networks, and MDPs.", "Analyze", ["PLO-1", "PLO-2"]),
        ("CS412", "CLO-3", "Design Retrieval-Augmented Generation (RAG) and LangGraph multi-agent orchestration workflows.", "Create", ["PLO-2"]),
        ("CS412", "CLO-4", "Evaluate AI agent safety, hallucination grounding, routing accuracy, and cost optimization.", "Evaluate", ["PLO-2"]),
        ("AI401", "CLO-1", "Differentiate supervised, unsupervised, and regularization techniques to mitigate overfitting.", "Understand", ["PLO-1"]),
        ("AI401", "CLO-2", "Evaluate classifiers using precision, recall, F1, ROC-AUC, and cross-validation.", "Evaluate", ["PLO-2"]),
        ("AI401", "CLO-3", "Implement gradient descent, decision trees, and neural network training pipelines.", "Apply", ["PLO-2"]),
        ("SE305", "CLO-1", "Apply SOLID principles and Gang-of-Four design patterns to enterprise systems.", "Apply", ["PLO-1"]),
        ("SE305", "CLO-2", "Design RESTful APIs, RBAC security layers, and modular microservice boundaries.", "Create", ["PLO-1", "PLO-2"]),
        ("CS308", "CLO-1", "Normalize relational schemas up to BCNF and write optimized SQL joins and indexes.", "Apply", ["PLO-1", "PLO-3"]),
        ("CS308", "CLO-2", "Explain ACID properties, isolation levels, concurrency control, and vector indexing.", "Understand", ["PLO-1"]),
        ("CS402", "CLO-1", "Analyze CPU scheduling algorithms, deadlock avoidance, and thread synchronization.", "Analyze", ["PLO-2"]),
        ("CS402", "CLO-2", "Evaluate paging, virtual memory replacement policies, and file-system throughput.", "Evaluate", ["PLO-1", "PLO-2"]),
    ]
    for c_code, clo_code, desc, bloom, mapped_plos in clos_data:
        db.add(CLO(course_id=courses[c_code].id, code=clo_code, description=desc, bloom_level=bloom, mapped_plo_codes_json=mapped_plos))

    # 9. Course Outlines
    outlines_data = [
        ("CS412", f1.id, 1, "Intelligent Agents & Environments", "PEAS, reflex vs utility agents, rationality", "Russell & Norvig Ch. 2", ["CLO-1"]),
        ("CS412", f1.id, 3, "Informed Search & Heuristics", "A*, admissible heuristics, minimax, alpha-beta pruning", "Russell & Norvig Ch. 3-5", ["CLO-1"]),
        ("CS412", f1.id, 6, "Bayesian Networks & Uncertainty", "Conditional independence, inference, MDPs, Bellman equation", "Russell & Norvig Ch. 13-17", ["CLO-2"]),
        ("CS412", f1.id, 10, "LLMs, Embeddings & RAG Systems", "Chunking, hybrid retrieval, grounding, citations", "UIT CS412 Lecture Pack", ["CLO-3"]),
        ("CS412", f1.id, 13, "Multi-Agent Orchestration & Optimization", "LangGraph state graphs, semantic caching, cost metrics", "UIT CS412 Lecture Pack", ["CLO-3", "CLO-4"]),
        ("AI401", f1.id, 2, "Linear Regression & Regularization", "Ridge, Lasso, bias-variance tradeoff", "ISLP Ch. 3 & 6", ["CLO-1"]),
        ("AI401", f1.id, 5, "Classification Metrics & Validation", "Confusion matrix, ROC-AUC, k-fold CV", "ISLP Ch. 4-5", ["CLO-2"]),
        ("SE305", f2.id, 4, "Architectural & Design Patterns", "Factory, Strategy, Observer, Repository, Clean Architecture", "Gamma et al.", ["CLO-1"]),
        ("CS308", f2.id, 4, "Normalization & Indexing", "1NF-BCNF, B+ trees, query plans", "Silberschatz Ch. 7 & 14", ["CLO-1"]),
        ("CS402", f3.id, 5, "Deadlocks & Synchronization", "Mutexes, semaphores, Banker's algorithm", "Silberschatz Ch. 6-8", ["CLO-1"]),
    ]
    for c_code, fac_id, wk, topic, sub, ref, c_clos in outlines_data:
        db.add(CourseOutline(course_id=courses[c_code].id, faculty_id=fac_id, week_number=wk, topic=topic, subtopics=sub, reading_material=ref, clo_codes_json=c_clos))

    # 10. Student Learning Progress & Initial Study Plan
    prog_data = [
        ("CS412", "Informed Search & A* Heuristics", "CLO-1", 84.0, 6, 5, False),
        ("CS412", "Bayesian Networks & MDPs", "CLO-2", 46.0, 5, 2, True),
        ("CS412", "RAG Chunking & Grounding", "CLO-3", 78.0, 4, 3, False),
        ("AI401", "Bias-Variance & Regularization", "CLO-1", 52.0, 4, 2, True),
        ("AI401", "ROC-AUC & Evaluation Metrics", "CLO-2", 81.0, 5, 4, False),
        ("SE305", "Design Patterns (Strategy/Factory)", "CLO-1", 88.0, 5, 5, False),
        ("CS308", "BCNF Normalization & Indexing", "CLO-1", 62.0, 4, 2, True),
        ("CS402", "Deadlock Avoidance (Banker's Algorithm)", "CLO-1", 49.0, 4, 2, True),
    ]
    for c_code, topic, clo_c, score, att, corr, weak in prog_data:
        db.add(StudentProgress(student_id=s1.id, course_id=courses[c_code].id, topic=topic, clo_code=clo_c, mastery_score=score, attempts_count=att, correct_count=corr, weak_flag=weak))

    db.add(QuizAttempt(
        student_id=s1.id,
        course_id=courses["CS412"].id,
        topic="Bayesian Networks & Search",
        questions_json=[{"id": 1, "question": "What makes a heuristic admissible in A*?", "correct": "A"}],
        answers_json={"1": "A"},
        score=3.0,
        total_marks=5.0,
        percentage=60.0,
        weak_topics_json=["Bayesian Networks & MDPs"],
        status="submitted",
    ))

    db.add(StudyPlan(
        student_id=s1.id,
        title="Midterm Recovery & Mastery Plan (Fall 2026)",
        goal="Raise all weak CLO topics above 75% mastery before midterm exams.",
        days_count=5,
        daily_hours=2.5,
        plan_json=[
            {"day": "Day 1", "focus_course": "CS412", "topic": "Bayesian Networks & Conditional Independence", "duration_hrs": 2.0, "activity": "Revise Week 6 notes + solve 3 inference problems"},
            {"day": "Day 2", "focus_course": "CS402", "topic": "Deadlocks & Banker's Algorithm", "duration_hrs": 2.0, "activity": "Trace safe-sequence examples + 5-question quiz"},
            {"day": "Day 3", "focus_course": "AI401", "topic": "Bias-Variance Tradeoff & L1/L2 Regularization", "duration_hrs": 2.5, "activity": "Compare Ridge vs Lasso + error curve sketch"},
            {"day": "Day 4", "focus_course": "CS308", "topic": "BCNF Normalization & B+ Tree Indexes", "duration_hrs": 2.0, "activity": "Decompose 3 schemas + EXPLAIN query analysis"},
            {"day": "Day 5", "focus_course": "CS412", "topic": "Mock Practice Quiz & Review", "duration_hrs": 2.5, "activity": "Timed comprehensive quiz on weak topics"},
        ],
        status="active",
    ))

    # 11. Sample Pending Exam for immediate Human-in-the-Loop approval demo
    sample_exam = Exam(
        course_id=courses["CS412"].id,
        created_by=faculty_user.id,
        title="CS412 Artificial Intelligence — Fall 2026 Midterm Paper",
        exam_type="Midterm",
        duration_minutes=90,
        total_marks=40,
        difficulty="Balanced",
        status="pending_review",
        questions_json={
            "mcqs": [
                {"id": "M1", "question": "Which property guarantees optimality of A* tree search?", "options": ["A) Completeness", "B) Admissibility (h(n) <= h*(n))", "C) Non-determinism", "D) Greedy branching"], "marks": 2, "clo": "CLO-1", "plo": "PLO-1", "bloom": "Understand"},
                {"id": "M2", "question": "In a RAG system, what is the primary benefit of chunk overlap?", "options": ["A) Reduces storage cost to zero", "B) Preserves cross-boundary semantic context", "C) Eliminates need for embeddings", "D) Replaces database indexing"], "marks": 2, "clo": "CLO-3", "plo": "PLO-2", "bloom": "Apply"},
                {"id": "M3", "question": "Which metric best reveals performance on highly imbalanced datasets?", "options": ["A) Raw accuracy", "B) F1-score / Precision-Recall AUC", "C) Training loss only", "D) Epoch count"], "marks": 2, "clo": "CLO-4", "plo": "PLO-2", "bloom": "Evaluate"},
                {"id": "M4", "question": "A Bayesian Network encodes joint probability distributions using:", "options": ["A) Undirected cycles", "B) A Directed Acyclic Graph (DAG)", "C) Hash tables only", "D) Stacks"], "marks": 2, "clo": "CLO-2", "plo": "PLO-1", "bloom": "Remember"},
                {"id": "M5", "question": "In LangGraph multi-agent routing, why avoid invoking unnecessary agents?", "options": ["A) To increase hallucinations", "B) To minimize latency, token cost, and error propagation", "C) To disable database access", "D) To bypass RBAC"], "marks": 2, "clo": "CLO-4", "plo": "PLO-2", "bloom": "Analyze"},
            ],
            "short_questions": [
                {"id": "S1", "question": "Differentiate between admissible and consistent heuristics in A* search with a brief example.", "marks": 5, "clo": "CLO-1", "plo": "PLO-1", "bloom": "Analyze"},
                {"id": "S2", "question": "Explain how semantic caching reduces LLM API cost while maintaining role-based data isolation.", "marks": 5, "clo": "CLO-4", "plo": "PLO-2", "bloom": "Evaluate"},
                {"id": "S3", "question": "List three advantages of combining keyword overlap with dense vector search (hybrid RAG).", "marks": 5, "clo": "CLO-3", "plo": "PLO-2", "bloom": "Apply"},
            ],
            "long_questions": [
                {"id": "L1", "question": "Design a multi-agent university assistant using LangGraph with a central orchestrator, RAG knowledge agent, and scheduling agent. Include state schema, routing criteria, citation grounding, and human-in-the-loop safety gates.", "marks": 15, "clo": "CLO-3", "plo": "PLO-2", "bloom": "Create"},
            ],
        },
        answer_key_json={
            "mcqs": {"M1": "B", "M2": "B", "M3": "B", "M4": "B", "M5": "B"},
            "short_questions": {
                "S1": "Admissible: h(n) never overestimates true cost h*(n). Consistent (monotonic): h(n) <= c(n,a,n') + h(n'). Consistency implies admissibility and avoids re-expanding nodes in graph search.",
                "S2": "Semantic cache stores embeddings of prior answers. Queries above cosine threshold skip agent execution, cutting tokens/latency. Role/user scoping prevents leaking personal schedules or faculty-only drafts.",
                "S3": "Captures exact course codes/acronyms, improves recall on rare proper nouns, and balances semantic similarity with lexical precision.",
            },
            "long_questions": {
                "L1": "Expect architecture diagram/text with TypedDict state, RBAC guardrail, minimal intent router, tool nodes (SQL + vector RAG), synthesizer with citations, and HITL interrupt/approval state before finalizing sensitive actions.",
            },
        },
        rubric_json=[
            {"question_id": "S1", "clo": "CLO-1", "total_marks": 5, "criteria": "2 pts definition of admissible; 2 pts consistency inequality; 1 pt valid example."},
            {"question_id": "S2", "clo": "CLO-4", "total_marks": 5, "criteria": "2 pts embedding similarity cache hit flow; 2 pts cost/latency impact; 1 pt scope isolation."},
            {"question_id": "S3", "clo": "CLO-3", "total_marks": 5, "criteria": "3 pts accurate hybrid advantages; 2 pts concrete university/course-code scenario."},
            {"question_id": "L1", "clo": "CLO-3", "total_marks": 15, "criteria": "4 pts state & routing design; 4 pts tool integration (SQL/RAG); 4 pts grounding/citations; 3 pts HITL approval & RBAC."},
        ],
        clo_coverage_json={"CLO-1": 7, "CLO-2": 2, "CLO-3": 22, "CLO-4": 9},
        source_refs_json=[{"title": "CS412 Artificial Intelligence Course Pack", "page": 1}, {"title": "UIT Academic Policies Handbook 2026", "page": 2}],
        review_notes="Generated by AI Exam Generation Agent. Awaiting Dr. Tariq Mahmood's review and final approval.",
    )
    db.add(sample_exam)
    db.flush()
    db.add(ApprovalLog(entity_type="exam", entity_id=sample_exam.id, action="submitted", actor_id=faculty_user.id, notes="Draft generated via AI Exam Agent and routed for faculty review."))
    db.commit()

    # 12. Ingest Official UIT University Documents (real PyMuPDF PDFs + Vector Indexing!)
    docs_to_seed = [
        {
            "title": "UIT University Student Handbook & Academic Policies 2026",
            "doc_type": "policy",
            "dept_id": depts["CS"].id,
            "course_id": None,
            "course_code": "",
            "access_level": "public",
            "pages": [
                (
                    "Attendance & Examination Policy:\n"
                    "All undergraduate and graduate students at UIT University must maintain a minimum of 75% attendance in each registered course "
                    "to remain eligible for the final examination. Medical exemptions require verified documentation submitted to the Academic Office within 5 working days. "
                    "Grading follows a 4.00 GPA scale: A (86-100%, 4.0), A- (82-85%, 3.67), B+ (78-81%, 3.33), B (74-77%, 3.0), B- (70-73%, 2.67), C+ (66-69%, 2.33), C (62-65%, 2.0), F (below 50%, 0.0)."
                ),
                (
                    "Academic Integrity, Drop/Add & Probation:\n"
                    "The add/drop window remains open during the first two weeks of every regular semester. Course withdrawal with a 'W' grade is permitted until Week 10. "
                    "Students whose CGPA drops below 2.00 are placed on academic probation and limited to 12 credit hours in the following semester. "
                    "Plagiarism, unauthorized AI exam generation access, or tampering with assessment drafts results in disciplinary review by the Examination Committee. "
                    "All generated examinations must receive documented faculty approval prior to finalization and distribution."
                ),
            ],
        },
        {
            "title": "UIT University Programs & Admissions Brochure 2026",
            "doc_type": "brochure",
            "dept_id": depts["AI"].id,
            "course_id": None,
            "course_code": "",
            "access_level": "public",
            "pages": [
                (
                    "About UIT University:\n"
                    "UIT University is a technology-focused higher education institution located in Karachi, Pakistan, offering accredited undergraduate and graduate programs "
                    "across Computer Science (CS), Software Engineering (SE), Artificial Intelligence (AI), Electrical Engineering (EE), and Management Sciences (MS). "
                    "Campus facilities include GPU-enabled AI labs (CS-Lab-2), Cisco/Systems labs (CS-Lab-1), Digital Logic & FPGA labs (EE-Lab-1), smart lecture halls (AB-101, AB-204, SB-302), and a 220-seat Auditorium (AUD-1)."
                ),
                (
                    "Admissions, Scholarships & Credit Requirements:\n"
                    "BS Computer Science, BS Software Engineering, and BS Artificial Intelligence require 130-136 credit hours over 8 semesters including a 6-credit Final Year Project (FYP). "
                    "Merit scholarships cover 25% to 100% of tuition fees for students achieving top entry test percentiles or maintaining a semester GPA above 3.75. "
                    "Need-based financial aid and installment plans are administered by the Student Financial Assistance Office in Academic Block A."
                ),
            ],
        },
        {
            "title": "CS412 Artificial Intelligence Course Pack & Syllabus",
            "doc_type": "course_material",
            "dept_id": depts["AI"].id,
            "course_id": courses["CS412"].id,
            "course_code": "CS412",
            "access_level": "student",
            "pages": [
                (
                    "Week 1-6: Search, Heuristics & Probabilistic Reasoning.\n"
                    "Informed search algorithms such as A* expand nodes minimizing f(n) = g(n) + h(n). A heuristic h(n) is admissible if it never overestimates the true remaining cost h*(n), "
                    "guaranteeing optimality for tree search. Consistency (monotonicity) requires h(n) <= c(n,a,n') + h(n'), ensuring optimal graph search without node re-expansion. "
                    "Bayesian Networks represent joint probability distributions concisely as Directed Acyclic Graphs (DAGs), exploiting conditional independence to simplify inference."
                ),
                (
                    "Week 10-14: Retrieval-Augmented Generation (RAG) & Multi-Agent AI.\n"
                    "RAG mitigates LLM hallucinations by retrieving verified document chunks before generation and attaching source citations. "
                    "Optimal RAG pipelines combine dense vector embeddings with keyword overlap (hybrid search), overlap-preserving chunking, score thresholding, and deduplication. "
                    "LangGraph enables stateful multi-agent orchestration with central intent routing, RBAC guardrails, semantic caching, and human-in-the-loop approval checkpoints."
                ),
            ],
        },
        {
            "title": "AI401 Machine Learning Evaluation & Regularization Guide",
            "doc_type": "course_material",
            "dept_id": depts["AI"].id,
            "course_id": courses["AI401"].id,
            "course_code": "AI401",
            "access_level": "student",
            "pages": [
                (
                    "Bias-Variance Tradeoff & Regularization:\n"
                    "High bias leads to underfitting while high variance causes overfitting to training noise. "
                    "Ridge regression (L2 penalty) shrinks weights smoothly toward zero, while Lasso (L1 penalty) drives weak feature weights exactly to zero, performing automatic feature selection. "
                    "For imbalanced classification tasks, prefer Precision, Recall, F1-score, and ROC-AUC over raw accuracy. Use k-fold cross-validation to estimate generalization error reliably."
                ),
            ],
        },
    ]

    for spec in docs_to_seed:
        fname, fbytes = _build_doc_bytes(spec["title"], spec["pages"])
        ingest_document_bytes(
            db,
            title=spec["title"],
            filename=fname,
            content=fbytes,
            doc_type=spec["doc_type"],
            department_id=spec["dept_id"],
            course_id=spec["course_id"],
            course_code=spec["course_code"],
            uploaded_by=admin_user.id,
            access_level=spec["access_level"],
            skip_if_duplicate=True,
        )

    return {"status": 1, "departments": len(depts), "courses": len(courses), "documents": len(docs_to_seed)}
