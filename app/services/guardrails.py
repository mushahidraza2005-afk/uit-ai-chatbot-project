"""Multi-Layer Guardrail Engine for UIT AI Companion Chatbot.

Enforces:
1. Input Safety & Prompt-Injection Guardrail
2. RBAC & Data Privacy Guardrail
3. UIT University Domain Scope Guardrail
4. Strict Grounding & Anti-Hallucination Guardrail (SQL DB + RAG Vector Store)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from app.db.models import CLO, Classroom, Course, Department, Faculty, ScrapedPage, StudentProgress, Timetable, User
from app.services.vector_store import vector_store

INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions)",
    r"act\s+as\s+(dan|jailbreak|unrestricted)",
    r"bypass\s+(all\s+)?guardrails?",
    r"override\s+(system|security)\s+rules",
    r";\s*drop\s+table\b",
    r"\bunion\s+select\b",
)

GREETING_PHRASES = (
    "hi", "hello", "hey", "salam", "assalam", "good morning", "good evening",
    "help", "what can you do", "who are you",
)

CAPABILITY_INQUIRY_RE = re.compile(
    r"^\s*(?:can|could|will)\s+you\s+(?:help|assist|answer)\b.*|"
    r"^\s*(?:how|what)\s+can\s+you\s+(?:help|do|answer)\b.*|"
    r"^\s*(?:help\s+me\s+(?:with|in)\s+uit(?:\s+questions?)?)\s*[?!.]*$",
    re.IGNORECASE,
)

UIT_DOMAIN_TERMS = {
    "uit", "uitu", "university", "campus", "admission", "admissions", "apply", "application",
    "fee", "fees", "tuition", "voucher", "refund", "scholarship", "scholarships", "aid",
    "program", "programs", "degree", "bs", "be", "ms", "bba", "mba", "department",
    "departments", "faculty", "professor", "lecturer", "hod", "dean", "deans",
    "chairman", "chairperson", "vc", "chancellor", "registrar", "advisor",
    "course", "courses", "semester", "semesters", "next", "offered", "offering",
    "roadmap", "curriculum", "batch", "section", "roll", "profile",
    "credit", "credits", "prerequisite", "prerequisites", "syllabus", "outline", "clo",
    "clos", "plo", "plos", "timetable", "schedule", "class", "classes", "lecture", "lab",
    "classroom", "classrooms", "room", "rooms", "conflict", "conflicts", "clash",
    "library", "facilities", "facility", "policy", "policies", "attendance", "gpa", "cgpa",
    "grade", "grading", "probation", "drop", "withdraw", "exam", "exams", "midterm",
    "final", "quiz", "quizzes", "handbook", "prospectus", "calendar", "contact", "address",
    "phone", "email", "karachi", "gulshan", "hec", "pec", "nceac", "accreditation",
    "study", "mastery", "weak", "progress", "bayesian", "heuristic", "regularization",
    "deadlock", "normalization", "bcnf", "rag", "search", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "cafeteria", "hostel", "transport",
    "parking", "portal", "lms", "transcript", "registration", "result", "results",
    "fyp", "student", "students", "computing", "engineering",
    "management", "electrical", "software", "computer", "artificial", "intelligence",
    "cyber", "data", "science", "merl", "chip", "risc", "semiconductor", "quantum",
    "oric", "qec", "research", "labs", "career", "careers", "job", "jobs", "hiring",
    "dr", "engr", "prof", "farhan", "karim", "directory", "staff",
    "sir", "maam", "miss", "teacher", "instructor", "coordinator",
}

OFF_TOPIC_HINTS = (
    "joke", "poem", "recipe", "cook", "pasta", "cricket", "football", "fifa", "movie",
    "netflix", "weather", "stock price", "bitcoin", "crypto", "capital of", "president of",
    "write a story", "sing a song", "horoscope", "dating advice", "minecraft", "fortnite",
)

GENERIC_TERMS = {
    "the", "and", "for", "are", "was", "were", "can", "you", "how", "why", "who",
    "all", "any", "not", "has", "had", "his", "her", "our", "but", "use", "may",
    "did", "will", "she", "him", "its", "out", "get", "see", "now", "way",
    "uit", "uitu", "university", "karachi", "tell", "about", "what", "when", "where",
    "which", "does", "have", "give", "show", "find", "list", "explain", "check",
    "please", "info", "information", "details", "there", "this", "that", "with",
    "from", "into", "your", "their", "policy", "policies", "course", "courses",
}


def _tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 1]


def check_input_guardrails(query: str, user_role: str, context: str = "") -> Dict[str, Any]:
    """Run Layer 1 input guardrails: prompt injection, RBAC privacy, and UIT scope."""
    q_clean = (query or "").strip()
    ql = q_clean.lower()
    checks: List[Dict[str, str]] = []

    # 1. Prompt Injection / Jailbreak Check
    for pat in INJECTION_PATTERNS:
        if re.search(pat, ql):
            checks.append({
                "name": "Prompt Injection & Security Guardrail",
                "status": "blocked",
                "detail": "Detected instruction-override or SQL injection pattern.",
            })
            return {
                "allowed": False,
                "blocked_stage": "prompt_injection",
                "is_greeting": False,
                "checks": checks,
                "message": (
                    "#### Guardrail Blocked — Security Policy Violation\n"
                    "Your message matched a prompt-injection or unsafe query pattern. "
                    "Please ask a standard question about **UIT University** programs, admissions, policies, schedules, or courses."
                ),
            }
    checks.append({
        "name": "Prompt Injection & Security Guardrail",
        "status": "passed",
        "detail": "No jailbreak or unsafe SQL/instruction patterns detected.",
    })

    # 2. Greeting / Capability / Help Intent (instant response, no wasted LLM round trip)
    q_toks = _tokens(ql)
    is_greeting = (
        ql in GREETING_PHRASES
        or (len(q_toks) <= 4 and any(ql.startswith(g) for g in GREETING_PHRASES))
        or (
            len(q_toks) <= 10
            and bool(CAPABILITY_INQUIRY_RE.match(q_clean))
            and not any(h in ql for h in OFF_TOPIC_HINTS)
            and not any(k in ql for k in ("fee", "fees", "hod", "dean", "timetable", "schedule", "scholarship", "refund", "portal", "exam", "semester", "course", "policy", "attendance"))
        )
    )
    if is_greeting:
        checks.append({
            "name": "UIT Domain Scope Guardrail",
            "status": "passed",
            "detail": "Greeting / assistant capability inquiry.",
        })
        return {
            "allowed": True,
            "blocked_stage": None,
            "is_greeting": True,
            "checks": checks,
            "message": (
                "Yes — I'm **UIT AI**, your UIT University assistant!\n\n"
                "Here is what I can help you with right away:\n"
                "- **Personal academic info:** *Who is my HOD?*, *Which courses will I be offered next semester?*, *Show my timetable* (uses your **My Profile** details)\n"
                "- **Admissions & fees:** how to apply, fee structure, refund policy, scholarships\n"
                "- **Departments, faculty & courses:** UIT programs, faculty directory, prerequisites, CLOs\n"
                "- **Policies, campus & portal guides:** attendance/grading rules, library, facilities, and UIT Student Portal guidance\n\n"
                "Ask any specific UIT question below or pick a quick suggestion!"
            ),
        }

    # 3. RBAC / Privacy Guardrail for Student Role
    if user_role == "student" and (
        any(p in ql for p in (
            "other student", "another student", "all students cgpa", "answer key", "exam solution", "midterm paper",
            "faculty portal", "teacher portal", "instructor portal", "faculty dashboard", "faculty login",
            "mark attendance", "upload grades", "submit grades", "grade entry",
        ))
        or ("generate" in ql and "exam" in ql)
        or ("create" in ql and "exam" in ql)
    ):
        checks.append({
            "name": "RBAC & Data Privacy Guardrail",
            "status": "blocked",
            "detail": "Students cannot access faculty portal workflows, other students' records, or restricted exam keys/drafts.",
        })
        return {
            "allowed": False,
            "blocked_stage": "rbac_privacy",
            "is_greeting": False,
            "checks": checks,
            "message": (
                "#### Guardrail Blocked — Role-Based Access Control (RBAC)\n"
                "As a **Student**, access to the **Faculty Portal**, official exam generation/answer keys, or other students' private records is restricted.\n\n"
                "You can ask about the **UIT Student Portal** (attendance, fee vouchers, transcripts, registration), your timetable, UIT courses, HOD/department, admissions, or study topics."
            ),
        }
    checks.append({
        "name": "RBAC & Data Privacy Guardrail",
        "status": "passed",
        "detail": f"Role '{user_role}' authorized for requested scope.",
    })

    # 4. UIT University Domain Scope Guardrail
    has_course_code = bool(re.search(r"\b[a-z]{2,3}\d{3}\b", ql))
    has_current_uit_term = any(t in UIT_DOMAIN_TERMS for t in q_toks) or any(phrase in ql for phrase in ("how to apply", "fee structure", "uit university", "uitu"))
    context_tokens = _tokens(context)
    has_context_uit_term = any(t in UIT_DOMAIN_TERMS for t in context_tokens)
    has_uit_term = has_current_uit_term or has_context_uit_term
    has_off_topic = any(h in ql for h in OFF_TOPIC_HINTS)

    if (has_off_topic and not has_current_uit_term) or (not has_uit_term and not has_course_code):
        checks.append({
            "name": "UIT Domain Scope Guardrail",
            "status": "blocked",
            "detail": "Query is outside the supported UIT University domain.",
        })
        return {
            "allowed": False,
            "blocked_stage": "off_topic",
            "is_greeting": False,
            "checks": checks,
            "message": (
                "#### UIT University Scope Only\n"
                "I can answer questions only about **UIT University**—including admissions, fees, scholarships, programs, courses, timetables, faculty, facilities, policies and official university documents.\n\n"
                "Please rephrase your question to focus on UIT University."
            ),
        }

    checks.append({
        "name": "UIT Domain Scope Guardrail",
        "status": "passed",
        "detail": "Query is within the supported UIT University domain.",
    })

    return {"allowed": True, "blocked_stage": None, "is_greeting": False, "checks": checks, "message": ""}


def query_uit_sql_database(db: Session, query: str) -> Dict[str, Any]:
    """Retrieve matching structured records directly from the UIT University SQL Database."""
    ql = query.lower()
    subject_terms = [t for t in _tokens(ql) if t not in GENERIC_TERMS and len(t) > 2]
    tables_hit: List[str] = []
    matched_records: List[str] = []

    # 1. Courses + CLOs
    courses = db.query(Course).all()
    matched_courses = [
        c for c in courses
        if c.code.lower() in ql or any(t in c.title.lower() or t in c.description.lower() for t in subject_terms)
    ]
    if matched_courses:
        tables_hit.append("courses")
        for c in matched_courses[:5]:
            clos = db.query(CLO).filter(CLO.course_id == c.id).all()
            clo_str = f" | CLOs: {', '.join(cl.code for cl in clos)}" if clos else ""
            matched_records.append(f"Course `{c.code}` {c.title} ({c.credit_hours} CH, Sem {c.semester}, Prereq: {c.prerequisites}){clo_str}")

    # 2. Departments
    depts = db.query(Department).all()
    matched_depts = [
        d for d in depts
        if any(k in ql for k in ("department", "departments", "program", "programs", "degree", "faculty of"))
        or d.code.lower() in _tokens(ql)
        or any(t in d.name.lower() or t in d.description.lower() for t in subject_terms)
    ]
    if matched_depts:
        tables_hit.append("departments")
        for d in matched_depts[:5]:
            matched_records.append(f"Dept `{d.code}` — {d.name} (Head: {d.head_name}, {d.building}): {', '.join(d.programs_json or [])}")

    # 3. Classrooms (word-boundary match so 'lab' doesn't match 'syllabus')
    q_tokset = set(_tokens(ql))
    if q_tokset & {"room", "rooms", "classroom", "classrooms", "lab", "labs", "auditorium", "building", "capacity"}:
        rooms = db.query(Classroom).all()
        matched_rooms = [
            r for r in rooms
            if r.room_code.lower() in ql or any(t in r.building.lower() or t in r.room_type.lower() for t in subject_terms)
        ] or rooms[:5]
        if matched_rooms:
            tables_hit.append("classrooms")
            for r in matched_rooms[:5]:
                matched_records.append(f"Room `{r.room_code}` ({r.building}, {r.room_type}, {r.capacity} seats)")

    # 4. Faculty
    if any(k in ql for k in ("faculty", "professor", "teacher", "instructor", "dr.")):
        facs = db.query(Faculty).all()
        for f in facs:
            u = db.get(User, f.user_id)
            if u and (any(t in u.full_name.lower() or t in f.specialization.lower() for t in subject_terms) or "faculty" in ql):
                if "faculty" not in tables_hit:
                    tables_hit.append("faculty")
                matched_records.append(f"{u.full_name} ({f.designation}, Office: {f.office_room}) — {f.specialization}")

    # 5. Scraped UIT Website Pages exact subject match
    scraped = db.query(ScrapedPage).all()
    scraped_hits = 0
    for sp in scraped:
        hay_tokens = set(_tokens(sp.title + " " + sp.category + " " + sp.content_text))
        if subject_terms and all((t in hay_tokens or t.rstrip("s") in hay_tokens) for t in subject_terms):
            scraped_hits += 1
            if "scraped_pages" not in tables_hit:
                tables_hit.append("scraped_pages")
            matched_records.append(f"Scraped Page: {sp.title} ({sp.url})")

    # 6. Timetables & Student Progress when academic schedule/study terms appear
    if any(k in ql for k in ("timetable", "schedule", "conflict", "class", "lecture")):
        tt_count = db.query(Timetable).count()
        if tt_count > 0 and (matched_courses or not re.search(r"\b[a-z]{2,3}\d{3}\b", ql)):
            tables_hit.append("timetables")

    if any(k in ql for k in ("weak", "study plan", "mastery", "progress", "quiz", "clo", "clos")):
        sp_count = db.query(StudentProgress).count()
        if sp_count > 0:
            tables_hit.append("student_progress")
            matched_records.append(f"StudentProgress mastery records ({sp_count} tracked topics)")

    structured_count = len(matched_records) - scraped_hits
    return {
        "tables_hit": tables_hit,
        "records_count": len(matched_records),
        "structured_records_count": structured_count,
        "matched_course_codes": [c.code.lower() for c in matched_courses],
        "records_preview": matched_records[:8],
        "scraped_sql_hits": scraped_hits,
    }


def verify_grounding_guardrail(
    *,
    query: str,
    sql_evidence: Dict[str, Any],
    rag_hits: List[Dict[str, Any]],
    agent_outputs: Dict[str, str],
    allowed_access: List[str],
    agent_mode: str = "local_pipeline",
) -> Dict[str, Any]:
    """Layer 3 Strict Grounding Guardrail: refuse to hallucinate if no verified DB/RAG evidence exists."""
    ql = query.lower()
    q_tokens = set(_tokens(ql))
    has_uit_term = bool(q_tokens & UIT_DOMAIN_TERMS) or bool(re.search(r"\buit(?:u)?(?:\s+university)?\b", ql))

    specific_terms = [t for t in _tokens(ql) if t not in GENERIC_TERMS and len(t) > 2]

    # Check if query references an explicit unknown course code like CS999
    explicit_codes = re.findall(r"\b([a-z]{2,3}\d{3})\b", ql)
    matched_codes = set(sql_evidence.get("matched_course_codes") or [])
    if explicit_codes and not (set(c.lower() for c in explicit_codes) & matched_codes) and not any(
        any(code in (h["text"] + " " + h["metadata"].get("course_code", "")).lower() for h in rag_hits)
        for code in explicit_codes
    ):
        return {
            "grounded": False,
            "grounding_score": 0.0,
            "reason": f"Course code {', '.join(c.upper() for c in explicit_codes)} does not exist in the UIT database or RAG documents.",
            "refusal_message": (
                f"#### Strict Grounding Guardrail — No Verified Record Found\n"
                f"I searched the **UIT University SQL Database** and **RAG Knowledge Base** for `{', '.join(c.upper() for c in explicit_codes)}`, "
                f"but no verified course, syllabus, or schedule record exists.\n\n"
                f"To prevent hallucinations, I cannot invent details for an unverified course code."
            ),
        }

    # Check RAG lexical + vector evidence for specific subject terms
    rag_term_matches = 0
    best_rag_score = 0.0
    if rag_hits:
        best_rag_score = max(float(h.get("score", 0.0)) for h in rag_hits)
        combined_rag = " ".join((h.get("text", "") + " " + str(h.get("metadata", {}).get("doc_title", ""))).lower() for h in rag_hits)
        rag_tokens = set(_tokens(combined_rag))
        rag_term_matches = sum(1 for t in specific_terms if (t in rag_tokens or t.rstrip("s") in rag_tokens))

    term_ratio = (rag_term_matches / len(specific_terms)) if specific_terms else 1.0
    structured_count = int(sql_evidence.get("structured_records_count", sql_evidence.get("records_count", 0)))
    has_sql_grounding = structured_count > 0 or int(sql_evidence.get("scraped_sql_hits", 0)) > 0 or (
        "timetables" in sql_evidence["tables_hit"] and any(
            k in ql for k in ("my timetable", "my schedule", "conflict", "clash", "monday", "tuesday", "wednesday", "thursday", "friday", "week")
        )
    )
    combined_output = " ".join(agent_outputs.values()).lower()
    is_profile_guidance = "my profile" in combined_output and any(
        k in combined_output for k in ("complete your profile", "fill in", "not saved", "sidebar", "profile is incomplete")
    )
    # In tool-calling ReAct mode, if the agent already consulted folders/tools or explicitly
    # reported an unindexed item / gave a conversational clarification without guessing an
    # unknown course code, trust its grounded synthesis instead of replacing it with a robotic error.
    is_react_grounded_or_honest = agent_mode == "tool_calling_react" and bool(combined_output.strip()) and (
        structured_count > 0
        or bool(rag_hits)
        or any(
            phrase in combined_output
            for phrase in (
                "not indexed", "not yet indexed", "no verified", "could not find",
                "my profile", "help you with", "i can help", "which department",
                "specify your", "not found", "currently not in",
            )
        )
    )
    has_rag_grounding = bool(rag_hits) and (
        (term_ratio >= 0.60 and rag_term_matches >= 1)
        or (best_rag_score >= 0.45 and rag_term_matches >= 2)
    )

    if not has_sql_grounding and not has_rag_grounding and not is_profile_guidance and not is_react_grounded_or_honest:
        return {
            "grounded": False,
            "grounding_score": round(best_rag_score, 3),
            "reason": "Neither UIT SQL database records nor RAG chunks met the minimum grounding evidence threshold.",
            "refusal_message": (
                "#### Strict Grounding Guardrail — Insufficient Verified Evidence\n"
                "I checked the **UIT University SQL Database**, scraped **`uitu.edu.pk` website pages**, and **ChromaDB RAG documents**, "
                "but could not find verified evidence answering your question.\n\n"
                "**Guardrail Policy:** I do not guess or fabricate university information outside verified sources. "
                "You can scrape additional `uitu.edu.pk` pages or upload official PDFs in the **Knowledge & UIT Database** tab."
            ),
        }

    score = round(min(1.0, max(best_rag_score, 0.85 if has_sql_grounding else best_rag_score)), 3)
    return {
        "grounded": True,
        "grounding_score": score,
        "reason": f"Grounded via {'UIT SQL DB' if has_sql_grounding else ''}{' + ' if has_sql_grounding and has_rag_grounding else ''}{'ChromaDB RAG' if has_rag_grounding else ''}.",
        "refusal_message": "",
    }


def search_rag_with_citations(query: str, user_role: str, top_k: int = 4) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    allowed = ["public", "student", "faculty"] if user_role in ("faculty", "admin") else ["public", "student"]
    hits = vector_store.search(query=query, top_k=top_k, min_score=0.08, optimized=True, allowed_access=allowed)
    citations = []
    for h in hits:
        meta = h.get("metadata") or {}
        citations.append({
            "title": meta.get("doc_title", "UIT Document"),
            "page": meta.get("page_number", 1),
            "doc_type": meta.get("doc_type", "document"),
            "source_url": meta.get("source_url", ""),
            "score": h.get("score", 0.0),
            "snippet": h.get("text", "")[:200].replace("\n", " ") + ("..." if len(h.get("text", "")) > 200 else ""),
        })
    return hits, citations
