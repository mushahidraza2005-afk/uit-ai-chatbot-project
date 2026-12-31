"""Compact 3-Tool Folder-Navigator Toolbelt for the UIT AI Agent.

Instead of binding 9+ verbose tool schemas (~1,700 tokens per turn) or dumping
scraped pages into the prompt, the agent navigates the organized UIT Knowledge
Folder Tree using just 3 fast, role-scoped tools (~400 schema tokens total):
  1. browse_knowledge(path)      — list a folder or read a specific virtual/disk path
  2. search_knowledge(folder, q) — fast scoped search inside a folder (or all allowed)
  3. run_uit_action(action, arg) — active actions (conflicts, free rooms, study, exams)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.models import Course
from app.services.exam_service import generate_exam_draft
from app.services.knowledge_tree import (
    browse_knowledge_path,
    search_knowledge_folder,
    search_uit_public_web,
)
from app.services.scheduling_service import (
    detect_conflicts,
    find_available_rooms,
    get_all_timetables,
    get_faculty_timetable,
    get_student_timetable,
    suggest_optimized_schedule,
)
from app.services.study_service import (
    build_study_plan,
    explain_topic,
    generate_practice_quiz,
    get_performance_summary,
)

FACULTY_PORTAL_TERMS = (
    "faculty portal",
    "teacher portal",
    "instructor portal",
    "faculty dashboard",
    "faculty login",
    "mark attendance",
    "upload grades",
    "submit grades",
    "grade entry",
)


@dataclass
class ToolExecutionContext:
    """Per-request collector populated as the agent navigates folders and runs actions."""

    db: Session
    user_id: int
    user_role: str
    user_context: Dict[str, Any]
    optimized: bool = True
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    citations: List[Dict[str, Any]] = field(default_factory=list)
    rag_hits: List[Dict[str, Any]] = field(default_factory=list)
    sql_tables_hit: set[str] = field(default_factory=set)
    sql_records_count: int = 0
    matched_course_codes: set[str] = field(default_factory=set)
    agents_invoked: set[str] = field(default_factory=set)
    rbac_blocked: bool = False
    status_callback: Optional[Callable[[str, str], None]] = None

    def emit(self, stage: str, detail: str) -> None:
        if self.status_callback:
            try:
                self.status_callback(stage, detail)
            except Exception:
                pass

    def record_tool(self, agent: str, tool: str, args: Dict[str, Any], result_count: int) -> None:
        self.agents_invoked.add(agent)
        self.tool_calls.append({
            "agent": agent,
            "tool": tool,
            "args": args,
            "result_count": result_count,
        })


def _compact_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False)


class BrowseKnowledgeInput(BaseModel):
    path: str = Field(
        description=(
            "Folder or file path in the UIT Knowledge Tree, e.g. 'profile/me', "
            "'academics/departments', 'academics/departments/CS', 'academics/faculty', "
            "'academics/courses/next_semester', 'academics/courses/CS412', "
            "'academics/timetables/mine', 'admissions_and_fees/fee_structure', "
            "'policies_and_campus/uit_university_policies', 'portals/student_portal'."
        )
    )


class SearchKnowledgeInput(BaseModel):
    folder: str = Field(
        default="",
        description=(
            "Target folder to scope local search (e.g. 'academics', 'research_and_labs', "
            "'admissions_and_fees', 'policies_and_campus', 'portals/student_portal'). Leave empty to search all allowed folders."
        ),
    )
    query: str = Field(description="Concise keywords to find inside the local folder.")


class WebSearchInput(BaseModel):
    query: str = Field(
        description="Public UIT University query to search live on the web (e.g. a faculty name like 'Amir Khan', 'Sir Anzar Alam', MERL chip news, events, or public UIT info not found in local folders)."
    )


class ActionInput(BaseModel):
    action: str = Field(
        description=(
            "Action name: 'check_conflicts', 'find_free_rooms', 'weak_topics', "
            "'study_plan', 'practice_quiz', 'explain_topic'"
            ", or (faculty/admin only) 'generate_exam'."
        )
    )
    target: str = Field(
        default="",
        description="Optional argument: day/time like 'Wednesday 11:30-13:00', course code like 'CS412', or topic name.",
    )


def build_agent_tools(ctx: ToolExecutionContext) -> List[StructuredTool]:
    """Build the compact 3-tool Folder-Navigator toolbelt for this user's role."""
    db = ctx.db

    def _browse_knowledge(path: str) -> str:
        ctx.emit("folder", f"Exploring folder: {path}")
        res = browse_knowledge_path(
            db,
            user_id=ctx.user_id,
            user_role=ctx.user_role,
            user_context=ctx.user_context,
            path=path,
        )
        if res.get("rbac_restricted"):
            ctx.rbac_blocked = True
        for t in res.get("tables_hit") or []:
            ctx.sql_tables_hit.add(t)
        for code in res.get("matched_course_codes") or []:
            ctx.matched_course_codes.add(code)
        cites = res.pop("citations", [])
        res.pop("tables_hit", None)
        res.pop("matched_course_codes", None)
        rec_count = int(res.pop("records_count", 0))
        ctx.citations.extend(cites)
        ctx.sql_records_count += rec_count
        agent_tag = "scheduling" if "timetable" in path.lower() else "knowledge"
        ctx.record_tool(agent_tag, "browse_knowledge", {"path": path}, rec_count)
        return _compact_json(res)

    def _search_knowledge(folder: str = "", query: str = "") -> str:
        target_label = folder or "all UIT folders"
        ctx.emit("search", f"Searching {target_label} for \"{query[:60]}\"")
        ql = (query or "").lower()
        fl = (folder or "").lower()
        if ctx.user_role == "student" and (
            "faculty_portal" in fl or any(term in ql for term in FACULTY_PORTAL_TERMS)
        ):
            ctx.rbac_blocked = True
            ctx.record_tool("knowledge", "search_knowledge", {"folder": folder, "query": query[:100], "rbac": "blocked"}, 0)
            return _compact_json({
                "rbac_restricted": True,
                "message": "Access restricted: Students cannot access UIT Faculty Portal workflows or faculty-only folders.",
            })

        res = search_knowledge_folder(
            db,
            user_role=ctx.user_role,
            folder=folder,
            query=query,
            top_k=4,
            status_callback=ctx.status_callback,
        )
        if res.get("rbac_restricted"):
            ctx.rbac_blocked = True
        for t in res.get("tables_hit") or []:
            ctx.sql_tables_hit.add(t)
        ctx.citations.extend(res.pop("citations", []))
        ctx.rag_hits.extend(res.pop("rag_hits", []))
        res.pop("tables_hit", None)
        rec_count = int(res.pop("records_count", 0))
        ctx.sql_records_count += rec_count
        ctx.record_tool("knowledge", "search_knowledge", {"folder": folder or "/", "query": query[:100]}, rec_count)
        return _compact_json(res)

    def _search_uit_web(query: str) -> str:
        ql = (query or "").lower()
        if ctx.user_role == "student" and any(term in ql for term in FACULTY_PORTAL_TERMS):
            ctx.rbac_blocked = True
            ctx.record_tool("knowledge", "search_uit_web", {"query": query[:100], "rbac": "blocked"}, 0)
            return _compact_json({
                "rbac_restricted": True,
                "message": "Access restricted: Students cannot search Faculty Portal workflows.",
            })
        ctx.emit("web", f"Searching live UIT web for \"{query[:60]}\"")
        web_results = search_uit_public_web(query, max_results=5, status_callback=ctx.status_callback)
        for wr in web_results:
            ctx.citations.append({
                "title": wr["title"],
                "page": 1,
                "doc_type": "web_search",
                "source_url": wr["url"],
                "score": 0.85,
                "snippet": wr["snippet"][:180],
            })
        if web_results:
            ctx.sql_tables_hit.add("scraped_pages")
            ctx.sql_records_count += len(web_results)
        ctx.record_tool("knowledge", "search_uit_web", {"query": query[:100]}, len(web_results))
        return _compact_json({"results": web_results})

    def _run_uit_action(action: str, target: str = "") -> str:
        act = (action or "").strip().lower()
        arg = (target or "").strip()
        ctx.emit("action", f"Running UIT tool: {act}" + (f" ({arg[:40]})" if arg else ""))

        if act == "generate_exam":
            if ctx.user_role not in ("faculty", "admin"):
                ctx.rbac_blocked = True
                ctx.record_tool("exam_generation", "run_uit_action", {"action": act, "rbac": "blocked"}, 0)
                return _compact_json({"rbac_restricted": True, "message": "Exam generation is restricted to Faculty and Admin."})
            courses = db.query(Course).all()
            chosen = next((c for c in courses if c.code.upper() in arg.upper()), None) or next((c for c in courses if c.code == "CS412"), courses[0] if courses else None)
            if not chosen:
                return _compact_json({"error": "No courses found in database."})
            etype = "Final" if "final" in arg.lower() else "Quiz" if "quiz" in arg.lower() else "Midterm"
            exam = generate_exam_draft(
                db,
                course_id=chosen.id,
                creator_id=ctx.user_id,
                exam_type=etype,
                difficulty="Balanced",
                mcq_count=5,
                short_count=3,
                long_count=1,
                duration_minutes=90 if etype != "Quiz" else 30,
            )
            ctx.sql_tables_hit.add("courses")
            ctx.sql_records_count += 1
            ctx.record_tool("exam_generation", "run_uit_action", {"action": act, "course": chosen.code}, exam.total_marks)
            return _compact_json({"exam_id": exam.id, "title": exam.title, "total_marks": exam.total_marks, "status": exam.status, "clo_coverage": exam.clo_coverage_json})

        if act == "check_conflicts":
            scope = (
                get_student_timetable(db, ctx.user_id)
                if ctx.user_role == "student"
                else get_faculty_timetable(db, ctx.user_id)
                if ctx.user_role == "faculty"
                else get_all_timetables(db)
            )
            conflicts = detect_conflicts(db, scope if scope else get_all_timetables(db))
            suggestions = suggest_optimized_schedule(db, user_role=ctx.user_role, user_id=ctx.user_id)
            ctx.sql_tables_hit.add("timetables")
            ctx.sql_records_count += max(len(conflicts), 1)
            ctx.record_tool("scheduling", "run_uit_action", {"action": act}, len(conflicts))
            return _compact_json({"conflicts": conflicts[:8], "suggestions": suggestions[:5]})

        if act == "find_free_rooms":
            day = next((d for d in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday") if d.lower() in arg.lower()), "Wednesday")
            rtype = "lab" if "lab" in arg.lower() else None
            rooms = find_available_rooms(db, day=day, start_time="11:30", end_time="13:00", room_type=rtype)
            ctx.sql_tables_hit.add("classrooms")
            ctx.sql_records_count += max(len(rooms), 1)
            ctx.record_tool("scheduling", "run_uit_action", {"action": act, "day": day}, len(rooms))
            return _compact_json({"day": day, "window": "11:30-13:00", "available_rooms": rooms[:10]})

        if act == "weak_topics":
            summary = get_performance_summary(db, ctx.user_id)
            ctx.sql_tables_hit.add("student_progress")
            ctx.sql_records_count += 1
            ctx.record_tool("study_coach", "run_uit_action", {"action": act}, len(summary.get("weak_topics") or []))
            return _compact_json(summary)

        if act == "study_plan":
            plan = build_study_plan(db, user_id=ctx.user_id, days=5, daily_hours=2.5)
            ctx.sql_tables_hit.add("student_progress")
            ctx.sql_records_count += 1
            ctx.record_tool("study_coach", "run_uit_action", {"action": act}, len(plan.get("plan") or []))
            return _compact_json(plan)

        if act == "explain_topic":
            exp = explain_topic(db, topic=arg or "Informed Search")
            ctx.citations.extend(exp.get("citations") or [])
            ctx.sql_tables_hit.add("courses")
            ctx.sql_records_count += 1
            ctx.record_tool("study_coach", "run_uit_action", {"action": act, "topic": arg}, 1)
            return _compact_json({"explanation": exp["explanation"]})

        if act == "practice_quiz":
            courses = db.query(Course).all()
            chosen = next((c for c in courses if c.code.lower() in arg.lower()), None) or next((c for c in courses if c.code == "CS412"), courses[0] if courses else None)
            if not chosen:
                return _compact_json({"error": "No courses found for practice quiz."})
            quiz = generate_practice_quiz(db, user_id=ctx.user_id, course_id=chosen.id, num_questions=3)
            ctx.sql_tables_hit.add("student_progress")
            ctx.sql_records_count += len(quiz["questions"])
            ctx.record_tool("study_coach", "run_uit_action", {"action": act, "course": chosen.code}, len(quiz["questions"]))
            return _compact_json({"course": chosen.code, "questions": quiz["questions"]})

        return _compact_json({"error": f"Unknown action '{act}'."})

    action_desc = (
        "Run an active UIT tool: 'check_conflicts', 'find_free_rooms', 'weak_topics', 'study_plan', 'practice_quiz', 'explain_topic'"
        + (", or 'generate_exam' (faculty/admin)" if ctx.user_role in ("faculty", "admin") else "")
        + "."
    )

    return [
        StructuredTool.from_function(
            func=_browse_knowledge,
            name="browse_knowledge",
            description="Open a specific folder or file in the local UIT Knowledge Tree (profile/me, academics/..., research_and_labs, admissions_and_fees, policies_and_campus, portals/student_portal).",
            args_schema=BrowseKnowledgeInput,
        ),
        StructuredTool.from_function(
            func=_search_knowledge,
            name="search_knowledge",
            description="Search inside local UIT folders & ChromaDB RAG. Returns `exact_match_found`: if false or results don't match the exact person/topic, IMMEDIATELY call `search_uit_web`!",
            args_schema=SearchKnowledgeInput,
        ),
        StructuredTool.from_function(
            func=_search_uit_web,
            name="search_uit_web",
            description="Search the live public web (including uitu.edu.pk & LinkedIn) for ANY public UIT University faculty member, lab (e.g. MERL), event, or info not found in local folders. Automatically reads & caches official uitu.edu.pk pages!",
            args_schema=WebSearchInput,
        ),
        StructuredTool.from_function(
            func=_run_uit_action,
            name="run_uit_action",
            description=action_desc,
            args_schema=ActionInput,
        ),
    ]
