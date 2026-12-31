"""Agent 1: UIT Scheduling Agent.

Handles student/faculty timetables, conflict detection, classroom availability,
and optimized schedule suggestions using real SQL queries.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from sqlalchemy.orm import Session

from app.agents.context import build_contextual_query
from app.core.llm import llm_service
from app.services.scheduling_service import (
    detect_conflicts,
    find_available_rooms,
    get_all_timetables,
    get_faculty_timetable,
    get_student_timetable,
    list_classrooms,
    suggest_optimized_schedule,
)

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]


def _extract_day(query: str) -> str | None:
    ql = query.lower()
    for d in DAYS:
        if d in ql:
            return d.capitalize()
    return None


def _extract_time_range(query: str) -> tuple[str, str] | None:
    matches = re.findall(r"\b(\d{1,2}:\d{2})\b", query)
    if len(matches) >= 2:
        s = matches[0].zfill(5)
        e = matches[1].zfill(5)
        return s, e
    return None


def run_scheduling_agent(
    db: Session,
    query: str,
    user_id: int,
    user_role: str,
    optimized: bool = True,
    history: List[Dict[str, str]] | None = None,
) -> Dict[str, Any]:
    history = history or []
    contextual_query = build_contextual_query(query, history)
    ql = query.lower()
    tool_calls: List[Dict[str, Any]] = []
    sections: List[str] = []

    day_filter = _extract_day(query) or _extract_day(contextual_query)
    time_range = _extract_time_range(query) or _extract_time_range(contextual_query)

    # 1. Room availability lookup
    if any(k in ql for k in ("available room", "free room", "available classroom", "free classroom", "find room", "empty room")):
        day = day_filter or "Wednesday"
        start_t, end_t = time_range or ("11:30", "13:00")
        rtype = "lab" if "lab" in ql else None
        free_rooms = find_available_rooms(db, day=day, start_time=start_t, end_time=end_t, room_type=rtype)
        tool_calls.append({
            "agent": "scheduling",
            "tool": "find_available_rooms",
            "args": {"day": day, "start": start_t, "end": end_t, "room_type": rtype},
            "result_count": len(free_rooms),
        })
        if free_rooms:
            lines = [f"- **{r['room_code']}** ({r['building']}, Floor {r['floor']}, {r['room_type']}, cap {r['capacity']})" for r in free_rooms]
            sections.append(f"#### Available Classrooms — {day} ({start_t}–{end_t})\n" + "\n".join(lines))
        else:
            sections.append(f"No free classrooms matched {day} {start_t}–{end_t}.")

    # 2. General classroom info
    elif "classroom" in ql or ("room" in ql and not any(k in ql for k in ("conflict", "timetable", "schedule", "class"))):
        rooms = list_classrooms(db)
        tool_calls.append({"agent": "scheduling", "tool": "list_classrooms", "args": {}, "result_count": len(rooms)})
        lines = [f"- **{r['room_code']}** — {r['building']} ({r['room_type']}, {r['capacity']} seats): {', '.join(r['facilities'][:3])}" for r in rooms]
        sections.append("#### UIT University Classrooms & Labs\n" + "\n".join(lines))

    # 3. Timetable retrieval (role-scoped)
    if any(k in ql for k in ("timetable", "schedule", "class", "lecture", "today", "week", "monday", "tuesday", "wednesday", "thursday", "friday")):
        if user_role == "student":
            items = get_student_timetable(db, user_id)
            tool_name = "get_student_timetable"
        elif user_role == "faculty":
            items = get_faculty_timetable(db, user_id)
            tool_name = "get_faculty_timetable"
        else:
            items = get_all_timetables(db, day=day_filter)
            tool_name = "get_all_timetables"

        if day_filter:
            items = [i for i in items if i["day_of_week"].lower() == day_filter.lower()]
        tool_calls.append({"agent": "scheduling", "tool": tool_name, "args": {"day": day_filter}, "result_count": len(items)})

        if items:
            rows = [
                f"- **{i['day_of_week']} {i['start_time']}–{i['end_time']}** | `{i['course_code']}` {i['course_title']} ({i['session_type']}) — Room **{i['room_code']}** | {i['faculty_name']}"
                for i in items[:10]
            ]
            label = f"{day_filter} Schedule" if day_filter else "Your Weekly Timetable"
            sections.append(f"#### {label}\n" + "\n".join(rows))
        elif not sections:
            sections.append("No matching classes were found for the selected filter.")

    # 4. Conflict detection & optimization suggestions
    if any(k in ql for k in ("conflict", "clash", "overlap", "optim", "reschedule", "double")):
        scope = (
            get_student_timetable(db, user_id)
            if user_role == "student"
            else get_faculty_timetable(db, user_id)
            if user_role == "faculty"
            else get_all_timetables(db)
        )
        conflicts = detect_conflicts(db, scope if scope else get_all_timetables(db))
        if not conflicts and user_role != "student":
            conflicts = detect_conflicts(db, get_all_timetables(db))
        tool_calls.append({"agent": "scheduling", "tool": "detect_schedule_conflicts", "args": {"role": user_role}, "result_count": len(conflicts)})

        if conflicts:
            clines = [f"- **[{c['severity'].upper()}] {c['type'].replace('_', ' ').title()}:** {c['description']}" for c in conflicts]
            sections.append("#### Detected Timetable Conflicts\n" + "\n".join(clines))

        suggestions = suggest_optimized_schedule(db, user_role=user_role, user_id=user_id)
        tool_calls.append({"agent": "scheduling", "tool": "suggest_optimized_schedule", "args": {}, "result_count": len(suggestions)})
        if suggestions:
            slines = [f"- **{s['move_course']}** (Sec {s['section']}): move from *{s['from']}* → **{s['to']}**. _{s['reason']}_" for s in suggestions]
            sections.append("#### Optimized Schedule Recommendations\n" + "\n".join(slines))
        elif not conflicts:
            sections.append("No timetable conflicts were detected in your active schedule.")

    if not sections:
        items = get_student_timetable(db, user_id) if user_role == "student" else get_faculty_timetable(db, user_id) if user_role == "faculty" else get_all_timetables(db)
        tool_calls.append({"agent": "scheduling", "tool": "get_timetable_overview", "args": {}, "result_count": len(items)})
        rows = [f"- **{i['day_of_week']} {i['start_time']}–{i['end_time']}** | `{i['course_code']}` — {i['room_code']}" for i in items[:6]]
        sections.append("#### Active Schedule Overview\n" + ("\n".join(rows) or "No classes assigned yet."))

    fallback = "\n\n".join(sections)
    sys_prompt = (
        "You are the UIT Scheduling Agent. Be concise, accurate, and strictly cite the timetable tool results."
        if optimized
        else "You are the UIT Scheduling Agent for UIT University. Provide a comprehensive, verbose explanation of every single policy, campus building, scheduling principle, and timetable detail returned."
    )
    res = llm_service.generate(
        sys_prompt,
        f"User role: {user_role}\nCurrent query: {query}\n\nVerified Tool Output:\n{fallback}",
        fallback,
        db=db,
        history=history,
    )
    return {
        "agent": "scheduling",
        "output": res.content,
        "tool_calls": tool_calls,
        "citations": [],
        "rag_chunks": 0,
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "estimated_cost_usd": res.estimated_cost_usd,
    }
