"""Hierarchical Folder & Subfolder Knowledge Tree for UIT AI Agent.

Organizes scraped UIT pages, uploaded documents, portal guides, and live SQL
academic data into clean, role-scoped folders so the agent can navigate directly
to the right folder/file instead of dumping all university text into the prompt.

Folder layout (virtual + filesystem under backend/data/uit_knowledge/):
  profile/
    me                                (authenticated user's saved profile)
  academics/
    departments/                      (CS, SE, AI, EE, MS — HOD, Dean, programs)
    faculty/                          (faculty directory + scraped faculty/leadership)
    courses/                          (by dept & semester, next_semester, details)
    timetables/                       (mine, rooms)
  admissions_and_fees/                (admissions, fee_structure, fee_refund_policy, scholarships)
  policies_and_campus/                (policies, campus_facilities, library, faqs, contact, about)
  portals/
    student_portal/                   (student & up: attendance, fees, transcripts, LMS)
    faculty_portal/                   (faculty/admin ONLY — hidden & blocked for students)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.models import CLO, Course, CourseOutline, Department, Faculty, ScrapedPage, User
from app.services.scheduling_service import (
    get_all_timetables,
    get_faculty_timetable,
    get_student_timetable,
    list_classrooms,
)
from app.services.vector_store import vector_store

KNOWLEDGE_ROOT = Path(__file__).resolve().parents[2] / "data" / "uit_knowledge"

FOLDER_SPECS: Dict[str, Dict[str, Any]] = {
    "profile": {
        "description": "Logged-in user's academic/faculty profile (department, semester, real HOD, real Dean).",
        "access": ("student", "faculty", "admin"),
    },
    "academics/faculty_of_computing_sciences": {
        "description": "FCS (Dean: Dr. Kashif Mehmood) → department_of_computer_science/ (Chairperson: Dr. Muhammad Wasim, BSCS/BSSE/BSAI/BSDS/BSCS-Cyber/MSCS + faculty/).",
        "access": ("student", "faculty", "admin"),
    },
    "academics/faculty_of_engineering_and_technology": {
        "description": "FET (Acting Dean: Engr. Dr. S. Talha Ahsan) → department_of_electrical_engineering/ (Dr. Muhammad Faisal Khan) & department_of_engineering_technology/ (Engr. Dr. Jawwad Ahmad) + faculty/.",
        "access": ("student", "faculty", "admin"),
    },
    "academics/faculty_of_management_and_social_sciences": {
        "description": "FMSS (Dean: Dr. Waqar Ahmed) → department_of_management_science/ (BBA/BSAF) & department_of_social_sciences/ (Dr. Muhammad Farhan Bukhari) + faculty/.",
        "access": ("student", "faculty", "admin"),
    },
    "academics/courses": {
        "description": "Courses by department/semester, next_semester offerings, prerequisites, CLOs, outlines.",
        "access": ("student", "faculty", "admin"),
    },
    "academics/timetables": {
        "description": "User's weekly class/teaching timetable, schedule conflicts, classrooms & labs.",
        "access": ("student", "faculty", "admin"),
    },
    "research_and_labs": {
        "description": "UIT research labs & innovation: MERL (chip design), Post-Quantum Lab, ORIC, projects.",
        "access": ("student", "faculty", "admin"),
    },
    "admissions_and_fees": {
        "description": "Admissions (how to apply), fee structure, fee refund policy, scholarships.",
        "access": ("student", "faculty", "admin"),
    },
    "policies_and_campus": {
        "description": "UIT academic policies (attendance, GPA, grading), library, facilities, careers, societies, FAQs, contact, about.",
        "access": ("student", "faculty", "admin"),
    },
    "portals/student_portal": {
        "description": "UIT Student Portal guide (attendance, fee vouchers, transcripts, LMS, registration).",
        "access": ("student", "faculty", "admin"),
    },
    "portals/faculty_portal": {
        "description": "UIT Faculty Portal guide (faculty attendance marking, grade submission, course admin).",
        "access": ("faculty", "admin"),
    },
}

REAL_UIT_DEPARTMENTS: List[Tuple[str, str, str, str, str, str, List[str]]] = [
    (
        "CS",
        "Department of Computer Science",
        "Dr. Muhammad Wasim",
        "Dr. Kashif Mehmood",
        "Faculty of Computing Sciences (FCS)",
        "Offers undergraduate and graduate computing programs in Computer Science, Software Engineering, AI, Data Science, and Cyber Security.",
        ["BS Computer Science", "BS Software Engineering", "BS Artificial Intelligence", "BS Data Science", "BS Cyber Security", "MS Computer Science"],
    ),
    (
        "EE",
        "Department of Electrical Engineering",
        "Dr. Muhammad Faisal Khan",
        "Engr. Dr. S. Talha Ahsan",
        "Faculty of Engineering and Technology (FET)",
        "PEC-accredited engineering programs in Computer Systems, Electronic, Power, Telecommunication, and Computer Networks & Security.",
        ["BE Computer Systems", "BE Electrical (Electronic)", "BE Electrical (Power)", "BS Computer Networks and Security", "MS Electrical Engineering", "MS Communication and Network Engineering"],
    ),
    (
        "ET",
        "Department of Engineering Technology",
        "Engr. Dr. Jawwad Ahmad",
        "Engr. Dr. S. Talha Ahsan",
        "Faculty of Engineering and Technology (FET)",
        "NTC-approved applied Bachelor of Engineering Technology programs in Computer, Software, and Electronics.",
        ["BE Technology (Computer)", "BE Technology (Software)", "BE Technology (Electronics)"],
    ),
    (
        "MS",
        "Department of Management Sciences",
        "Dr. Waqar Ahmed",
        "Dr. Waqar Ahmed",
        "Faculty of Management and Social Sciences (FMSS)",
        "Integrates business administration, accounting, finance, analytics, and emerging technologies.",
        ["BBA (Business Administration)", "BS Accounting and Finance"],
    ),
    (
        "SS",
        "Department of Social Sciences",
        "Dr. Muhammad Farhan Bukhari",
        "Dr. Waqar Ahmed",
        "Faculty of Management and Social Sciences (FMSS)",
        "Humanities, English language education, communication, and social sciences.",
        ["Bachelor of Social Sciences"],
    ),
]

CATEGORY_TO_FOLDER: Dict[str, str] = {
    "admissions": "admissions_and_fees",
    "fees": "admissions_and_fees",
    "scholarships": "admissions_and_fees",
    "departments": "academics/departments",
    "programs": "academics/programs",
    "faculty": "academics/faculty",
    "leadership": "academics/faculty",
    "research": "research_and_labs",
    "labs": "research_and_labs",
    "merl": "research_and_labs",
    "policies": "policies_and_campus",
    "campus": "policies_and_campus",
    "careers": "policies_and_campus",
    "faqs": "policies_and_campus",
    "contact": "policies_and_campus",
    "about": "policies_and_campus",
    "student_portal": "portals/student_portal",
    "faculty_portal": "portals/faculty_portal",
}


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")
    return slug[:64] or "entry"


def ensure_knowledge_folders() -> None:
    """Create the physical UIT nested organizational folder hierarchy on disk if missing."""
    for folder in (
        "academics/faculty_of_computing_sciences/department_of_computer_science/faculty",
        "academics/faculty_of_engineering_and_technology/department_of_electrical_engineering/faculty",
        "academics/faculty_of_engineering_and_technology/department_of_engineering_technology/faculty",
        "academics/faculty_of_management_and_social_sciences/department_of_management_science/faculty",
        "academics/faculty_of_management_and_social_sciences/department_of_social_sciences/faculty",
        "academics/courses",
        "research_and_labs",
        "admissions_and_fees",
        "policies_and_campus",
        "portals/student_portal",
        "portals/faculty_portal",
    ):
        (KNOWLEDGE_ROOT / folder).mkdir(parents=True, exist_ok=True)


def _classify_faculty_folder(text: str) -> str:
    """Route an individual faculty profile markdown file into its exact UIT department faculty/ subfolder."""
    head = "\n".join(text.splitlines()[:25]).lower()
    if any(k in head for k in ("engineering technology", "bet ", "b.e. technology")):
        return "academics/faculty_of_engineering_and_technology/department_of_engineering_technology/faculty"
    if any(k in head for k in ("electrical engineering", "electronics", "telecommunication", "power systems", "computer systems engineering", "embedded", "merl")):
        return "academics/faculty_of_engineering_and_technology/department_of_electrical_engineering/faculty"
    if any(k in head for k in ("social sciences", "english", "islamic", "pakistan studies", "humanities", "mathematics")):
        return "academics/faculty_of_management_and_social_sciences/department_of_social_sciences/faculty"
    if any(k in head for k in ("management science", "business administration", "bba", "accounting", "finance", "marketing", "economics")):
        return "academics/faculty_of_management_and_social_sciences/department_of_management_science/faculty"
    return "academics/faculty_of_computing_sciences/department_of_computer_science/faculty"


def organize_academic_hierarchy() -> Dict[str, int]:
    """Migrate flat academics/{departments,programs,faculty} files into the true nested UIT org tree."""
    import shutil

    ensure_knowledge_folders()
    moved = 0

    # 1. Place official Faculty & Department overview / faculty_list pages in their exact nested folders
    dept_route_map = {
        "faculty_of_computing_sciences.md": "academics/faculty_of_computing_sciences/overview.md",
        "department_of_computer_science.md": "academics/faculty_of_computing_sciences/department_of_computer_science/overview.md",
        "faculty_of_department_of_computing_sciences.md": "academics/faculty_of_computing_sciences/department_of_computer_science/faculty_list.md",
        "faculty_of_engineering_and_technology.md": "academics/faculty_of_engineering_and_technology/overview.md",
        "department_of_electrical_engineering.md": "academics/faculty_of_engineering_and_technology/department_of_electrical_engineering/overview.md",
        "department_of_engineering_technology.md": "academics/faculty_of_engineering_and_technology/department_of_engineering_technology/overview.md",
        "faculty_of_department_of_engineering_technology.md": "academics/faculty_of_engineering_and_technology/department_of_engineering_technology/faculty_list.md",
        "faculty_of_management_and_social_sciences.md": "academics/faculty_of_management_and_social_sciences/overview.md",
        "department_of_management_science.md": "academics/faculty_of_management_and_social_sciences/department_of_management_science/overview.md",
        "department_of_social_sciences.md": "academics/faculty_of_management_and_social_sciences/department_of_social_sciences/overview.md",
    }
    flat_depts = KNOWLEDGE_ROOT / "academics" / "departments"
    if flat_depts.exists():
        for src in list(flat_depts.glob("*.md")):
            dest_rel = dept_route_map.get(src.name)
            if dest_rel:
                dest = KNOWLEDGE_ROOT / dest_rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                src.unlink(missing_ok=True)
                moved += 1
        if not any(flat_depts.iterdir()):
            try:
                flat_depts.rmdir()
            except OSError:
                pass

    # Clean duplicate flat academics/programs copies that mirror the exact same faculty/dept pages
    flat_progs = KNOWLEDGE_ROOT / "academics" / "programs"
    if flat_progs.exists():
        for src in list(flat_progs.glob("*.md")):
            if src.name in dept_route_map:
                src.unlink(missing_ok=True)
        if not any(flat_progs.iterdir()):
            try:
                flat_progs.rmdir()
            except OSError:
                pass

    # 2. Classify every individual faculty profile into its exact department's faculty/ subfolder
    flat_fac = KNOWLEDGE_ROOT / "academics" / "faculty"
    if flat_fac.exists():
        for src in list(flat_fac.glob("*.md")):
            text = src.read_text(encoding="utf-8", errors="ignore")
            target_folder = _classify_faculty_folder(text)
            dest = KNOWLEDGE_ROOT / target_folder / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
            moved += 1
        if not any(flat_fac.iterdir()):
            try:
                flat_fac.rmdir()
            except OSError:
                pass

    return {"organized_files": moved}


def write_knowledge_file(folder: str, slug: str, title: str, content: str, source_url: str = "") -> Path:
    """Write or update a clean markdown file inside a UIT knowledge folder."""
    ensure_knowledge_folders()
    clean_folder = folder.strip("/\\")
    target_dir = KNOWLEDGE_ROOT / clean_folder
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = target_dir / f"{_slugify(slug)}.md"
    header = f"# {title}\n"
    if source_url:
        header += f"Source: {source_url}\n"
    header += "\n"
    file_path.write_text(header + content.strip() + "\n", encoding="utf-8")
    return file_path


def sync_scraped_pages_to_folders(db: Session) -> int:
    """Mirror all ScrapedPage rows into organized markdown files under data/uit_knowledge/."""
    ensure_knowledge_folders()
    pages = db.query(ScrapedPage).all()
    count = 0
    for sp in pages:
        folder = CATEGORY_TO_FOLDER.get((sp.category or "").lower(), "policies_and_campus")
        write_knowledge_file(
            folder=folder,
            slug=sp.title,
            title=sp.title,
            content=sp.content_text,
            source_url=sp.url,
        )
        count += 1
    return count


def ensure_default_departments(db: Session) -> int:
    """Sync the 5 real official UIT University departments, Deans, and Chairpersons from uitu.edu.pk."""
    updated = 0
    for code, name, head, dean, bldg, desc, progs in REAL_UIT_DEPARTMENTS:
        existing = db.query(Department).filter(func.upper(Department.code) == code).first()
        if existing:
            existing.name = name
            existing.head_name = head
            existing.dean_name = dean
            existing.building = bldg
            existing.description = desc
            existing.programs_json = progs
            updated += 1
        else:
            db.add(Department(
                code=code, name=name, head_name=head, dean_name=dean,
                building=bldg, description=desc, programs_json=progs,
            ))
            updated += 1

    # Also update any legacy SE/AI rows (from demo seed) to real FCS Dean & Chairperson
    for legacy_code in ("SE", "AI"):
        legacy = db.query(Department).filter(func.upper(Department.code) == legacy_code).first()
        if legacy:
            legacy.head_name = "Dr. Muhammad Wasim"
            legacy.dean_name = "Dr. Kashif Mehmood"
            legacy.building = "Faculty of Computing Sciences (FCS)"

    db.commit()
    return updated


def _list_folder_files(folder: str) -> List[str]:
    target = KNOWLEDGE_ROOT / folder
    if not target.exists() or not target.is_dir():
        return []
    direct = sorted(p.stem for p in target.glob("*.md"))
    if direct:
        return direct
    # For nested faculty folders, show immediate subfolders + file counts
    subs = []
    for sub in sorted(p for p in target.iterdir() if p.is_dir()):
        cnt = sum(1 for _ in sub.rglob("*.md"))
        subs.append(f"{sub.name}/({cnt})")
    return subs


def _is_path_allowed(path: str, user_role: str) -> bool:
    norm = path.strip("/").lower()
    if user_role == "student" and (
        norm.startswith("portals/faculty_portal")
        or norm.startswith("study_and_exams/exams")
    ):
        return False
    return True


def get_folder_map_prompt(user_role: str) -> str:
    """Return a tiny, token-efficient map of UIT knowledge folders visible to this role."""
    ensure_knowledge_folders()
    lines: List[str] = []
    for folder, spec in FOLDER_SPECS.items():
        if user_role not in spec["access"]:
            continue
        files = _list_folder_files(folder)
        if files:
            preview = ", ".join(files[:8])
            if len(files) > 8:
                preview += f" (+{len(files) - 8} more)"
            lines.append(f"- {folder}/ [{preview}] — {spec['description']}")
        else:
            lines.append(f"- {folder}/ — {spec['description']}")
    return "\n".join(lines)


def _read_markdown_file(file_path: Path, max_chars: int = 2400) -> Tuple[str, str]:
    raw = file_path.read_text(encoding="utf-8", errors="ignore")
    source_url = ""
    for line in raw.splitlines()[:4]:
        if line.lower().startswith("source:"):
            source_url = line.split(":", 1)[1].strip()
            break
    return raw[:max_chars], source_url


def browse_knowledge_path(
    db: Session,
    *,
    user_id: int,
    user_role: str,
    user_context: Dict[str, Any],
    path: str,
) -> Dict[str, Any]:
    """Navigate a folder or read a specific virtual/disk path in the UIT Knowledge Tree."""
    ensure_knowledge_folders()
    clean = (path or "").strip().strip("/").replace("\\", "/")
    norm = clean.lower()

    if not _is_path_allowed(norm, user_role):
        return {
            "rbac_restricted": True,
            "path": clean,
            "message": "Access restricted: Students cannot browse Faculty Portal or instructor-only folders.",
            "citations": [],
            "tables_hit": [],
        }

    # Root directory listing
    if not norm or norm in (".", "root"):
        visible = [
            {"folder": f, "files": _list_folder_files(f), "description": s["description"]}
            for f, s in FOLDER_SPECS.items()
            if user_role in s["access"]
        ]
        return {"path": "/", "folders": visible, "citations": [], "tables_hit": []}

    # 1. User profile folder
    if norm in ("profile", "profile/me"):
        return {
            "path": "profile/me",
            "profile": user_context,
            "citations": [],
            "tables_hit": ["users"],
            "records_count": 1,
        }

    # 2. Departments folder (list all or read a specific department code like academics/departments/CS)
    if norm == "academics/departments" or norm.startswith("academics/departments/"):
        sub = clean.split("/", 2)[2].strip() if norm.count("/") >= 2 else ""
        # Check physical markdown file first if it matches a scraped department/faculty page
        if sub:
            disk_file = KNOWLEDGE_ROOT / "academics/departments" / f"{_slugify(sub)}.md"
            if disk_file.exists():
                text, src_url = _read_markdown_file(disk_file)
                cites = [{"title": f"UIT Knowledge: {sub}", "page": 1, "doc_type": "uit_website", "source_url": src_url, "score": 0.9, "snippet": text[:180]}]
                return {"path": clean, "content": text, "source_url": src_url, "citations": cites, "tables_hit": ["scraped_pages"], "records_count": 1}

        depts = db.query(Department).order_by(Department.code).all()
        target_code = sub.upper() if sub else (user_context.get("department_code") or "").upper()
        matched = [d for d in depts if d.code.upper() == target_code or (sub and sub.lower() in d.name.lower())] if sub else depts
        if not matched:
            matched = depts
        return {
            "path": clean,
            "user_department": user_context.get("department_code", ""),
            "departments": [
                {
                    "code": d.code,
                    "name": d.name,
                    "hod": d.head_name or "Not recorded",
                    "dean": d.dean_name or "Not recorded",
                    "building": d.building,
                    "programs": d.programs_json or [],
                    "description": d.description,
                }
                for d in matched
            ],
            "files": _list_folder_files("academics/departments"),
            "citations": [],
            "tables_hit": ["departments"],
            "records_count": len(matched),
        }

    # 3. Faculty folder
    if norm == "academics/faculty" or norm.startswith("academics/faculty/"):
        sub = clean.split("/", 2)[2].strip() if norm.count("/") >= 2 else ""
        if sub:
            disk_file = KNOWLEDGE_ROOT / "academics/faculty" / f"{_slugify(sub)}.md"
            if disk_file.exists():
                text, src_url = _read_markdown_file(disk_file)
                cites = [{"title": f"UIT Faculty: {sub}", "page": 1, "doc_type": "uit_website", "source_url": src_url, "score": 0.9, "snippet": text[:180]}]
                return {"path": clean, "content": text, "source_url": src_url, "citations": cites, "tables_hit": ["scraped_pages"], "records_count": 1}

        rows = (
            db.query(Faculty, User, Department)
            .join(User, User.id == Faculty.user_id)
            .join(Department, Department.id == Faculty.department_id)
            .all()
        )
        if sub:
            sl = sub.lower()
            rows = [r for r in rows if sl in r[1].full_name.lower() or sl == r[2].code.lower() or sl in r[0].specialization.lower()]
        return {
            "path": clean,
            "faculty_directory": [
                {
                    "name": u.full_name,
                    "designation": f.designation,
                    "department": d.code,
                    "office_room": f.office_room,
                    "specialization": f.specialization,
                }
                for f, u, d in rows[:15]
            ],
            "files": _list_folder_files("academics/faculty"),
            "citations": [],
            "tables_hit": ["faculty"] if rows else [],
            "records_count": len(rows),
        }

    # 4. Courses folder (academics/courses, academics/courses/next_semester, academics/courses/CS412, academics/courses/CS/7)
    if norm == "academics/courses" or norm.startswith("academics/courses/"):
        sub = clean.split("/", 2)[2].strip() if norm.count("/") >= 2 else ""
        sub_l = sub.lower()
        dept_code = (user_context.get("department_code") or "").upper()

        if sub_l in ("next_semester", "next"):
            if user_context.get("role") != "student" or not user_context.get("semester"):
                return {
                    "path": clean,
                    "status": "profile_incomplete",
                    "message": "Your department and current semester are not saved yet. Open My Profile in the sidebar to save them.",
                    "citations": [],
                    "tables_hit": ["users"],
                    "records_count": 1,
                }
            curr_sem = int(user_context["semester"])
            if curr_sem >= 8:
                return {
                    "path": clean,
                    "status": "final_semester",
                    "message": "You are currently in Semester 8 (the final semester of a standard 4-year program).",
                    "citations": [],
                    "tables_hit": ["students"],
                    "records_count": 1,
                }
            target_sem = curr_sem + 1
            rows = (
                db.query(Course, Department)
                .join(Department, Department.id == Course.department_id)
                .filter(func.upper(Department.code) == dept_code, Course.semester == target_sem)
                .order_by(Course.code)
                .all()
            )
            return {
                "path": clean,
                "department_code": dept_code,
                "current_semester": curr_sem,
                "next_semester": target_sem,
                "courses": [
                    {"code": c.code, "title": c.title, "credit_hours": c.credit_hours, "prerequisites": c.prerequisites, "description": c.description}
                    for c, _ in rows
                ],
                "citations": [],
                "tables_hit": ["courses"],
                "records_count": max(len(rows), 1),
            }

        # Specific course code lookup (e.g. academics/courses/CS412)
        if re.fullmatch(r"[a-z]{2,3}\d{3}", sub_l):
            c = db.query(Course).filter(func.lower(Course.code) == sub_l).first()
            if not c:
                return {"path": clean, "course": None, "message": f"No course `{sub.upper()}` found in UIT catalog.", "citations": [], "tables_hit": [], "records_count": 0}
            clos = db.query(CLO).filter(CLO.course_id == c.id).order_by(CLO.code).all()
            outlines = db.query(CourseOutline).filter(CourseOutline.course_id == c.id).order_by(CourseOutline.week_number).limit(8).all()
            dept = db.get(Department, c.department_id)
            return {
                "path": clean,
                "course": {
                    "code": c.code,
                    "title": c.title,
                    "department": dept.code if dept else "",
                    "credit_hours": c.credit_hours,
                    "semester": c.semester,
                    "prerequisites": c.prerequisites,
                    "description": c.description,
                    "clos": [{"code": cl.code, "bloom": cl.bloom_level, "description": cl.description} for cl in clos],
                    "outline": [{"week": o.week_number, "topic": o.topic} for o in outlines],
                },
                "matched_course_codes": [c.code.lower()],
                "citations": [],
                "tables_hit": ["courses"],
                "records_count": 1,
            }

        # General course list (optionally filtered by dept code)
        q = db.query(Course, Department).join(Department, Department.id == Course.department_id)
        if sub and len(sub) <= 4:
            q = q.filter(func.upper(Department.code) == sub.upper())
        rows = q.order_by(Course.semester, Course.code).limit(20).all()
        return {
            "path": clean,
            "courses": [
                {"code": c.code, "title": c.title, "department": d.code, "semester": c.semester, "credit_hours": c.credit_hours, "prerequisites": c.prerequisites}
                for c, d in rows
            ],
            "citations": [],
            "tables_hit": ["courses"],
            "records_count": len(rows),
        }

    # 5. Timetables & classrooms folder
    if norm == "academics/timetables" or norm.startswith("academics/timetables/"):
        sub = clean.split("/", 2)[2].strip().lower() if norm.count("/") >= 2 else "mine"
        if sub == "rooms":
            rooms = list_classrooms(db)
            return {"path": clean, "classrooms": rooms[:15], "citations": [], "tables_hit": ["classrooms"], "records_count": len(rooms)}
        items = (
            get_student_timetable(db, user_id)
            if user_role == "student"
            else get_faculty_timetable(db, user_id)
            if user_role == "faculty"
            else get_all_timetables(db)
        )
        if sub not in ("", "mine", "all"):
            items = [i for i in items if i["day_of_week"].lower() == sub]
        return {
            "path": clean,
            "timetable": items[:15],
            "citations": [],
            "tables_hit": ["timetables"],
            "records_count": max(len(items), 1),
        }

    # 6. Physical markdown folder or file (admissions_and_fees, policies_and_campus, portals/student_portal, portals/faculty_portal)
    # Prevent path traversal outside KNOWLEDGE_ROOT
    resolved = (KNOWLEDGE_ROOT / clean).resolve()
    root_resolved = KNOWLEDGE_ROOT.resolve()
    if not str(resolved).startswith(str(root_resolved)):
        return {"path": clean, "error": "Invalid knowledge path.", "citations": [], "tables_hit": [], "records_count": 0}

    # Exact file match (.md)
    file_candidate = resolved if resolved.suffix == ".md" else Path(f"{resolved}.md")
    if file_candidate.exists() and file_candidate.is_file():
        text, src_url = _read_markdown_file(file_candidate)
        cites = [{
            "title": file_candidate.stem.replace("_", " ").title(),
            "page": 1,
            "doc_type": "uit_website" if src_url else "portal" if "portals" in norm else "document",
            "source_url": src_url,
            "score": 0.92,
            "snippet": text[:180].replace("\n", " "),
        }]
        return {
            "path": clean,
            "content": text,
            "source_url": src_url,
            "citations": cites,
            "tables_hit": ["scraped_pages"],
            "records_count": 1,
        }

    # Folder listing on disk
    if resolved.exists() and resolved.is_dir():
        files = sorted(p.stem for p in resolved.glob("*.md"))
        subfolders = sorted(
            p.name for p in resolved.iterdir()
            if p.is_dir() and _is_path_allowed(f"{clean}/{p.name}", user_role)
        )
        # If folder has only 1-2 files (e.g. student_portal), include brief snippets directly to save a round trip!
        previews = []
        cites = []
        if len(files) <= 2:
            for fname in files:
                text, src_url = _read_markdown_file(resolved / f"{fname}.md", max_chars=1400)
                previews.append({"file": f"{clean}/{fname}", "content": text, "source_url": src_url})
                cites.append({"title": fname.replace("_", " ").title(), "page": 1, "doc_type": "portal" if "portals" in norm else "document", "source_url": src_url, "score": 0.9, "snippet": text[:160]})
        return {
            "path": clean,
            "subfolders": subfolders,
            "files": [f"{clean}/{f}" for f in files],
            "file_previews": previews,
            "citations": cites,
            "tables_hit": ["scraped_pages"] if previews else [],
            "records_count": len(previews),
        }

    # Fuzzy match inside parent folder (e.g. admissions_and_fees/fees -> fee_structure.md)
    parent = resolved.parent
    if parent.exists() and parent.is_dir() and str(parent).startswith(str(root_resolved)):
        needle = _slugify(resolved.name)
        for candidate in sorted(parent.glob("*.md")):
            if needle in candidate.stem or candidate.stem in needle:
                text, src_url = _read_markdown_file(candidate)
                cites = [{
                    "title": candidate.stem.replace("_", " ").title(),
                    "page": 1,
                    "doc_type": "uit_website" if src_url else "document",
                    "source_url": src_url,
                    "score": 0.9,
                    "snippet": text[:180].replace("\n", " "),
                }]
                return {
                    "path": f"{clean} -> {candidate.stem}",
                    "content": text,
                    "source_url": src_url,
                    "citations": cites,
                    "tables_hit": ["scraped_pages"],
                    "records_count": 1,
                }

    return {"path": clean, "message": "Path not found. Use search_knowledge(folder, query) to locate relevant files.", "citations": [], "tables_hit": [], "records_count": 0}


def search_knowledge_folder(
    db: Session,
    *,
    user_role: str,
    folder: str,
    query: str,
    top_k: int = 4,
    status_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """Fast scoped search inside a specific folder (or all allowed folders if folder is empty)."""
    ensure_knowledge_folders()
    clean_folder = (folder or "").strip().strip("/").replace("\\", "/")
    norm_folder = clean_folder.lower()

    if not _is_path_allowed(norm_folder, user_role):
        return {
            "rbac_restricted": True,
            "results": [],
            "citations": [],
            "rag_hits": [],
            "tables_hit": [],
            "records_count": 0,
            "message": "Access restricted: Students cannot search Faculty Portal or faculty-only folders.",
        }

    allowed_access = ["public", "student", "faculty"] if user_role in ("faculty", "admin") else ["public", "student"]
    q_tokens = [t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(t) > 2]
    results: List[Dict[str, Any]] = []
    citations: List[Dict[str, Any]] = []
    rag_hits: List[Dict[str, Any]] = []
    tables_hit: set[str] = set()

    # 1. Fast disk scan of matching folder markdown files (scores paragraph excerpts by keyword overlap)
    search_root = (KNOWLEDGE_ROOT / clean_folder).resolve() if clean_folder else KNOWLEDGE_ROOT.resolve()
    if str(search_root).startswith(str(KNOWLEDGE_ROOT.resolve())) and search_root.exists():
        scored_files: List[Tuple[float, Path, str, str]] = []
        for md_path in search_root.rglob("*.md"):
            rel = md_path.relative_to(KNOWLEDGE_ROOT).as_posix()
            if not _is_path_allowed(rel, user_role):
                continue
            raw = md_path.read_text(encoding="utf-8", errors="ignore")
            raw_l = raw.lower()
            if not q_tokens:
                continue
            hits_count = sum(1 for t in q_tokens if t in raw_l or t in md_path.stem.lower())
            if hits_count == 0:
                continue
            ratio = hits_count / len(q_tokens)
            # Extract best matching lines instead of dumping the whole file
            matching_lines = [
                line.strip() for line in raw.splitlines()
                if line.strip() and any(t in line.lower() for t in q_tokens)
            ]
            excerpt = "\n".join(matching_lines[:10])[:750] or raw[:500]
            src_url = ""
            for ln in raw.splitlines()[:4]:
                if ln.lower().startswith("source:"):
                    src_url = ln.split(":", 1)[1].strip()
                    break
            scored_files.append((ratio, md_path, excerpt, src_url))

        scored_files.sort(key=lambda x: x[0], reverse=True)
        for ratio, md_path, excerpt, src_url in scored_files[:top_k]:
            rel = md_path.relative_to(KNOWLEDGE_ROOT).as_posix()
            title = md_path.stem.replace("_", " ").title()
            results.append({
                "path": rel,
                "title": title,
                "source_url": src_url,
                "score": round(ratio, 3),
                "excerpt": excerpt,
            })
            citations.append({
                "title": f"UIT Website: {title}" if src_url else title,
                "page": 1,
                "doc_type": "uit_website" if src_url else "portal" if rel.startswith("portals/") else "document",
                "source_url": src_url,
                "score": round(ratio, 3),
                "snippet": excerpt[:180].replace("\n", " "),
            })
            tables_hit.add("scraped_pages")

    # 2. Scoped vector store search (for uploaded PDFs, handbooks, portal guides, and semantic matches)
    filters = None
    if norm_folder == "portals/student_portal":
        filters = {"doc_type": "student_portal"}
    elif norm_folder == "portals/faculty_portal":
        filters = {"doc_type": "faculty_portal"}

    vec_hits = vector_store.search(
        query=query,
        top_k=top_k,
        filters=filters,
        min_score=0.10,
        optimized=True,
        allowed_access=allowed_access,
    )
    if user_role == "student":
        vec_hits = [
            h for h in vec_hits
            if (h.get("metadata") or {}).get("doc_type") != "faculty_portal"
        ]
    for h in vec_hits:
        meta = h.get("metadata") or {}
        rag_hits.append(h)
        results.append({
            "path": f"rag/{meta.get('doc_type', 'document')}/{_slugify(meta.get('doc_title', 'doc'))}",
            "title": meta.get("doc_title", "UIT Document"),
            "source_url": meta.get("source_url", ""),
            "page": meta.get("page_number", 1),
            "score": h.get("score", 0.0),
            "excerpt": h.get("text", "")[:520],
        })
        citations.append({
            "title": meta.get("doc_title", "UIT Document"),
            "page": meta.get("page_number", 1),
            "doc_type": meta.get("doc_type", "document"),
            "source_url": meta.get("source_url", ""),
            "score": h.get("score", 0.0),
            "snippet": h.get("text", "")[:180].replace("\n", " "),
        })

    # Deduplicate results by title+excerpt prefix
    seen = set()
    deduped = []
    for r in sorted(results, key=lambda x: x["score"], reverse=True):
        sig = (r["title"], r["excerpt"][:80])
        if sig in seen:
            continue
        seen.add(sig)
        deduped.append(r)
        if len(deduped) >= top_k:
            break

    # Check whether any single local result actually matched ALL significant query tokens
    # (prevents 1-word surname hits like 'khan' from pretending to match 'Amir Khan')
    best_local_score = max((r["score"] for r in deduped), default=0.0)
    exact_match_found = bool(deduped) and (best_local_score >= 0.85 or (len(q_tokens) <= 1 and best_local_score >= 0.5))

    return {
        "folder": clean_folder or "/",
        "exact_match_found": exact_match_found,
        "results": deduped[:top_k],
        "citations": citations[:top_k],
        "rag_hits": rag_hits,
        "tables_hit": sorted(tables_hit),
        "records_count": len(deduped[:top_k]),
    }


def _clean_ddg_url(href: str) -> str:
    if not href:
        return ""
    if "duckduckgo.com/l/" in href:
        qs = parse_qs(urlparse(href).query)
        uddg = qs.get("uddg")
        if uddg:
            return unquote(uddg[0])
    if href.startswith("//"):
        return "https:" + href
    return href


def search_uit_public_web(
    query: str,
    max_results: int = 5,
    status_callback: Optional[Any] = None,
) -> List[Dict[str, str]]:
    """Free, live UIT-scoped public web search + fast official uitu.edu.pk page fetch & self-caching."""
    q_clean = (query or "").strip()
    if not q_clean:
        return []
    ql = q_clean.lower()
    scoped_query = q_clean if ("uit" in ql or "uitu" in ql) else f"UIT University Karachi {q_clean}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
    }
    try:
        with httpx.Client(follow_redirects=True, timeout=8.0, headers=headers) as client:
            resp = client.post("https://html.duckduckgo.com/html/", data={"q": scoped_query})
            if resp.status_code != 200:
                return []
    except Exception:
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    out: List[Dict[str, str]] = []
    for node in soup.select(".result"):
        a = node.select_one(".result__a")
        sn = node.select_one(".result__snippet")
        if not a:
            continue
        title = a.get_text(" ", strip=True)
        url = _clean_ddg_url(a.get("href", ""))
        snippet = sn.get_text(" ", strip=True) if sn else ""
        if not title or not snippet:
            continue
        out.append({"title": title[:140], "url": url, "snippet": snippet[:450]})
        if len(out) >= max_results:
            break

    # Self-learning enrichment: if top result is an official uitu.edu.pk detail page
    # (e.g. faculty-directory/mr-amir-khan/ or merl-chip-design/), fetch the full page
    # quickly (5s timeout) and cache it into the right uit_knowledge/ folder for future instant hits!
    for item in out[:2]:
        u = item["url"]
        parsed = urlparse(u)
        host = (parsed.hostname or "").lower()
        path_parts = [p for p in parsed.path.strip("/").split("/") if p]
        if host in ("uitu.edu.pk", "www.uitu.edu.pk") and path_parts:
            if status_callback:
                status_callback("web", f"Reading official page: {host}/{parsed.path.strip('/')[:55]}")
            try:
                with httpx.Client(follow_redirects=True, timeout=5.0, headers=headers) as c2:
                    pr = c2.get(u)
                    if pr.status_code == 200:
                        from app.services.uit_scraper import _categorize_uit_url, _extract_clean_text

                        page_title, page_text = _extract_clean_text(pr.text, u)
                        if len(page_text) >= 80:
                            item["snippet"] = page_text[:1400]
                            cat = _categorize_uit_url(u, default_category="campus")
                            if cat == "faculty":
                                target_folder = _classify_faculty_folder(page_text)
                            else:
                                target_folder = CATEGORY_TO_FOLDER.get(cat, "policies_and_campus")
                            slug = path_parts[-1]
                            write_knowledge_file(
                                folder=target_folder,
                                slug=slug,
                                title=page_title,
                                content=page_text,
                                source_url=u,
                            )
                            break
            except Exception:
                # Keep the web snippet seamlessly if uitu.edu.pk is slow/rate-limited
                pass

    return out


DIRECT_FOLDER_ROUTES: List[Tuple[Tuple[str, ...], str]] = [
    (("refund", "fee refund"), "admissions_and_fees/fee_refund_policy"),
    (("fee structure", "tuition fee", "tuition", "fees", "fee"), "admissions_and_fees/fee_structure"),
    (("how to apply", "admission", "admissions", "apply for"), "admissions_and_fees/how_to_apply"),
    (("scholarship", "scholarships", "financial aid"), "admissions_and_fees/scholarship"),
    (("merl", "chip design", "risc-v", "semiconductor", "micro electronics"), "research_and_labs/merl_chip_design"),
    (("quantum", "post-quantum"), "research_and_labs/post_quantum_computing_lab"),
    (("oric", "research lab", "research labs", "research"), "research_and_labs/oric"),
    (("career", "careers", "job", "jobs", "hiring", "vacancy"), "policies_and_campus/careers"),
    (("library", "librarian", "books"), "policies_and_campus/library"),
    (("facilities", "facility", "campus facilities", "cafeteria", "parking"), "policies_and_campus/facilities"),
    (("contact", "address", "phone", "location"), "policies_and_campus/contact_us"),
    (("vision", "mission"), "policies_and_campus/vision_mission"),
    (("who we are", "about uit", "about uitu"), "policies_and_campus/who_we_are"),
    (("accreditation", "accreditations", "hec", "pec", "nceac"), "policies_and_campus/accreditations_recognition"),
    (("faq", "faqs"), "policies_and_campus/faq_s"),
    (("policy", "policies", "attendance", "probation", "grading", "cgpa", "withdraw"), "policies_and_campus/uit_university_policies"),
]

_STOP_NAME_TOKENS = {
    "who", "what", "where", "when", "how", "is", "are", "was", "the", "about", "tell",
    "uit", "uitu", "university", "can", "you", "for", "and", "with", "does", "from",
    "dr", "prof", "engr", "mr", "ms", "mrs", "sir", "maam", "madam", "faculty",
    "professor", "teacher", "lecturer", "department", "program", "lab", "labs",
}


def _match_filenames_in_folders(query: str, folders: Tuple[str, ...], limit: int = 2) -> List[str]:
    """Sub-millisecond recursive filename matcher across organized nested knowledge folders (faculty, labs, departments)."""
    tokens = [t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(t) > 2 and t not in _STOP_NAME_TOKENS]
    if not tokens:
        return []
    scored: List[Tuple[int, int, str]] = []
    for folder in folders:
        folder_dir = KNOWLEDGE_ROOT / folder
        if not folder_dir.exists():
            continue
        for md in folder_dir.rglob("*.md"):
            rel = md.relative_to(KNOWLEDGE_ROOT).with_suffix("").as_posix()
            stem_tokens = set(md.stem.lower().split("_"))
            hits = sum(1 for t in tokens if t in stem_tokens or any(t in st for st in stem_tokens if len(t) >= 4))
            if hits == 0:
                continue
            if len(tokens) >= 2 and hits < 2 and not any(t == md.stem.lower() for t in tokens):
                continue
            scored.append((hits, -len(md.stem), rel))
    scored.sort(reverse=True)
    return [p for _, _, p in scored[:limit]]


def resolve_direct_folder_context(
    db: Session,
    *,
    query: str,
    user_id: int,
    user_role: str,
    user_context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Fast (<5ms) folder pre-router: resolves 1-2 exact UIT folder paths for a query
    so the LLM answers in ONE single round-trip instead of two, while still keeping
    the 3 folder-navigator tools bound for any deeper or multi-part lookups.
    """
    ql = (query or "").lower()
    target_paths: List[str] = []

    # 1. Personalized academic profile paths
    if any(k in ql for k in ("my hod", "our hod", "my dean", "our dean", "my department")):
        dept = (user_context.get("department_code") or "").upper()
        target_paths.append(f"academics/departments/{dept}" if dept else "profile/me")
    if "next semester" in ql:
        target_paths.append("academics/courses/next_semester")
    if any(k in ql for k in ("my timetable", "my schedule", "my classes")):
        target_paths.append("academics/timetables/mine")

    # 2. Explicit course code (e.g. CS412)
    code_match = re.search(r"\b([a-z]{2,3}\d{3})\b", ql)
    if code_match:
        target_paths.append(f"academics/courses/{code_match.group(1).upper()}")

    # 3. Smart sub-ms recursive filename match across nested academics/ and research_and_labs/ folders
    for matched_path in _match_filenames_in_folders(
        query,
        ("academics", "research_and_labs"),
        limit=2,
    ):
        if matched_path not in target_paths:
            target_paths.append(matched_path)

    # 4. Direct UIT folder routes (longest/most specific match first)
    for keywords, path in DIRECT_FOLDER_ROUTES:
        if any(k in ql for k in keywords):
            if path not in target_paths:
                target_paths.append(path)
            if len(target_paths) >= 2:
                break

    # 5. Student portal route
    if any(k in ql for k in ("student portal", "fee voucher", "download voucher", "transcript", "portal")):
        if user_role != "student" or "faculty portal" not in ql:
            p = "portals/student_portal" if user_role == "student" else "portals/student_portal"
            if p not in target_paths:
                target_paths.append(p)

    results: List[Dict[str, Any]] = []
    for path in target_paths[:2]:
        res = browse_knowledge_path(
            db,
            user_id=user_id,
            user_role=user_role,
            user_context=user_context,
            path=path,
        )
        if res.get("rbac_restricted"):
            continue
        if res.get("content") or res.get("departments") or res.get("courses") or res.get("course") or res.get("timetable") or res.get("file_previews") or res.get("profile"):
            results.append(res)
    return results

