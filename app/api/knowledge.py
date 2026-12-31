"""Knowledge Base, RAG Search, Departments, Courses, CLOs/PLOs & Document Upload APIs."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.security import get_current_user, require_roles
from app.db.models import CLO, Classroom, Course, Department, Document, Faculty, PLO, ScrapedPage, Timetable, User
from app.db.session import get_db
from app.services.document_processor import delete_document_complete, ingest_document_bytes, reindex_all_documents
from app.services.scheduling_service import get_all_timetables
from app.services.uit_scraper import list_scraped_pages, scrape_uit_website
from app.services.vector_store import vector_store

router = APIRouter(prefix="/api/knowledge", tags=["Knowledge & RAG Documents"])


class ScrapeRequest(BaseModel):
    urls: Optional[List[str]] = None
    max_pages: int = 16


@router.get("/search")
def semantic_search(
    q: str = Query(min_length=2),
    top_k: int = Query(default=5, ge=1, le=15),
    optimized: bool = Query(default=True),
    doc_type: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
):
    allowed = ["public", "student", "faculty"] if current_user.role in ("faculty", "admin") else ["public", "student"]
    filters = {"doc_type": doc_type} if doc_type else None
    hits = vector_store.search(query=q, top_k=top_k, filters=filters, optimized=optimized, allowed_access=allowed)
    return {
        "query": q,
        "backend": vector_store.backend,
        "optimized": optimized,
        "count": len(hits),
        "results": [
            {
                "id": h["id"],
                "score": h["score"],
                "vector_score": h["vector_score"],
                "keyword_score": h["keyword_score"],
                "text": h["text"],
                "title": h["metadata"].get("doc_title", "Document"),
                "page": h["metadata"].get("page_number", 1),
                "doc_type": h["metadata"].get("doc_type", "document"),
                "course_code": h["metadata"].get("course_code", ""),
                "source_url": h["metadata"].get("source_url", ""),
            }
            for h in hits
        ],
    }


@router.get("/departments")
def departments(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.query(Department).order_by(Department.code).all()
    return [
        {
            "id": d.id,
            "code": d.code,
            "name": d.name,
            "head_name": d.head_name,
            "building": d.building,
            "description": d.description,
            "programs": d.programs_json or [],
        }
        for d in rows
    ]


@router.get("/courses")
def courses(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.query(Course).order_by(Course.code).all()
    out = []
    for c in rows:
        dept = db.get(Department, c.department_id)
        clos = db.query(CLO).filter(CLO.course_id == c.id).order_by(CLO.code).all()
        out.append({
            "id": c.id,
            "code": c.code,
            "title": c.title,
            "department_code": dept.code if dept else "",
            "credit_hours": c.credit_hours,
            "semester": c.semester,
            "prerequisites": c.prerequisites,
            "description": c.description,
            "clos": [
                {"code": cl.code, "description": cl.description, "bloom_level": cl.bloom_level, "mapped_plos": cl.mapped_plo_codes_json or []}
                for cl in clos
            ],
        })
    return out


@router.get("/plos")
def plos(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.query(PLO).all()
    return [
        {"id": p.id, "department_id": p.department_id, "code": p.code, "title": p.title, "description": p.description, "domain": p.domain}
        for p in rows
    ]


@router.get("/documents")
def list_documents(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = db.query(Document).order_by(Document.created_at.desc())
    if current_user.role == "student":
        q = q.filter(Document.access_level.in_(("public", "student")))
    rows = q.all()
    return {
        "vector_backend": vector_store.backend,
        "indexed_chunks": vector_store.count(),
        "documents": [
            {
                "id": d.id,
                "title": d.title,
                "filename": d.filename,
                "doc_type": d.doc_type,
                "course_id": d.course_id,
                "page_count": d.page_count,
                "chunk_count": d.chunk_count,
                "status": d.status,
                "access_level": d.access_level,
                "source_url": d.source_url or "",
                "created_at": d.created_at.isoformat() if d.created_at else "",
            }
            for d in rows
        ],
    }


@router.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(""),
    doc_type: str = Form("course_material"),
    course_id: Optional[int] = Form(None),
    access_level: str = Form("student"),
    current_user: User = Depends(require_roles("faculty", "admin")),
    db: Session = Depends(get_db),
):
    content = await file.read()
    course_code = ""
    if course_id:
        c = db.get(Course, course_id)
        course_code = c.code if c else ""
    try:
        doc = ingest_document_bytes(
            db,
            title=title or (file.filename or "Uploaded Document"),
            filename=file.filename or "document.pdf",
            content=content,
            doc_type=doc_type,
            course_id=course_id,
            course_code=course_code,
            uploaded_by=current_user.id,
            access_level=access_level if access_level in ("public", "student", "faculty") else "student",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "id": doc.id,
        "title": doc.title,
        "filename": doc.filename,
        "page_count": doc.page_count,
        "chunk_count": doc.chunk_count,
        "status": doc.status,
        "vector_backend": vector_store.backend,
    }


@router.delete("/documents/{doc_id}")
def delete_document(
    doc_id: int,
    current_user: User = Depends(require_roles("faculty", "admin")),
    db: Session = Depends(get_db),
):
    doc = db.get(Document, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    delete_document_complete(db, doc)
    return {"deleted": True, "id": doc_id}


@router.post("/reindex")
def reindex(
    current_user: User = Depends(require_roles("faculty", "admin")),
    db: Session = Depends(get_db),
):
    count = reindex_all_documents(db)
    return {"reindexed_chunks": count, "vector_backend": vector_store.backend}


@router.post("/scrape")
def scrape_uit_site(
    payload: ScrapeRequest,
    current_user: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    try:
        urls = [u.strip() for u in (payload.urls or []) if u and u.strip()]
        result = scrape_uit_website(
            db,
            urls=urls or None,
            uploaded_by=current_user.id,
            max_pages=max(1, min(payload.max_pages, 20)),
        )
        return {**result, "vector_backend": vector_store.backend, "indexed_chunks": vector_store.count()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/scraped")
def get_scraped_pages(current_user: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    pages = list_scraped_pages(db)
    return {"count": len(pages), "pages": pages}


@router.get("/database")
def inspect_uit_database(current_user: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    """Expose structured UIT University database tables for the Knowledge & DB inspector."""
    depts = db.query(Department).order_by(Department.code).all()
    courses_rows = db.query(Course).order_by(Course.code).all()
    rooms = db.query(Classroom).order_by(Classroom.room_code).all()
    fac_rows = db.query(Faculty).all()
    timetables = get_all_timetables(db)
    scraped = list_scraped_pages(db)

    faculty_list = []
    for f in fac_rows:
        u = db.get(User, f.user_id)
        d = db.get(Department, f.department_id)
        faculty_list.append({
            "employee_id": f.employee_id,
            "name": u.full_name if u else "",
            "department": d.code if d else "",
            "designation": f.designation,
            "office_room": f.office_room,
            "specialization": f.specialization,
        })

    return {
        "counts": {
            "departments": len(depts),
            "courses": len(courses_rows),
            "faculty": len(faculty_list),
            "classrooms": len(rooms),
            "timetables": len(timetables),
            "scraped_pages": len(scraped),
            "documents": db.query(Document).count(),
            "vector_chunks": vector_store.count(),
        },
        "departments": [
            {"code": d.code, "name": d.name, "head": d.head_name, "building": d.building, "programs": d.programs_json or []}
            for d in depts
        ],
        "courses": [
            {"code": c.code, "title": c.title, "credit_hours": c.credit_hours, "semester": c.semester, "prerequisites": c.prerequisites}
            for c in courses_rows
        ],
        "faculty": faculty_list,
        "classrooms": [
            {"room_code": r.room_code, "building": r.building, "type": r.room_type, "capacity": r.capacity}
            for r in rooms
        ],
        "timetables": timetables,
        "scraped_pages": scraped,
    }
