"""SQLAlchemy 2.0 ORM models for UIT AI Companion (PostgreSQL & SQLite compatible)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional
from uuid import UUID

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    Uuid,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Identity & Organization
# ---------------------------------------------------------------------------
class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    supabase_auth_id: Mapped[Optional[UUID]] = mapped_column(
        Uuid(as_uuid=True), unique=True, index=True, nullable=True
    )
    full_name: Mapped[str] = mapped_column(String(160), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="student", index=True)  # student | faculty | admin
    avatar_initials: Mapped[str] = mapped_column(String(8), nullable=False, default="UI")
    theme_pref: Mapped[str] = mapped_column(String(16), nullable=False, default="dark")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    student_profile: Mapped[Optional["Student"]] = relationship(back_populates="user", uselist=False)
    faculty_profile: Mapped[Optional["Faculty"]] = relationship(back_populates="user", uselist=False)


class Department(Base):
    __tablename__ = "departments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    code: Mapped[str] = mapped_column(String(16), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    head_name: Mapped[str] = mapped_column(String(160), nullable=False, default="")
    dean_name: Mapped[str] = mapped_column(String(160), nullable=False, default="")
    building: Mapped[str] = mapped_column(String(120), nullable=False, default="")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    programs_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)


class Student(Base):
    __tablename__ = "students"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)
    roll_number: Mapped[str] = mapped_column(String(40), unique=True, index=True, nullable=False)
    department_id: Mapped[int] = mapped_column(ForeignKey("departments.id"), nullable=False)
    program: Mapped[str] = mapped_column(String(120), nullable=False, default="")
    semester: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    section: Mapped[str] = mapped_column(String(16), nullable=False, default="A")
    batch: Mapped[str] = mapped_column(String(32), nullable=False, default="Fall-2023")
    cgpa: Mapped[float] = mapped_column(Float, nullable=False, default=3.2)

    user: Mapped["User"] = relationship(back_populates="student_profile")
    department: Mapped["Department"] = relationship()


class Faculty(Base):
    __tablename__ = "faculty"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)
    employee_id: Mapped[str] = mapped_column(String(40), unique=True, index=True, nullable=False)
    department_id: Mapped[int] = mapped_column(ForeignKey("departments.id"), nullable=False)
    designation: Mapped[str] = mapped_column(String(120), nullable=False, default="Assistant Professor")
    office_room: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    specialization: Mapped[str] = mapped_column(String(200), nullable=False, default="")

    user: Mapped["User"] = relationship(back_populates="faculty_profile")
    department: Mapped["Department"] = relationship()


# ---------------------------------------------------------------------------
# Academics, Outcomes & Timetabling
# ---------------------------------------------------------------------------
class Course(Base):
    __tablename__ = "courses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    code: Mapped[str] = mapped_column(String(24), unique=True, index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(180), nullable=False)
    department_id: Mapped[int] = mapped_column(ForeignKey("departments.id"), nullable=False)
    credit_hours: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    semester: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    prerequisites: Mapped[str] = mapped_column(String(180), nullable=False, default="None")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")

    department: Mapped["Department"] = relationship()


class Enrollment(Base):
    __tablename__ = "enrollments"
    __table_args__ = (UniqueConstraint("student_id", "course_id", "semester", name="uq_student_course_sem"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    course_id: Mapped[int] = mapped_column(ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    semester: Mapped[str] = mapped_column(String(32), nullable=False, default="Fall-2026")
    section: Mapped[str] = mapped_column(String(16), nullable=False, default="A")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="active")


class Classroom(Base):
    __tablename__ = "classrooms"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    room_code: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    building: Mapped[str] = mapped_column(String(120), nullable=False)
    floor: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    capacity: Mapped[int] = mapped_column(Integer, nullable=False, default=45)
    room_type: Mapped[str] = mapped_column(String(32), nullable=False, default="lecture")  # lecture | lab | auditorium
    facilities_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)
    is_available: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class Timetable(Base):
    __tablename__ = "timetables"
    __table_args__ = (
        Index("ix_timetables_day_start", "day_of_week", "start_time"),
        Index("ix_timetables_semester_section", "semester", "section"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    course_id: Mapped[int] = mapped_column(ForeignKey("courses.id", ondelete="CASCADE"), nullable=False)
    faculty_id: Mapped[int] = mapped_column(ForeignKey("faculty.id", ondelete="CASCADE"), nullable=False)
    classroom_id: Mapped[int] = mapped_column(ForeignKey("classrooms.id"), nullable=False)
    department_id: Mapped[int] = mapped_column(ForeignKey("departments.id"), nullable=False)
    section: Mapped[str] = mapped_column(String(16), nullable=False, default="A")
    semester: Mapped[str] = mapped_column(String(32), nullable=False, default="Fall-2026")
    day_of_week: Mapped[str] = mapped_column(String(16), nullable=False)  # Monday..Saturday
    start_time: Mapped[str] = mapped_column(String(8), nullable=False)  # HH:MM (24h)
    end_time: Mapped[str] = mapped_column(String(8), nullable=False)  # HH:MM (24h)
    session_type: Mapped[str] = mapped_column(String(24), nullable=False, default="Lecture")  # Lecture | Lab | Seminar

    course: Mapped["Course"] = relationship()
    faculty: Mapped["Faculty"] = relationship()
    classroom: Mapped["Classroom"] = relationship()


class CourseOutline(Base):
    __tablename__ = "course_outlines"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    course_id: Mapped[int] = mapped_column(ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    faculty_id: Mapped[Optional[int]] = mapped_column(ForeignKey("faculty.id"), nullable=True)
    week_number: Mapped[int] = mapped_column(Integer, nullable=False)
    topic: Mapped[str] = mapped_column(String(200), nullable=False)
    subtopics: Mapped[str] = mapped_column(Text, nullable=False, default="")
    reading_material: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    clo_codes_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)


class PLO(Base):
    __tablename__ = "plos"
    __table_args__ = (UniqueConstraint("department_id", "code", name="uq_dept_plo_code"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    department_id: Mapped[int] = mapped_column(ForeignKey("departments.id", ondelete="CASCADE"), nullable=False)
    code: Mapped[str] = mapped_column(String(16), nullable=False)  # PLO-1..PLO-12
    title: Mapped[str] = mapped_column(String(140), nullable=False, default="")
    description: Mapped[str] = mapped_column(Text, nullable=False)
    domain: Mapped[str] = mapped_column(String(64), nullable=False, default="Cognitive")


class CLO(Base):
    __tablename__ = "clos"
    __table_args__ = (UniqueConstraint("course_id", "code", name="uq_course_clo_code"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    course_id: Mapped[int] = mapped_column(ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    code: Mapped[str] = mapped_column(String(16), nullable=False)  # CLO-1..CLO-5
    description: Mapped[str] = mapped_column(Text, nullable=False)
    bloom_level: Mapped[str] = mapped_column(String(32), nullable=False, default="Understand")
    mapped_plo_codes_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)


# ---------------------------------------------------------------------------
# Knowledge Base & RAG Documents
# ---------------------------------------------------------------------------
class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    title: Mapped[str] = mapped_column(String(220), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    doc_type: Mapped[str] = mapped_column(String(48), nullable=False, default="policy")  # brochure | policy | syllabus | course_material | handbook
    department_id: Mapped[Optional[int]] = mapped_column(ForeignKey("departments.id"), nullable=True)
    course_id: Mapped[Optional[int]] = mapped_column(ForeignKey("courses.id"), nullable=True)
    uploaded_by: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="indexed")
    sha256_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    access_level: Mapped[str] = mapped_column(String(24), nullable=False, default="public")  # public | student | faculty
    source_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class ScrapedPage(Base):
    __tablename__ = "scraped_pages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    url: Mapped[str] = mapped_column(String(500), unique=True, index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False, default="uit_website")
    content_text: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    http_status: Mapped[int] = mapped_column(Integer, nullable=False, default=200)
    document_id: Mapped[Optional[int]] = mapped_column(ForeignKey("documents.id", ondelete="SET NULL"), nullable=True)
    scraped_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    embedding_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)


# ---------------------------------------------------------------------------
# Exam Generation & Human-in-the-Loop Approval
# ---------------------------------------------------------------------------
class Exam(Base):
    __tablename__ = "exams"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    course_id: Mapped[int] = mapped_column(ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    approved_by: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    title: Mapped[str] = mapped_column(String(220), nullable=False)
    exam_type: Mapped[str] = mapped_column(String(32), nullable=False, default="Midterm")  # Quiz | Midterm | Final
    duration_minutes: Mapped[int] = mapped_column(Integer, nullable=False, default=90)
    total_marks: Mapped[int] = mapped_column(Integer, nullable=False, default=50)
    difficulty: Mapped[str] = mapped_column(String(24), nullable=False, default="Balanced")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending_review", index=True)
    # status: draft | pending_review | changes_requested | approved | finalized | rejected
    questions_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    answer_key_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    rubric_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)
    clo_coverage_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    source_refs_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)
    review_notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    course: Mapped["Course"] = relationship()


class ApprovalLog(Base):
    __tablename__ = "approval_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    entity_type: Mapped[str] = mapped_column(String(48), nullable=False, index=True)  # exam | document | schedule
    entity_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(48), nullable=False)  # submitted | edited | approved | finalized | rejected | changes_requested
    actor_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


# ---------------------------------------------------------------------------
# Study Coach & Learning Analytics
# ---------------------------------------------------------------------------
class StudentProgress(Base):
    __tablename__ = "student_progress"
    __table_args__ = (UniqueConstraint("student_id", "course_id", "topic", name="uq_student_course_topic"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    course_id: Mapped[int] = mapped_column(ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    topic: Mapped[str] = mapped_column(String(180), nullable=False)
    clo_code: Mapped[str] = mapped_column(String(16), nullable=False, default="CLO-1")
    mastery_score: Mapped[float] = mapped_column(Float, nullable=False, default=50.0)  # 0..100
    attempts_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    correct_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    weak_flag: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    last_studied_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    course: Mapped["Course"] = relationship()


class QuizAttempt(Base):
    __tablename__ = "quiz_attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    course_id: Mapped[int] = mapped_column(ForeignKey("courses.id", ondelete="CASCADE"), nullable=False)
    topic: Mapped[str] = mapped_column(String(180), nullable=False, default="Comprehensive")
    questions_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)
    answers_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_marks: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    percentage: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    weak_topics_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="submitted")  # active | submitted
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class StudyPlan(Base):
    __tablename__ = "study_plans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    goal: Mapped[str] = mapped_column(Text, nullable=False, default="")
    days_count: Mapped[int] = mapped_column(Integer, nullable=False, default=7)
    daily_hours: Mapped[float] = mapped_column(Float, nullable=False, default=2.5)
    plan_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


# ---------------------------------------------------------------------------
# Conversations, Semantic Caching & Telemetry
# ---------------------------------------------------------------------------
class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False, default="New Conversation")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan", order_by="Message.created_at"
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(24), nullable=False)  # user | assistant
    content: Mapped[str] = mapped_column(Text, nullable=False)
    agents_used_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)
    agent_trace_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    citations_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)
    optimization_mode: Mapped[str] = mapped_column(String(24), nullable=False, default="optimized")
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    feedback: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # 1 | -1
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    conversation: Mapped["Conversation"] = relationship(back_populates="messages")


class SemanticCache(Base):
    __tablename__ = "semantic_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    query_embedding_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)
    user_scope: Mapped[str] = mapped_column(String(64), nullable=False, index=True)  # role:user_id or role:global
    intent: Mapped[str] = mapped_column(String(64), nullable=False, default="general")
    response_text: Mapped[str] = mapped_column(Text, nullable=False)
    agents_used_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)
    agent_trace_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    citations_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)
    hit_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class AgentTelemetry(Base):
    __tablename__ = "agent_telemetry"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    query_preview: Mapped[str] = mapped_column(String(180), nullable=False, default="")
    optimization_mode: Mapped[str] = mapped_column(String(24), nullable=False, default="optimized", index=True)
    agents_invoked_json: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)
    routing_accuracy_ok: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    rag_chunks_retrieved: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class LLMProviderConfig(Base):
    __tablename__ = "llm_provider_configs"
    __table_args__ = (UniqueConstraint("name", name="uq_llm_provider_config_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    provider: Mapped[str] = mapped_column(String(24), nullable=False)
    model: Mapped[str] = mapped_column(String(120), nullable=False)
    encrypted_api_key: Mapped[str] = mapped_column(Text, nullable=False)
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class AppSetting(Base):
    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(80), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
