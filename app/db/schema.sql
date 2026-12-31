-- =============================================================================
-- UIT AI Companion — Production PostgreSQL + pgvector Schema
-- Compatible with PostgreSQL 16 + pgvector extension
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS departments (
    id SERIAL PRIMARY KEY,
    code VARCHAR(16) UNIQUE NOT NULL,
    name VARCHAR(160) NOT NULL,
    head_name VARCHAR(160) NOT NULL DEFAULT '',
    building VARCHAR(120) NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    programs_json JSONB NOT NULL DEFAULT '[]'::jsonb
);

CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    email VARCHAR(255) UNIQUE NOT NULL,
    hashed_password VARCHAR(255),
    supabase_auth_id UUID UNIQUE REFERENCES auth.users(id) ON DELETE CASCADE,
    full_name VARCHAR(160) NOT NULL,
    role VARCHAR(32) NOT NULL CHECK (role IN ('student', 'faculty', 'admin')),
    avatar_initials VARCHAR(8) NOT NULL DEFAULT 'UI',
    theme_pref VARCHAR(16) NOT NULL DEFAULT 'dark',
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS students (
    id SERIAL PRIMARY KEY,
    user_id INTEGER UNIQUE NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    roll_number VARCHAR(40) UNIQUE NOT NULL,
    department_id INTEGER NOT NULL REFERENCES departments(id),
    semester INTEGER NOT NULL DEFAULT 1,
    section VARCHAR(16) NOT NULL DEFAULT 'A',
    batch VARCHAR(32) NOT NULL DEFAULT 'Fall-2023',
    cgpa DOUBLE PRECISION NOT NULL DEFAULT 3.2
);

CREATE TABLE IF NOT EXISTS faculty (
    id SERIAL PRIMARY KEY,
    user_id INTEGER UNIQUE NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    employee_id VARCHAR(40) UNIQUE NOT NULL,
    department_id INTEGER NOT NULL REFERENCES departments(id),
    designation VARCHAR(120) NOT NULL DEFAULT 'Assistant Professor',
    office_room VARCHAR(64) NOT NULL DEFAULT '',
    specialization VARCHAR(200) NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS courses (
    id SERIAL PRIMARY KEY,
    code VARCHAR(24) UNIQUE NOT NULL,
    title VARCHAR(180) NOT NULL,
    department_id INTEGER NOT NULL REFERENCES departments(id),
    credit_hours INTEGER NOT NULL DEFAULT 3,
    semester INTEGER NOT NULL DEFAULT 1,
    prerequisites VARCHAR(180) NOT NULL DEFAULT 'None',
    description TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS enrollments (
    id SERIAL PRIMARY KEY,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    course_id INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    semester VARCHAR(32) NOT NULL DEFAULT 'Fall-2026',
    section VARCHAR(16) NOT NULL DEFAULT 'A',
    status VARCHAR(24) NOT NULL DEFAULT 'active',
    UNIQUE (student_id, course_id, semester)
);

CREATE TABLE IF NOT EXISTS classrooms (
    id SERIAL PRIMARY KEY,
    room_code VARCHAR(32) UNIQUE NOT NULL,
    building VARCHAR(120) NOT NULL,
    floor INTEGER NOT NULL DEFAULT 1,
    capacity INTEGER NOT NULL DEFAULT 45,
    room_type VARCHAR(32) NOT NULL DEFAULT 'lecture',
    facilities_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    is_available BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS timetables (
    id SERIAL PRIMARY KEY,
    course_id INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    faculty_id INTEGER NOT NULL REFERENCES faculty(id) ON DELETE CASCADE,
    classroom_id INTEGER NOT NULL REFERENCES classrooms(id),
    department_id INTEGER NOT NULL REFERENCES departments(id),
    section VARCHAR(16) NOT NULL DEFAULT 'A',
    semester VARCHAR(32) NOT NULL DEFAULT 'Fall-2026',
    day_of_week VARCHAR(16) NOT NULL,
    start_time VARCHAR(8) NOT NULL,
    end_time VARCHAR(8) NOT NULL,
    session_type VARCHAR(24) NOT NULL DEFAULT 'Lecture'
);
CREATE INDEX IF NOT EXISTS ix_timetables_day_start ON timetables(day_of_week, start_time);
CREATE INDEX IF NOT EXISTS ix_timetables_sem_sec ON timetables(semester, section);

CREATE TABLE IF NOT EXISTS course_outlines (
    id SERIAL PRIMARY KEY,
    course_id INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    faculty_id INTEGER REFERENCES faculty(id),
    week_number INTEGER NOT NULL,
    topic VARCHAR(200) NOT NULL,
    subtopics TEXT NOT NULL DEFAULT '',
    reading_material VARCHAR(255) NOT NULL DEFAULT '',
    clo_codes_json JSONB NOT NULL DEFAULT '[]'::jsonb
);

CREATE TABLE IF NOT EXISTS plos (
    id SERIAL PRIMARY KEY,
    department_id INTEGER NOT NULL REFERENCES departments(id) ON DELETE CASCADE,
    code VARCHAR(16) NOT NULL,
    title VARCHAR(140) NOT NULL DEFAULT '',
    description TEXT NOT NULL,
    domain VARCHAR(64) NOT NULL DEFAULT 'Cognitive',
    UNIQUE (department_id, code)
);

CREATE TABLE IF NOT EXISTS clos (
    id SERIAL PRIMARY KEY,
    course_id INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    code VARCHAR(16) NOT NULL,
    description TEXT NOT NULL,
    bloom_level VARCHAR(32) NOT NULL DEFAULT 'Understand',
    mapped_plo_codes_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    UNIQUE (course_id, code)
);

CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    title VARCHAR(220) NOT NULL,
    filename VARCHAR(255) NOT NULL,
    file_path VARCHAR(500) NOT NULL,
    doc_type VARCHAR(48) NOT NULL DEFAULT 'policy',
    department_id INTEGER REFERENCES departments(id),
    course_id INTEGER REFERENCES courses(id),
    uploaded_by INTEGER REFERENCES users(id),
    page_count INTEGER NOT NULL DEFAULT 1,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status VARCHAR(24) NOT NULL DEFAULT 'indexed',
    sha256_hash VARCHAR(64) UNIQUE NOT NULL,
    access_level VARCHAR(24) NOT NULL DEFAULT 'public',
    source_url VARCHAR(500),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS scraped_pages (
    id SERIAL PRIMARY KEY,
    url VARCHAR(500) UNIQUE NOT NULL,
    title VARCHAR(255) NOT NULL,
    category VARCHAR(64) NOT NULL DEFAULT 'uit_website',
    content_text TEXT NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    http_status INTEGER NOT NULL DEFAULT 200,
    document_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,
    scraped_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- pgvector-enabled chunk storage for production semantic retrieval
CREATE TABLE IF NOT EXISTS document_chunks (
    id SERIAL PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL DEFAULT 1,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    content TEXT NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding_id VARCHAR(128) NOT NULL,
    embedding VECTOR(1536)
);
CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_id ON document_chunks(embedding_id);
CREATE INDEX IF NOT EXISTS ix_document_chunks_vec ON document_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

CREATE TABLE IF NOT EXISTS exams (
    id SERIAL PRIMARY KEY,
    course_id INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    created_by INTEGER NOT NULL REFERENCES users(id),
    approved_by INTEGER REFERENCES users(id),
    title VARCHAR(220) NOT NULL,
    exam_type VARCHAR(32) NOT NULL DEFAULT 'Midterm',
    duration_minutes INTEGER NOT NULL DEFAULT 90,
    total_marks INTEGER NOT NULL DEFAULT 50,
    difficulty VARCHAR(24) NOT NULL DEFAULT 'Balanced',
    status VARCHAR(32) NOT NULL DEFAULT 'pending_review',
    questions_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    answer_key_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    rubric_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    clo_coverage_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    source_refs_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    review_notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    approved_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS approval_logs (
    id SERIAL PRIMARY KEY,
    entity_type VARCHAR(48) NOT NULL,
    entity_id INTEGER NOT NULL,
    action VARCHAR(48) NOT NULL,
    actor_id INTEGER NOT NULL REFERENCES users(id),
    notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS student_progress (
    id SERIAL PRIMARY KEY,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    course_id INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    topic VARCHAR(180) NOT NULL,
    clo_code VARCHAR(16) NOT NULL DEFAULT 'CLO-1',
    mastery_score DOUBLE PRECISION NOT NULL DEFAULT 50.0,
    attempts_count INTEGER NOT NULL DEFAULT 0,
    correct_count INTEGER NOT NULL DEFAULT 0,
    weak_flag BOOLEAN NOT NULL DEFAULT FALSE,
    last_studied_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (student_id, course_id, topic)
);

CREATE TABLE IF NOT EXISTS quiz_attempts (
    id SERIAL PRIMARY KEY,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    course_id INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    topic VARCHAR(180) NOT NULL DEFAULT 'Comprehensive',
    questions_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    answers_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    score DOUBLE PRECISION NOT NULL DEFAULT 0,
    total_marks DOUBLE PRECISION NOT NULL DEFAULT 0,
    percentage DOUBLE PRECISION NOT NULL DEFAULT 0,
    weak_topics_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    status VARCHAR(24) NOT NULL DEFAULT 'submitted',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS study_plans (
    id SERIAL PRIMARY KEY,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    title VARCHAR(200) NOT NULL,
    goal TEXT NOT NULL DEFAULT '',
    days_count INTEGER NOT NULL DEFAULT 7,
    daily_hours DOUBLE PRECISION NOT NULL DEFAULT 2.5,
    plan_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    status VARCHAR(24) NOT NULL DEFAULT 'active',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS conversations (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title VARCHAR(200) NOT NULL DEFAULT 'New Conversation',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS messages (
    id SERIAL PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role VARCHAR(24) NOT NULL,
    content TEXT NOT NULL,
    agents_used_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    agent_trace_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    citations_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    optimization_mode VARCHAR(24) NOT NULL DEFAULT 'optimized',
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    feedback INTEGER,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS semantic_cache (
    id SERIAL PRIMARY KEY,
    query_text TEXT NOT NULL,
    query_embedding_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    user_scope VARCHAR(64) NOT NULL,
    intent VARCHAR(64) NOT NULL DEFAULT 'general',
    response_text TEXT NOT NULL,
    agents_used_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    agent_trace_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    citations_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    hit_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_telemetry (
    id SERIAL PRIMARY KEY,
    request_id VARCHAR(64) NOT NULL,
    user_id INTEGER REFERENCES users(id),
    query_preview VARCHAR(180) NOT NULL DEFAULT '',
    optimization_mode VARCHAR(24) NOT NULL DEFAULT 'optimized',
    agents_invoked_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    routing_accuracy_ok BOOLEAN,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    rag_chunks_retrieved INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS llm_provider_configs (
    id SERIAL PRIMARY KEY,
    name VARCHAR(80) UNIQUE NOT NULL,
    provider VARCHAR(24) NOT NULL CHECK (provider IN ('gemini', 'openai', 'groq')),
    model VARCHAR(120) NOT NULL,
    encrypted_api_key TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 0,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app_settings (
    key VARCHAR(80) PRIMARY KEY,
    value TEXT NOT NULL
);

-- Keep the public tables inaccessible through Supabase's browser-facing APIs.
-- The FastAPI backend connects directly to PostgreSQL and enforces user ownership.
DO $$
DECLARE
    table_record RECORD;
BEGIN
    FOR table_record IN
        SELECT tablename FROM pg_tables WHERE schemaname = 'public'
    LOOP
        EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY', table_record.tablename);
    END LOOP;
END
$$;
