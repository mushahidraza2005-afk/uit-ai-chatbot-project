"""Application configuration driven by environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    APP_NAME: str = "UIT AI Companion"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"

    # Security & JWT
    JWT_SECRET_KEY: str = "dev-only-change-me-uit-ai-companion-secret-key-2026"
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 720

    # Database (PostgreSQL in production, SQLite local dev default)
    DATABASE_URL: str = "sqlite:///./data/uit_ai_companion.db"
    SUPABASE_DATABASE_URL: str = ""
    SUPABASE_URL: str = ""
    SUPABASE_PUBLISHABLE_KEY: str = ""
    ADMIN_BOOTSTRAP_TOKEN: str = ""
    PROVIDER_KEYS_ENCRYPTION_KEY: str = ""
    AUTO_SCRAPE_UIT_DAILY: bool = True

    @property
    def database_url(self) -> str:
        database_url = self.SUPABASE_DATABASE_URL.strip() or self.DATABASE_URL
        if database_url.startswith("postgres://"):
            return "postgresql://" + database_url[len("postgres://") :]
        return database_url

    @property
    def supabase_auth_enabled(self) -> bool:
        return bool(self.SUPABASE_URL.strip() and self.SUPABASE_PUBLISHABLE_KEY.strip())

    # Vector Store
    VECTOR_STORE_BACKEND: str = "auto"  # auto | chroma | local
    CHROMA_PERSIST_DIR: str = "./data/chroma"
    LOCAL_VECTOR_PATH: str = "./data/local_vectors.json"

    # Uploads
    UPLOAD_DIR: str = "./data/uploads"
    MAX_UPLOAD_MB: int = 15

    # LLM Providers
    LLM_PROVIDER: str = "auto"  # auto | groq | openai | gemini | local
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o-mini"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    GOOGLE_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.1-flash-lite"

    @property
    def resolved_gemini_api_key(self) -> str:
        return self.GOOGLE_API_KEY.strip() or self.GEMINI_API_KEY.strip()

    # Optimization & Semantic Cache
    SEMANTIC_CACHE_ENABLED: bool = True
    SEMANTIC_CACHE_THRESHOLD: float = 0.86
    SEMANTIC_CACHE_TTL_SECONDS: int = 3600
    DEFAULT_OPTIMIZATION_MODE: str = "optimized"

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def resolved_llm_provider(self) -> str:
        if self.LLM_PROVIDER != "auto":
            return self.LLM_PROVIDER.lower()
        if self.GROQ_API_KEY:
            return "groq"
        if self.OPENAI_API_KEY:
            return "openai"
        if self.resolved_gemini_api_key:
            return "gemini"
        return "local"

    def ensure_directories(self) -> None:
        for path_str in (self.UPLOAD_DIR, self.CHROMA_PERSIST_DIR):
            Path(path_str).mkdir(parents=True, exist_ok=True)
        Path(self.LOCAL_VECTOR_PATH).parent.mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            db_path = self.database_url.replace("sqlite:///", "", 1)
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    if (
        settings.SUPABASE_DATABASE_URL.strip()
        or settings.SUPABASE_URL.strip()
        or settings.SUPABASE_PUBLISHABLE_KEY.strip()
    ) and not settings.supabase_auth_enabled:
        raise ValueError("Set both SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY when using Supabase Auth.")
    settings.ensure_directories()
    return settings
