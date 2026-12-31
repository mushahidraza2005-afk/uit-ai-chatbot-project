import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings, get_settings
from app.core.llm import LLMService


def test_supabase_database_url_takes_precedence_and_accepts_legacy_scheme() -> None:
    settings = Settings(
        _env_file=None,
        DATABASE_URL="sqlite:///./data/local.db",
        SUPABASE_DATABASE_URL="postgres://user:password@db.example.com:5432/postgres?sslmode=require",
    )

    assert settings.database_url == (
        "postgresql://user:password@db.example.com:5432/postgres?sslmode=require"
    )


def test_database_url_defaults_to_sqlite_when_supabase_is_not_configured() -> None:
    settings = Settings(
        _env_file=None,
        DATABASE_URL="sqlite:///./data/local.db",
        SUPABASE_DATABASE_URL="",
    )

    assert settings.database_url == "sqlite:///./data/local.db"

    supabase_auth_only = Settings(
        _env_file=None,
        DATABASE_URL="sqlite:///./data/local.db",
        SUPABASE_DATABASE_URL="",
        SUPABASE_URL="https://example.supabase.co",
        SUPABASE_PUBLISHABLE_KEY="sb_publishable_test",
    )
    assert supabase_auth_only.supabase_auth_enabled is True
    assert supabase_auth_only.database_url == "sqlite:///./data/local.db"


def test_default_gemini_model_is_supported_flash_lite() -> None:
    settings = Settings(_env_file=None)

    assert settings.GEMINI_MODEL == "gemini-3.1-flash-lite"

def test_google_api_key_alias_is_preferred_for_gemini() -> None:
    settings = Settings(
        _env_file=None,
        LLM_PROVIDER="auto",
        GOOGLE_API_KEY="AQ.new-google-key",
        GEMINI_API_KEY="legacy-gemini-key",
    )

    assert settings.resolved_gemini_api_key == "AQ.new-google-key"
    assert settings.resolved_llm_provider == "gemini"


def test_supabase_configuration_requires_auth_api_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPABASE_DATABASE_URL", "postgresql://user:password@db.example.com/postgres")
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "")
    get_settings.cache_clear()

    try:
        with pytest.raises(ValueError, match="SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY"):
            get_settings()
    finally:
        get_settings.cache_clear()


def test_selected_gemini_provider_does_not_silently_fall_back_without_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = LLMService()
    monkeypatch.setattr(service.settings, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(service.settings, "GOOGLE_API_KEY", "")
    monkeypatch.setattr(service.settings, "GEMINI_API_KEY", "")

    with pytest.raises(RuntimeError, match="gemini.*API key"):
        service.generate("System prompt", "User prompt", "Fallback")
