import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))
os.environ["SUPABASE_DATABASE_URL"] = ""
os.environ["SUPABASE_URL"] = " "
os.environ["SUPABASE_PUBLISHABLE_KEY"] = " "
os.environ["AUTO_SCRAPE_UIT_DAILY"] = "false"

from app.api import admin as admin_api
from app.api.admin import BootstrapRequest
from app.core.llm import LLMProvidersUnavailable, LLMResult, LLMService
from app.db.models import AppSetting, Base, LLMProviderConfig, User


def test_first_admin_bootstrap_is_one_time_only(monkeypatch: Any) -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(
        admin_api,
        "get_settings",
        lambda: SimpleNamespace(
            ADMIN_BOOTSTRAP_TOKEN="a" * 40,
            SUPABASE_DATABASE_URL="postgresql://configured",
            database_url="postgresql://configured",
        ),
    )

    with Session(engine) as db:
        user = User(email="first@uit.edu.pk", full_name="First User", role="student")
        db.add(user)
        db.commit()
        db.refresh(user)

        result = admin_api.bootstrap_admin(BootstrapRequest(bootstrap_token="a" * 40), user, db)

        assert result["role"] == "admin"
        assert db.get(AppSetting, "initial_admin_bootstrapped") is not None
        with pytest.raises(HTTPException) as exc_info:
            admin_api.bootstrap_admin(BootstrapRequest(bootstrap_token="a" * 40), user, db)
        assert exc_info.value.status_code == 409


def test_bootstrap_rejects_wrong_secret_without_promoting_user(monkeypatch: Any) -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(
        admin_api,
        "get_settings",
        lambda: SimpleNamespace(
            ADMIN_BOOTSTRAP_TOKEN="b" * 40,
            SUPABASE_DATABASE_URL="postgresql://configured",
            database_url="postgresql://configured",
        ),
    )

    with Session(engine) as db:
        user = User(email="first@uit.edu.pk", full_name="First User", role="student")
        db.add(user)
        db.commit()
        with pytest.raises(HTTPException) as exc_info:
            admin_api.bootstrap_admin(BootstrapRequest(bootstrap_token="a" * 40), user, db)
        assert exc_info.value.status_code == 403
        assert user.role == "student"


def test_bootstrap_is_disabled_without_supabase_database(monkeypatch: Any) -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(
        admin_api,
        "get_settings",
        lambda: SimpleNamespace(
            ADMIN_BOOTSTRAP_TOKEN="a" * 40,
            SUPABASE_DATABASE_URL="",
            database_url="sqlite:///local.db",
        ),
    )

    with Session(engine) as db:
        user = User(email="first@uit.edu.pk", full_name="First User", role="student")
        db.add(user)
        db.commit()
        with pytest.raises(HTTPException) as exc_info:
            admin_api.bootstrap_admin(BootstrapRequest(bootstrap_token="a" * 40), user, db)
        assert exc_info.value.status_code == 503
        assert user.role == "student"


def test_llm_tries_next_enabled_provider_after_failure(monkeypatch: Any) -> None:
    providers = [
        SimpleNamespace(name="Gemini Primary", provider="gemini", model="gemini-3.1-flash-lite", encrypted_api_key="key1"),
        SimpleNamespace(name="OpenAI Backup", provider="openai", model="gpt-4o-mini", encrypted_api_key="key2"),
    ]

    class ProviderQuery:
        def filter(self, *_args: Any) -> "ProviderQuery":
            return self

        def order_by(self, *_args: Any) -> "ProviderQuery":
            return self

        def first(self) -> Any:
            return providers[0] if providers else None

        def all(self) -> list[Any]:
            return providers

    class FakeDB:
        def query(self, _model: Any) -> ProviderQuery:
            return ProviderQuery()

    service = LLMService()
    calls: list[str] = []

    def generate_provider(provider: str, model: str, api_key: str, *_args: Any) -> LLMResult:
        calls.append(api_key)
        if api_key == "key1":
            raise RuntimeError("Provider unavailable")
        return LLMResult("backup answer", provider, model, 5, 2, 0.0)

    monkeypatch.setattr("app.services.provider_secrets.decrypt_provider_key", lambda encrypted: encrypted)
    monkeypatch.setattr(service, "_generate_with_provider", generate_provider)

    result = service.generate("system", "question", "fallback", db=FakeDB())

    assert result.content == "backup answer"
    assert calls == ["key1", "key2"]


def test_llm_reports_error_if_admin_disabled_every_configured_provider() -> None:
    class DisabledQuery:
        def __init__(self, rows: list[Any]) -> None:
            self.rows = rows

        def filter(self, *_args: Any) -> "DisabledQuery":
            return DisabledQuery([])

        def order_by(self, *_args: Any) -> "DisabledQuery":
            return self

        def first(self) -> Any:
            return self.rows[0] if self.rows else None

        def all(self) -> list[Any]:
            return self.rows

    class FakeDB:
        def query(self, model: Any) -> DisabledQuery:
            if model is LLMProviderConfig.id:
                return DisabledQuery([1])
            return DisabledQuery([])

    with pytest.raises(LLMProvidersUnavailable, match="No configured AI provider"):
        LLMService().generate("system", "question", "fallback", db=FakeDB())
