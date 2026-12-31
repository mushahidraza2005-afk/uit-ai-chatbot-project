from __future__ import annotations

import hmac
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_current_user, require_roles
from app.db.models import AppSetting, LLMProviderConfig, User
from app.db.session import get_db
from app.services.provider_secrets import encrypt_provider_key

router = APIRouter(prefix="/api/admin", tags=["Administration"])


class BootstrapRequest(BaseModel):
    bootstrap_token: str = Field(min_length=32, max_length=256)


class ProviderRequest(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    provider: str
    model: str = Field(min_length=1, max_length=120)
    api_key: str = Field(min_length=8, max_length=4096)
    priority: int = Field(default=0, ge=0, le=1000)
    enabled: bool = True


class ProviderUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=80)
    model: Optional[str] = Field(default=None, min_length=1, max_length=120)
    api_key: Optional[str] = Field(default=None, min_length=8, max_length=4096)
    priority: Optional[int] = Field(default=None, ge=0, le=1000)
    enabled: Optional[bool] = None


class UserRoleRequest(BaseModel):
    role: str


def _serialize_provider(provider: LLMProviderConfig) -> dict:
    return {
        "id": provider.id,
        "name": provider.name,
        "provider": provider.provider,
        "model": provider.model,
        "priority": provider.priority,
        "enabled": provider.enabled,
        "key_configured": bool(provider.encrypted_api_key),
    }


@router.post("/bootstrap-admin")
def bootstrap_admin(
    payload: BootstrapRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    settings = get_settings()
    if not settings.SUPABASE_DATABASE_URL.strip() or not settings.database_url.startswith("postgres"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Initial admin bootstrap is only allowed after the Supabase database is connected.",
        )
    configured_token = settings.ADMIN_BOOTSTRAP_TOKEN
    if not configured_token or not hmac.compare_digest(payload.bootstrap_token, configured_token):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid admin bootstrap token.")
    if db.query(User.id).filter(User.role == "admin").first() is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="An administrator already exists.")
    if db.get(AppSetting, "initial_admin_bootstrapped") is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Initial admin bootstrap has already been used.")

    current_user.role = "admin"
    db.add(AppSetting(key="initial_admin_bootstrapped", value=str(current_user.id)))
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Initial admin bootstrap has already been used.") from exc
    db.refresh(current_user)
    return {"promoted": True, "user_id": current_user.id, "role": current_user.role}


@router.get("/users")
def list_users(
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    users = db.query(User).order_by(User.created_at.desc()).limit(500).all()
    return [
        {"id": user.id, "email": user.email, "full_name": user.full_name, "role": user.role, "is_active": user.is_active}
        for user in users
    ]


@router.patch("/users/{user_id}/role")
def set_user_role(
    user_id: int,
    payload: UserRoleRequest,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    role = payload.role.strip().lower()
    if role not in ("student", "faculty", "admin"):
        raise HTTPException(status_code=400, detail="Role must be student, faculty, or admin.")
    target = db.get(User, user_id)
    if not target:
        raise HTTPException(status_code=404, detail="User not found.")
    if target.id == admin.id and role != "admin":
        raise HTTPException(status_code=400, detail="You cannot remove your own administrator role.")
    if target.role == "admin" and role != "admin":
        admin_count = db.query(User.id).filter(User.role == "admin").count()
        if admin_count <= 1:
            raise HTTPException(status_code=409, detail="The last administrator cannot be demoted.")
    target.role = role
    db.commit()
    return {"id": target.id, "email": target.email, "role": target.role}


@router.get("/llm-providers")
def list_llm_providers(
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    providers = db.query(LLMProviderConfig).order_by(LLMProviderConfig.priority, LLMProviderConfig.id).all()
    return [_serialize_provider(provider) for provider in providers]


@router.post("/llm-providers", status_code=status.HTTP_201_CREATED)
def create_llm_provider(
    payload: ProviderRequest,
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    provider_type = payload.provider.strip().lower()
    if provider_type not in ("gemini", "openai", "groq"):
        raise HTTPException(status_code=400, detail="Provider must be gemini, openai, or groq.")
    name = payload.name.strip()
    if db.query(LLMProviderConfig.id).filter(LLMProviderConfig.name == name).first():
        raise HTTPException(status_code=409, detail="Provider name already exists.")
    cleaned_key = payload.api_key.strip()
    if len(cleaned_key) < 8:
        raise HTTPException(status_code=400, detail="API key is invalid.")
    provider = LLMProviderConfig(
        name=name,
        provider=provider_type,
        model=payload.model.strip(),
        encrypted_api_key=encrypt_provider_key(cleaned_key),
        priority=payload.priority,
        enabled=payload.enabled,
    )
    db.add(provider)
    db.commit()
    db.refresh(provider)
    return _serialize_provider(provider)


@router.patch("/llm-providers/{provider_id}")
def update_llm_provider(
    provider_id: int,
    payload: ProviderUpdateRequest,
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    provider = db.get(LLMProviderConfig, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="Provider configuration not found.")
    updates = payload.model_dump(exclude_unset=True)
    if "name" in updates:
        provider.name = updates["name"].strip()
    if "model" in updates:
        provider.model = updates["model"].strip()
    if "api_key" in updates and updates["api_key"] and updates["api_key"].strip():
        provider.encrypted_api_key = encrypt_provider_key(updates["api_key"].strip())
    if "priority" in updates:
        provider.priority = updates["priority"]
    if "enabled" in updates:
        provider.enabled = updates["enabled"]
    db.commit()
    db.refresh(provider)
    return _serialize_provider(provider)


@router.delete("/llm-providers/{provider_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_llm_provider(
    provider_id: int,
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    provider = db.get(LLMProviderConfig, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="Provider configuration not found.")
    db.delete(provider)
    db.commit()


