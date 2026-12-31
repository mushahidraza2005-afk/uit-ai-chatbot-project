"""Direct HTTP integration with Supabase Auth; no Edge Function is involved."""

from __future__ import annotations

import logging
from typing import Any, Optional

import httpx
from fastapi import HTTPException

from app.core.config import get_settings

logger = logging.getLogger(__name__)


def auth_request(
    path: str,
    *,
    method: str = "POST",
    payload: Optional[dict[str, Any]] = None,
    access_token: Optional[str] = None,
) -> dict[str, Any]:
    settings = get_settings()
    if not settings.SUPABASE_URL.strip() or not settings.SUPABASE_PUBLISHABLE_KEY.strip():
        raise HTTPException(status_code=503, detail="Supabase Auth is not configured on the backend.")

    headers = {
        "apikey": settings.SUPABASE_PUBLISHABLE_KEY,
        "Content-Type": "application/json",
    }
    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"

    url = f"{settings.SUPABASE_URL.rstrip('/')}/auth/v1/{path.lstrip('/')}"
    response = None
    last_exc: Optional[httpx.RequestError] = None
    for attempt in range(2):
        try:
            response = httpx.request(method, url, headers=headers, json=payload, timeout=10.0)
            break
        except httpx.RequestError as exc:
            last_exc = exc
            logger.warning(
                "Supabase Auth request %s %s failed on attempt %d: %s: %s",
                method,
                path,
                attempt + 1,
                type(exc).__name__,
                exc,
            )
    if response is None:
        raise HTTPException(
            status_code=503,
            detail="Supabase Auth is temporarily unavailable.",
        ) from last_exc

    if response.is_error:
        try:
            error_body = response.json()
        except ValueError:
            error_body = {}
        if not isinstance(error_body, dict):
            error_body = {}
        detail = (
            error_body.get("msg")
            or error_body.get("message")
            or error_body.get("error_description")
            or "Supabase Auth request failed."
        )
        status_code = response.status_code if response.status_code < 500 else 502
        raise HTTPException(status_code=status_code, detail=str(detail))

    if not response.content:
        return {}
    try:
        result = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Supabase Auth returned an invalid response.") from exc
    if not isinstance(result, dict):
        raise HTTPException(status_code=502, detail="Supabase Auth returned an unexpected response.")
    return result
