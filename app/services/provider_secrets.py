from __future__ import annotations

from cryptography.fernet import Fernet, InvalidToken

from app.core.config import get_settings


def _fernet() -> Fernet:
    key = get_settings().PROVIDER_KEYS_ENCRYPTION_KEY.strip()
    if not key:
        raise RuntimeError("PROVIDER_KEYS_ENCRYPTION_KEY must be configured to manage provider API keys.")
    try:
        return Fernet(key.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise RuntimeError("PROVIDER_KEYS_ENCRYPTION_KEY must be a valid Fernet key.") from exc


def encrypt_provider_key(api_key: str) -> str:
    return _fernet().encrypt(api_key.encode("utf-8")).decode("ascii")


def decrypt_provider_key(encrypted_api_key: str) -> str:
    try:
        return _fernet().decrypt(encrypted_api_key.encode("ascii")).decode("utf-8")
    except (InvalidToken, UnicodeEncodeError) as exc:
        raise RuntimeError("Could not decrypt a saved provider key; check PROVIDER_KEYS_ENCRYPTION_KEY.") from exc


def provider_key_fingerprint(api_key: str) -> str:
    return f"{'*' * max(0, len(api_key) - 4)}{api_key[-4:]}"
