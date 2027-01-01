"""Per-request user binding for online mode. Desktop never sets a user."""
from __future__ import annotations

import contextvars
import hashlib
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass

_USER = contextvars.ContextVar("audio_separator_web_user", default=None)
_SAFE_ID = re.compile(r"^[a-f0-9]{16,64}$")


@dataclass(frozen=True)
class WebUser:
    user_id: str
    email: str
    exp: int | None = None
    label: str = "Premium · online"


def user_id_for_email(email: str) -> str:
    normalized = (email or "").strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


def safe_user_id(user_id: str) -> str:
    value = (user_id or "").strip().lower()
    if not _SAFE_ID.match(value):
        raise ValueError("Usuario inválido.")
    return value


def current_user() -> WebUser | None:
    return _USER.get()


def set_user(user: WebUser | None):
    return _USER.set(user)


def reset_user(token) -> None:
    _USER.reset(token)


@contextmanager
def bind_user(user: WebUser | None):
    token = set_user(user)
    try:
        if user is not None:
            try:
                import library

                library._apply_paths()
            except Exception:
                pass
        yield user
    finally:
        reset_user(token)
        try:
            import library

            library._apply_paths()
        except Exception:
            pass


def user_root(base: str, user_id: str) -> str:
    path = os.path.join(base, "users", safe_user_id(user_id))
    os.makedirs(path, exist_ok=True)
    return path
