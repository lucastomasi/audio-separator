"""Premium online sign-in: email + Ed25519 license key, optional magic link."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from base64 import urlsafe_b64decode, urlsafe_b64encode
from urllib.parse import parse_qs

import licensing
from web_context import WebUser, user_id_for_email
from web_mode import cookie_secure, session_secret, WEB_SESSION_TTL_SECONDS

SESSION_COOKIE = "as_session"
LOGIN_PATH = "/login"
LOGOUT_PATH = "/logout"
MAGIC_PATH = "/login/magic"
HEALTH_PATH = "/health"


class AuthError(ValueError):
    pass


def _b64(data: bytes) -> str:
    return urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    pad = "=" * ((4 - len(text) % 4) % 4)
    return urlsafe_b64decode(text + pad)


def _sign(payload: bytes) -> str:
    digest = hmac.new(session_secret().encode("utf-8"), payload, hashlib.sha256).digest()
    return _b64(digest)


def issue_session(user: WebUser, *, now: float | None = None, ttl: int | None = None) -> str:
    stamp = int(now if now is not None else time.time())
    life = int(ttl if ttl is not None else WEB_SESSION_TTL_SECONDS)
    body = {
        "uid": user.user_id,
        "email": user.email,
        "exp": stamp + life,
        "lexp": user.exp,
    }
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"{_b64(raw)}.{_sign(raw)}"


def read_session(token: str, *, now: float | None = None) -> WebUser:
    text = (token or "").strip()
    if "." not in text:
        raise AuthError("Sesión inválida.")
    packed, signature = text.rsplit(".", 1)
    try:
        raw = _unb64(packed)
    except Exception as exc:
        raise AuthError("Sesión inválida.") from exc
    expected = _sign(raw)
    if not hmac.compare_digest(signature, expected):
        raise AuthError("Sesión inválida.")
    try:
        body = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise AuthError("Sesión inválida.") from exc
    stamp = now if now is not None else time.time()
    if int(body.get("exp") or 0) <= stamp:
        raise AuthError("La sesión venció. Volvé a entrar.")
    email = str(body.get("email") or "").strip().lower()
    uid = str(body.get("uid") or "").strip()
    if not email or "@" not in email or uid != user_id_for_email(email):
        raise AuthError("Sesión inválida.")
    lexp = body.get("lexp")
    if lexp not in (None, "", 0, "0"):
        try:
            if stamp >= int(lexp):
                raise AuthError("La licencia ya venció.")
        except (TypeError, ValueError) as exc:
            raise AuthError("Sesión inválida.") from exc
    return WebUser(user_id=uid, email=email, exp=int(lexp) if lexp else None)


def authenticate_license(email: str, license_key: str, *, now: float | None = None) -> WebUser:
    wanted = (email or "").strip().lower()
    if not wanted or "@" not in wanted:
        raise AuthError("Poné el email de la suscripción.")
    try:
        info = licensing.inspect_key(license_key, now=now, allow_expired=False)
    except licensing.LicenseError as exc:
        raise AuthError(str(exc)) from exc
    got = str(info.get("email") or "").strip().lower()
    if got != wanted:
        raise AuthError("Esa clave no corresponde a ese email.")
    return WebUser(
        user_id=user_id_for_email(got),
        email=got,
        exp=info.get("exp"),
        label="Premium · online",
    )


def cookie_header(token: str, *, max_age: int | None = None) -> str:
    life = int(max_age if max_age is not None else WEB_SESSION_TTL_SECONDS)
    parts = [
        f"{SESSION_COOKIE}={token}",
        "Path=/",
        "HttpOnly",
        "SameSite=Lax",
        f"Max-Age={life}",
    ]
    if cookie_secure():
        parts.append("Secure")
    return "; ".join(parts)


def clear_cookie_header() -> str:
    parts = [
        f"{SESSION_COOKIE}=",
        "Path=/",
        "HttpOnly",
        "SameSite=Lax",
        "Max-Age=0",
    ]
    if cookie_secure():
        parts.append("Secure")
    return "; ".join(parts)


def user_from_cookie_header(cookie_header_value: str, *, now: float | None = None) -> WebUser | None:
    raw = cookie_header_value or ""
    for part in raw.split(";"):
        name, _, value = part.strip().partition("=")
        if name == SESSION_COOKIE and value:
            try:
                return read_session(value, now=now)
            except AuthError:
                return None
    return None


def user_from_request(request) -> WebUser | None:
    cookies = getattr(request, "cookies", None) or {}
    token = None
    if hasattr(cookies, "get"):
        token = cookies.get(SESSION_COOKIE)
    if not token:
        headers = getattr(request, "headers", None) or {}
        cookie = ""
        if hasattr(headers, "get"):
            cookie = headers.get("cookie") or headers.get("Cookie") or ""
        token = None
        user = user_from_cookie_header(cookie)
        return user
    try:
        return read_session(token)
    except AuthError:
        return None


def parse_login_form(body: bytes, content_type: str) -> tuple[str, str]:
    text = (body or b"").decode("utf-8", errors="replace")
    ctype = (content_type or "").lower()
    if "application/json" in ctype:
        try:
            data = json.loads(text or "{}")
        except json.JSONDecodeError as exc:
            raise AuthError("No pude leer el formulario.") from exc
        return str(data.get("email") or ""), str(data.get("key") or data.get("license") or "")
    fields = parse_qs(text, keep_blank_values=True)
    email = (fields.get("email") or [""])[0]
    key = (fields.get("key") or fields.get("license") or [""])[0]
    return email, key


def magic_secret() -> str:
    return (os.environ.get("AUDIO_SEPARATOR_MAGIC_SECRET") or "").strip()


def issue_magic_token(email: str, *, now: float | None = None, ttl: int = 900) -> str:
    secret = magic_secret()
    if not secret:
        raise AuthError("El enlace mágico no está configurado.")
    stamp = int(now if now is not None else time.time())
    body = {"email": email.strip().lower(), "exp": stamp + ttl, "kind": "magic"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).digest()
    return f"{_b64(raw)}.{_b64(digest)}"


def read_magic_token(token: str, *, now: float | None = None) -> str:
    secret = magic_secret()
    if not secret:
        raise AuthError("El enlace mágico no está configurado.")
    text = (token or "").strip()
    if "." not in text:
        raise AuthError("Ese enlace no es válido.")
    packed, signature = text.rsplit(".", 1)
    try:
        raw = _unb64(packed)
        got = _unb64(signature)
    except Exception as exc:
        raise AuthError("Ese enlace no es válido.") from exc
    expected = hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).digest()
    if not hmac.compare_digest(got, expected):
        raise AuthError("Ese enlace no es válido.")
    body = json.loads(raw.decode("utf-8"))
    stamp = now if now is not None else time.time()
    if int(body.get("exp") or 0) <= stamp:
        raise AuthError("Ese enlace ya venció. Pedí otro.")
    email = str(body.get("email") or "").strip().lower()
    if not email or "@" not in email:
        raise AuthError("Ese enlace no es válido.")
    return email


LOGIN_HTML = """<!DOCTYPE html>
<html lang="es-AR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Entrar — Audio Separator online</title>
  <style>
    :root { color-scheme: light dark; }
    body {
      margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", sans-serif;
      background: #F4F2EC; color: #1C1915;
    }
    .card {
      width: min(440px, calc(100vw - 32px)); background: #fff; border-radius: 18px;
      padding: 28px 26px 24px; box-shadow: 0 18px 50px rgba(28,25,21,.08);
    }
    h1 { margin: 0 0 6px; font-size: 1.45rem; letter-spacing: -.03em; }
    p { color: #4A453C; line-height: 1.45; }
    label { display: block; font-size: .85rem; margin: 14px 0 6px; }
    input {
      width: 100%; box-sizing: border-box; border: 1px solid #E4DDD0; border-radius: 10px;
      padding: 10px 12px; font: inherit; background: #FBF9F4;
    }
    button {
      margin-top: 18px; width: 100%; border: 0; border-radius: 12px; padding: 12px;
      background: #1C1915; color: #F6F1E6; font: inherit; font-weight: 600; cursor: pointer;
    }
    .err { color: #9B2C2C; }
    .muted { font-size: .85rem; }
    a { color: #1C1915; }
    @media (prefers-color-scheme: dark) {
      body { background: #070708; color: #F6F1E6; }
      .card { background: #141416; }
      p, .muted { color: #C9C2B4; }
      input { background: #1C1C1F; border-color: #2A2A2E; color: #F6F1E6; }
      button { background: #F6F1E6; color: #1C1915; }
      a { color: #F6F1E6; }
    }
  </style>
</head>
<body>
  <form class="card" method="post" action="/login">
    <h1>Audio Separator online</h1>
    <p>Entrá con el email de Premium y tu clave de licencia. Solo suscriptores activos.</p>
    __ERROR__
    <label for="email">Email</label>
    <input id="email" name="email" type="email" autocomplete="username" required>
    <label for="key">Clave Premium</label>
    <input id="key" name="key" type="text" autocomplete="off" required spellcheck="false">
    <button type="submit">Entrar</button>
    <p class="muted">¿Preferís un enlace por email? Pedilo en la landing, en Restaurar / Usar online, si el servidor de licencias está configurado.</p>
    <p class="muted"><a href="__LANDING__">Volver a la landing</a></p>
  </form>
</body>
</html>
"""


def login_page(*, error: str = "", landing: str = "") -> str:
    err = f'<p class="err">{_escape(error)}</p>' if error else ""
    href = landing or licensing.checkout_url().split("#")[0]
    return LOGIN_HTML.replace("__ERROR__", err).replace("__LANDING__", _escape(href))


def _escape(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
